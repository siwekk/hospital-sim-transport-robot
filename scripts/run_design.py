"""Run one block of the frozen article 1 (SIMPAT) experiment design.

Usage (from artykul_1/code):
    python scripts/run_design.py --block E2_main --dry-run
    python scripts/run_design.py --block E2_main --workers 12
    python scripts/run_design.py --all --dry-run

Every finished run is appended to results/<block>/runs.jsonl at once, so an
interrupted block resumes where it stopped. Mission logs (E10) go to
missions.jsonl. A manifest records SHA-256 hashes of the design, inputs and code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from hospital_sim.config import load_config
from hospital_sim.simulation import run_simulation, run_simulation_with_log

BALANCED_MIX = {"specimen": 0.40, "medication": 0.30, "supply": 0.20, "instrument": 0.10}
PARAMETERS: dict[str, Any] | None = None


# --------------------------------------------------------------------------- design


def load_design(path: Path) -> dict[str, Any]:
    design = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = design.pop("extends", None)
    if parent:  # supplementary blocks reuse the frozen design without editing it
        frozen = load_design(path.parent / parent)
        frozen["blocks"] = design.pop("blocks", {})
        frozen.update(design)
        return frozen
    return design


def seed_range(design: dict[str, Any], name: str, limit: int | None) -> list[int]:
    first, last = design["seeds"][name]
    seeds = list(range(int(first), int(last) + 1))
    return seeds[:limit] if limit else seeds


def roster(design: dict[str, Any], name: str) -> dict[str, Any]:
    if name == "moderate":
        return dict(design["baseline"]["staffing"])
    if name == "lean":
        lean = design.get("lean_roster")
        if not lean:
            raise SystemExit("lean_roster is not set: run E1_lean and freeze it in the design")
        return {"name": "lean", **lean}
    raise ValueError(f"Unknown roster {name}")


def scaled_roster(shape: dict[str, int], factor: float) -> dict[str, Any]:
    counts = {shift: max(1, round(factor * count)) for shift, count in shape.items()}
    return {"name": f"scale{factor:.2f}", **counts}


def _job(block: str, labels: dict[str, Any], policy: str, seed: int, replication: int,
         **overrides: Any) -> dict[str, Any]:
    cell = "|".join(f"{key}={labels[key]}" for key in sorted(labels))
    return {
        "block": block, "cell_id": cell, "labels": labels, "policy": policy,
        "seed": seed, "replication": replication, "overrides": overrides,
    }


def expand(design: dict[str, Any], block: str, seed_limit: int | None = None
           ) -> list[dict[str, Any]]:
    spec = design["blocks"][block]
    jobs: list[dict[str, Any]] = []

    def seeds(name: str) -> list[tuple[int, int]]:
        return list(enumerate(seed_range(design, name, seed_limit)))

    if block == "E0_horizon":
        for warmup, measured, policy in product(
            spec["warmup_days"], spec["measurement_days"], spec["policies"]
        ):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"warmup": warmup, "measured": measured}, policy,
                                 seed, rep, run_length={"warmup_days": warmup,
                                                        "measurement_days": measured}))
    elif block == "E0_jirs_consistency":
        for policy in spec["policies"]:
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"config": "jirs"}, policy, seed, rep,
                                 run_length=spec["run_length"]))
    elif block == "E1_lean":
        shape = spec["shape"]
        screening = spec["screening"]
        for factor in spec["staffing_scale"]:
            staffing = scaled_roster(shape, factor)
            for rep, seed in seeds(screening["seeds"]):
                jobs.append(_job(block, {"stage": "screening", "scale": f"{factor:.2f}"},
                                 "H", seed, rep, staffing=staffing,
                                 run_length=screening["run_length"]))
        for factor in design.get("lean_candidates") or []:
            staffing = scaled_roster(shape, factor)
            for rep, seed in seeds(spec["confirmation"]["seeds"]):
                jobs.append(_job(block, {"stage": "confirmation", "scale": f"{factor:.2f}"},
                                 "H", seed, rep, staffing=staffing))
    elif block == "E2_main":
        for name, mix, deadline, policy in product(
            spec["staffing"], spec["task_mix"], spec["specimen_deadline"], spec["policies"]
        ):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "mix": mix, "deadline": deadline},
                                 policy, seed, rep, staffing=roster(design, name),
                                 task_mix=mix, specimen_deadline=deadline))
    elif block == "E3_elevator":
        cells = [("moderate", servers, cycle) for servers, cycle in product(
            spec["elevator_bank_capacity"], spec["elevator_cycle_minutes"])]
        cells += [("lean", servers, cycle) for servers, cycle in product(
            spec["elevator_bank_capacity"], spec["extra"]["elevator_cycle_minutes"])]
        for (name, servers, cycle), policy in product(cells, spec["policies"]):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "servers": servers, "cycle": cycle},
                                 policy, seed, rep, staffing=roster(design, name),
                                 hospital={"elevator_bank_capacity": servers,
                                           "elevator_cycle_minutes": cycle}))
    elif block == "E4_passengers":
        for rate, servers, policy in product(
            spec["passenger_elevator_arrivals_per_hour"], spec["elevator_bank_capacity"],
            spec["policies"],
        ):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"passengers": rate, "servers": servers}, policy,
                                 seed, rep, hospital={
                                     "passenger_elevator_arrivals_per_hour": float(rate),
                                     "elevator_bank_capacity": servers}))
    elif block == "E5_pickup_ablation":
        for aware, servers, policy in product(
            spec["location_aware_assignment"], spec["elevator_bank_capacity"], spec["policies"]
        ):
            switch = {"location_aware_assignment": aware, "repositioning_enabled": aware}
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"pickup": aware, "servers": servers}, policy, seed,
                                 rep, hospital={**switch, "elevator_bank_capacity": servers},
                                 robots=switch))
    elif block == "E6_fleet_charging":
        cells = list(product(spec["fleet"], spec["battery_capacity_kwh"],
                             spec["charging_station_count"], spec["charging_power_kw"]))
        for (fleet, battery, chargers, power), policy in product(cells, spec["policies"]):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"fleet": fleet, "battery": battery,
                                         "chargers": chargers, "power": power},
                                 policy, seed, rep, fleet=fleet, robots={
                                     "battery_capacity_kwh": battery,
                                     "charging_station_count": chargers,
                                     "charging_power_kw": power}))
        for extra in spec.get("extra", []):
            for policy in extra["policies"]:
                for fleet in extra.get("fleet", [design["baseline"]["fleet"]]):
                    for rep, seed in seeds(spec["seeds"]):
                        jobs.append(_job(block, {"fleet": fleet, "battery": "base",
                                                 "chargers": "base", "power": "base"},
                                         policy, seed, rep, fleet=fleet))
    elif block == "E7_cleaning":
        for minutes, stations, fleet, policy in product(
            spec["decontamination_minutes"], spec["decontamination_station_count"],
            spec["fleet"], spec["policies"],
        ):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"cleaning": minutes, "stations": stations,
                                         "fleet": fleet}, policy, seed, rep, fleet=fleet,
                                 robots={"decontamination_minutes": minutes,
                                         "decontamination_station_count": stations}))
    elif block == "E8_layout":
        for (layout, transform), policy in product(spec["layouts"].items(), spec["policies"]):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"layout": layout, "fleet": 2}, policy, seed, rep,
                                 hospital={"layout": transform}))
        extra = spec["extra"]
        for (layout, transform), policy, fleet in product(
            spec["layouts"].items(), extra["policies"], extra["fleet"]
        ):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"layout": layout, "fleet": fleet}, policy, seed, rep,
                                 fleet=fleet, hospital={"layout": transform}))
    elif block == "E9_lhs":
        jobs.extend(_lhs_jobs(design, spec, seed_limit))
    elif block == "E10_mission_log":
        for name, policy in product(spec["staffing"], spec["policies"]):
            cell = spec["cells"]
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "mix": cell["task_mix"],
                                         "deadline": cell["specimen_deadline"]},
                                 policy, seed, rep, staffing=roster(design, name),
                                 task_mix=cell["task_mix"],
                                 specimen_deadline=cell["specimen_deadline"],
                                 mission_log=True))
    elif block == "S1_substitute":
        for name, extra in product(spec["staffing"], spec["extra_transporters"]):
            base_roster = roster(design, name)
            staffing = {"name": f"{name}+{extra}",
                        **{shift: int(base_roster[shift]) + int(extra)
                           for shift in ("night", "day", "evening")}}
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "extra": extra}, "H", seed, rep,
                                 staffing=staffing))
    elif block == "S2_idle_positioning":
        for (name, servers), positioning, policy in product(
            [tuple(cell) for cell in spec["cells"]], spec["idle_positioning"], spec["policies"]
        ):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "servers": servers,
                                         "positioning": positioning}, policy, seed, rep,
                                 staffing=roster(design, name),
                                 hospital={"elevator_bank_capacity": servers,
                                           "idle_positioning": positioning}))
    elif block == "S3_elevator_scv":
        design["blocks"]["E3_elevator"] = spec
        for job in expand(design, "E3_elevator", seed_limit):
            jobs.append({**job, "block": block})
    elif block == "R1_handoff":
        # Handoffs and cleaning by staff outside the transporter pool (optimistic bracket).
        for name, policy in product(spec["staffing"], spec["policies"]):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "handoff": "outside_pool"},
                                 policy, seed, rep, staffing=roster(design, name),
                                 robots={"schedule_human_support": False}))
    elif block == "R2_elevator_groups":
        # Every elevator group of the network as its own bank with its recorded cars,
        # plus unobserved background use occupying a share of each group's car time.
        for name, share, policy in product(
            spec["staffing"], spec["background_utilization"], spec["policies"]
        ):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "background": share}, policy,
                                 seed, rep, staffing=roster(design, name),
                                 hospital={"elevator_mode": "groups",
                                           "elevator_background_utilization": share}))
    elif block == "R4_roster_sweep":
        # All scaled rosters of the calibration, full run length: does the sign of the
        # robot effect depend on which roster was chosen as the lean operating point?
        for factor, policy in product(spec["staffing_scale"], spec["policies"]):
            staffing = scaled_roster(spec["shape"], factor)
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"scale": f"{factor:.2f}"}, policy, seed, rep,
                                 staffing=staffing))
    elif block == "R5_alpha":
        # Elevator inflation parameter of the admission prediction (Eq. 2).
        for name, alpha, policy in product(spec["staffing"], spec["alpha"], spec["policies"]):
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "alpha": alpha}, policy, seed, rep,
                                 staffing=roster(design, name),
                                 robots={"adaptive_elevator_inflation": alpha}))
    elif block == "R3_robot_elevator":
        # Robot use of the pooled bank: extra car time per ride and queue priority.
        for (name, servers) in [tuple(cell) for cell in spec["cells"]]:
            hospital = {"elevator_bank_capacity": servers}
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "servers": servers,
                                         "variant": "none"}, "H", seed, rep,
                                 staffing=roster(design, name), hospital=dict(hospital)))
            for overhead, priority in [tuple(v) for v in spec["variants"]]:
                variant = f"overhead={overhead}|priority={priority}"
                for rep, seed in seeds(spec["seeds"]):
                    jobs.append(_job(block, {"staffing": name, "servers": servers,
                                             "variant": variant}, "RI", seed, rep,
                                     staffing=roster(design, name),
                                     hospital={**hospital,
                                               "robot_elevator_overhead_minutes": overhead,
                                               "robot_elevator_priority": priority}))
    elif block == "M1_model_factorial":
        # 2x2x2 factorial of the three modelling choices: pickup travel, elevator
        # contention, handoff arrangement. Human transport has no handoffs, so its
        # runs exist only for the staffed level. The cell with explicit pickup travel,
        # elevator queue and staffed handoffs reproduces E2; the outside-pool cell, R1.
        pickup_levels = {"explicit": True, "none": False}
        for name, pickup, elevator, handoff, policy in product(
            spec["staffing"], spec["pickup"], spec["elevator"], spec["handoff"],
            spec["policies"],
        ):
            if policy == "H" and handoff != "staffed":
                continue
            aware = pickup_levels[pickup]
            switch = {"location_aware_assignment": aware, "repositioning_enabled": aware}
            hospital = {**switch, "explicit_elevator_contention": elevator == "queue"}
            robots = dict(switch)
            if handoff == "outside":
                robots["schedule_human_support"] = False
            for rep, seed in seeds(spec["seeds"]):
                jobs.append(_job(block, {"staffing": name, "pickup": pickup,
                                         "elevator": elevator, "handoff": handoff},
                                 policy, seed, rep, staffing=roster(design, name),
                                 hospital=hospital, robots=robots))
    elif block == "M2_sobol":
        jobs.extend(_sobol_jobs(design, spec, seed_limit))
    else:
        raise ValueError(f"Unknown block {block}")
    return jobs


def _factor_values(factors: dict[str, Any], unit_row) -> dict[str, Any]:
    """Map a point of the unit cube to factor values (integer factors by strata)."""
    values: dict[str, Any] = {}
    for column, name in enumerate(factors):
        bounds = factors[name]
        if isinstance(bounds, dict):  # integer factor
            low, high = bounds["integer"]
            values[name] = int(low + min(high - low, int(unit_row[column] * (high - low + 1))))
        else:
            low, high = bounds
            values[name] = float(low + unit_row[column] * (high - low))
    return values


def _sobol_jobs(design: dict[str, Any], spec: dict[str, Any], seed_limit: int | None
                ) -> list[dict[str, Any]]:
    """Saltelli design: matrices A, B and A_B^(i) for every factor i.

    All matrices of one row share the seed (common random numbers), so the
    differences in the estimators are not inflated by replication noise.
    """
    factors = spec["factors"]
    names = list(factors)
    sample = json.loads((CODE / "configs" / spec["sample"]).read_text(encoding="utf-8"))
    a_matrix, b_matrix = sample["A"], sample["B"]
    rows = len(a_matrix) if not seed_limit else min(len(a_matrix), seed_limit)
    base_seed = int(spec["seed_base"])
    jobs = []
    for row in range(rows):
        seed = base_seed + row
        variants = [("A", a_matrix[row]), ("B", b_matrix[row])]
        for column, name in enumerate(names):
            mixed = list(a_matrix[row])
            mixed[column] = b_matrix[row][column]
            variants.append((f"AB_{name}", mixed))
        for matrix, unit in variants:
            values = _factor_values(factors, unit)
            for policy in spec["policies"]:
                jobs.append(_job("M2_sobol", {"row": row, "matrix": matrix}, policy, seed, 0,
                                 lhs=values))
    return jobs


def latin_hypercube(points: int, dimensions: int, seed: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    design = np.empty((points, dimensions), dtype=float)
    for column in range(dimensions):
        strata = (np.arange(points) + rng.random(points)) / points
        design[:, column] = strata[rng.permutation(points)]
    return design


def _lhs_jobs(design: dict[str, Any], spec: dict[str, Any], seed_limit: int | None
              ) -> list[dict[str, Any]]:
    names = list(spec["factors"])
    base_seed = int(design["seeds"]["lhs_base"])
    points = int(spec["points"]) if not seed_limit else min(int(spec["points"]), seed_limit)
    unit = latin_hypercube(int(spec["points"]), len(names), base_seed)
    jobs = []
    for point in range(points):
        values: dict[str, Any] = {}
        for column, name in enumerate(names):
            bounds = spec["factors"][name]
            if isinstance(bounds, dict):  # integer factor
                low, high = bounds["integer"]
                values[name] = int(low + min(high - low, int(unit[point, column]
                                                              * (high - low + 1))))
            else:
                low, high = bounds
                values[name] = float(low + unit[point, column] * (high - low))
        for replication in range(int(spec["replications"])):
            seed = base_seed + 2 * point + replication
            for policy in spec["policies"]:
                jobs.append(_job("E9_lhs", {"point": point}, policy, seed, replication,
                                 lhs=values))
    return jobs


# --------------------------------------------------------------------------- configs


def build_config(design: dict[str, Any], base: dict[str, Any], operations: dict[str, Any],
                 job: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return the simulation config and the task mix name for one job."""
    over = job["overrides"]
    baseline = design["baseline"]
    policy = design["policies"][job["policy"]]
    fleet = 0 if policy["name"] == "human_only" else int(over.get("fleet", baseline["fleet"]))
    config = deepcopy(base)
    config["scenario"] = {"policy": policy["name"],
                          "demand_multiplier": float(over.get("demand_multiplier", 1.0))}
    run_length = {**design["run_length"], **over.get("run_length", {})}
    config["model"]["warmup_days"] = int(run_length["warmup_days"])
    config["model"]["simulation_days"] = int(run_length["measurement_days"])
    staffing = over.get("staffing", baseline["staffing"])
    config["hospital"]["human_staffing"] = [
        {"name": "night", "start_hour": 22, "end_hour": 6, "count": int(staffing["night"])},
        {"name": "day", "start_hour": 6, "end_hour": 14, "count": int(staffing["day"])},
        {"name": "evening", "start_hour": 14, "end_hour": 22, "count": int(staffing["evening"])},
    ]
    config["hospital"].update(deepcopy(baseline["hospital_operations"]))
    config["robots"].update(deepcopy(operations))
    config["robots"].update(deepcopy(baseline["robot_operations"]))
    config["robots"]["fleet_size"] = fleet
    config["robots"]["reliability"] = 0.98
    for key in ("battery_enabled", "infection_control_enabled", "schedule_human_support"):
        config["robots"][key] = bool(fleet)
    if "classes" in policy:
        config["robots"]["dedicated_classes"] = list(policy["classes"])
    config["tasks"]["specimen"]["deadline_minutes"] = float(
        over.get("specimen_deadline", baseline["specimen_deadline"])
    )
    config["hospital"].update(deepcopy(over.get("hospital", {})))
    if config["hospital"].get("elevator_mode") == "groups":
        config["hospital"]["elevator_node_cars"] = json.loads(
            (CODE / "data" / "processed" / "elevator_node_cars.json").read_text(encoding="utf-8")
        )
    config["robots"].update(deepcopy(over.get("robots", {})))
    if "lhs" in over:
        _apply_lhs(config, over["lhs"])
    return config, over.get("task_mix", baseline["task_mix"])


def _apply_lhs(config: dict[str, Any], values: dict[str, Any]) -> None:
    config["scenario"]["demand_multiplier"] = values["demand_multiplier"]
    config["robots"]["reliability"] = values["reliability"]
    config["robots"]["coordination_minutes_mean"] = values["coordination_minutes_mean"]
    config["hospital"]["congestion_sigma"] = values["congestion_sigma"]
    config["hospital"]["elevator_cycle_minutes"] = values["elevator_cycle_minutes"]
    config["hospital"]["elevator_bank_capacity"] = values["elevator_bank_capacity"]
    config["hospital"]["human_speed_m_per_min"] = values["human_speed_m_per_min"]
    config["hospital"]["robot_speed_m_per_min"] = values["robot_speed_m_per_min"]
    for task in config["tasks"].values():
        task["loading_minutes"] *= values["handling_multiplier"]
        task["receiving_minutes"] *= values["handling_multiplier"]


# --------------------------------------------------------------------------- running


def _initialize(parameters_path: str) -> None:
    global PARAMETERS
    PARAMETERS = json.loads(Path(parameters_path).read_text(encoding="utf-8"))


def run_job(payload: tuple[dict[str, Any], dict[str, Any], str]) -> dict[str, Any]:
    job, config, mix = payload
    if PARAMETERS is None:
        raise RuntimeError("parameters not initialized")
    parameters = PARAMETERS if mix == "source" else {**PARAMETERS, "task_mix": BALANCED_MIX}
    missions: list[dict[str, Any]] = []
    if job["overrides"].get("mission_log"):
        result, missions = run_simulation_with_log(config, parameters, seed=job["seed"])
    else:
        result = run_simulation(config, parameters, seed=job["seed"])
    row = {"block": job["block"], "cell_id": job["cell_id"], "policy_key": job["policy"],
           "replication": job["replication"], "task_mix": mix,
           **{f"label_{key}": value for key, value in job["labels"].items()}, **result}
    if "lhs" in job["overrides"]:
        row.update({f"lhs_{key}": value for key, value in job["overrides"]["lhs"].items()})
    for mission in missions:
        mission.update(cell_id=job["cell_id"], policy_key=job["policy"], seed=job["seed"])
    return {"row": row, "missions": missions}


def _key(cell_id: str, policy: str, seed: int) -> str:
    return f"{cell_id}#{policy}#{seed}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(design_path: Path, parameters_path: Path, block: str, jobs: int
             ) -> dict[str, Any]:
    code_files = sorted((CODE / "src" / "hospital_sim").glob("*.py")) + [Path(__file__)]
    return {
        "block": block, "jobs": jobs, "started_utc": datetime.now(UTC).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "design": {"path": str(design_path), "sha256": _sha256(design_path)},
        "parameters": {"path": str(parameters_path), "sha256": _sha256(parameters_path)},
        "code": {str(path.relative_to(CODE)): _sha256(path) for path in code_files},
    }


def run_block(args: argparse.Namespace, design: dict[str, Any], block: str) -> int:
    jobs = expand(design, block, args.seeds)
    if args.shard:  # "K/N": every N-th job starting at K, to split a block across hosts
        index, count = (int(part) for part in args.shard.split("/"))
        jobs = jobs[index::count]
    if args.reverse:  # work from the end, so that a second host can meet the first halfway
        jobs = jobs[::-1]
    if args.limit:
        jobs = jobs[: args.limit]
    if args.dry_run:
        short = sum(
            job["overrides"].get("run_length", {}).get("measurement_days", 30) < 30
            for job in jobs
        )
        print(f"{block}: {len(jobs)} runs" + (f" ({short} short)" if short else ""))
        return len(jobs)
    base = load_config(CODE / "configs" / design["base_config"])
    operations = yaml.safe_load(
        (CODE / "configs" / design["robot_operations_config"]).read_text(encoding="utf-8")
    )["robot_operations"]
    out = Path(args.out) / block
    out.mkdir(parents=True, exist_ok=True)
    runs_path, missions_path = out / "runs.jsonl", out / "missions.jsonl"
    done: set[str] = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add(_key(row["cell_id"], row["policy_key"], row["seed"]))
    pending = [job for job in jobs if _key(job["cell_id"], job["policy"], job["seed"]) not in done]
    print(f"{block}: {len(jobs)} runs, {len(done)} already done, {len(pending)} to run")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (out / f"manifest_{stamp}.json").write_text(
        json.dumps(manifest(Path(args.design), Path(args.parameters), block, len(jobs)),
                   indent=2), encoding="utf-8")
    payloads = [(job, *build_config(design, base, operations, job)) for job in pending]
    if args.quick:
        for _, config, _ in payloads:
            config["model"]["warmup_days"] = 1
            config["model"]["simulation_days"] = 1
    with runs_path.open("a", encoding="utf-8") as runs, \
            missions_path.open("a", encoding="utf-8") as mission_file:
        def store(output: dict[str, Any]) -> None:
            runs.write(json.dumps(output["row"]) + "\n")
            runs.flush()
            for mission in output["missions"]:
                mission_file.write(json.dumps(mission) + "\n")
            mission_file.flush()

        if args.workers <= 1:
            _initialize(args.parameters)
            for index, payload in enumerate(payloads, 1):
                store(run_job(payload))
                print(f"  {index}/{len(payloads)}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_initialize,
                                     initargs=(args.parameters,)) as pool:
                futures = [pool.submit(run_job, payload) for payload in payloads]
                for index, future in enumerate(as_completed(futures), 1):
                    store(future.result())
                    if index % 10 == 0 or index == len(futures):
                        print(f"  {index}/{len(futures)}", flush=True)
    if missions_path.stat().st_size == 0:
        missions_path.unlink()
    return len(jobs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", default=str(CODE / "configs" / "design_art1.yaml"))
    parser.add_argument("--parameters",
                        default=str(CODE / "data" / "processed" / "combined_parameters.json"))
    parser.add_argument("--out", default=str(CODE / "results"))
    parser.add_argument("--block", action="append", default=[])
    parser.add_argument("--all", action="store_true", help="every block in the design")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="only count runs")
    parser.add_argument("--limit", type=int, help="run only the first N jobs (smoke test)")
    parser.add_argument("--seeds", type=int, help="use only the first K seeds per block")
    parser.add_argument("--shard", help="K/N: run only every N-th job starting at K")
    parser.add_argument("--reverse", action="store_true", help="run the jobs in reverse order")
    parser.add_argument("--quick", action="store_true",
                        help="1 warm-up + 1 measured day (plumbing check, not results)")
    args = parser.parse_args()
    design = load_design(Path(args.design))
    blocks = list(design["blocks"]) if args.all else args.block
    if not blocks:
        parser.error("give --block NAME or --all")
    if args.dry_run:
        # Counting needs a roster shape only; the real lean roster comes from E1.
        if not design.get("lean_roster"):
            print("note: lean_roster not set yet, counted with a placeholder")
            design["lean_roster"] = {"night": 1, "day": 1, "evening": 1}
        if not design.get("lean_candidates"):
            design["lean_candidates"] = [0.0, 0.0, 0.0]
    total = 0
    for block in blocks:
        total += run_block(args, design, block)
    if args.dry_run and len(blocks) > 1:
        print(f"total: {total} runs")


if __name__ == "__main__":
    main()

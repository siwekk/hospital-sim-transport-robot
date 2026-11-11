"""Exploratory checks added after E2-E10 (not part of the frozen design).

A. Why urgent lateness does not fall below about 7% for any roster.
B. Whether the elevator arrival SCV of about 5 is burstiness or only the
   daily rate profile.
C. Infrastructure and rule effects on one scale.

Usage (from artykul_1/code):
    python -I scripts/strengthen_offline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
sys.path.insert(0, str(CODE / "scripts"))

from hospital_sim.config import load_config  # noqa: E402
from hospital_sim.simulation import HospitalSimulation  # noqa: E402
from run_design import BALANCED_MIX, build_config, load_design  # noqa: E402

OUT = CODE / "results" / "analysis_strengthen"


def runs(block: str) -> pd.DataFrame:
    path = CODE / "results" / block / "runs.jsonl"
    return pd.DataFrame(json.loads(line) for line in path.read_text().splitlines())


def baseline_simulation(parameters, days: int, seed: int, staffing=None):
    design = load_design(CODE / "configs" / "design_art1.yaml")
    base = load_config(CODE / "configs" / design["base_config"])
    operations = yaml.safe_load(
        (CODE / "configs" / design["robot_operations_config"]).read_text(encoding="utf-8")
    )["robot_operations"]
    overrides = {"run_length": {"warmup_days": 7, "measurement_days": days}}
    if staffing:
        overrides["staffing"] = staffing
    job = {"policy": "H", "overrides": overrides}
    config, _ = build_config(design, base, operations, job)
    return HospitalSimulation(config, {**parameters, "task_mix": BALANCED_MIX}, seed=seed)


# ----------------------------------------------------------------------------- A


def urgent_floor(parameters) -> dict:
    out = {}
    sim = baseline_simulation(parameters, 1, 1)
    tasks = sim.config["tasks"]
    hospital = sim.config["hospital"]
    direct = []
    for day in parameters["empirical_daily_requests"]:
        for _, origin, destination in day["requests"]:
            route = sim.router.estimate(str(origin), str(destination))
            direct.append((route.distance_m / float(hospital["human_speed_m_per_min"]),
                           route.elevator_rides * float(hospital["elevator_cycle_minutes"])
                           + route.elevator_floors
                           * float(hospital.get("elevator_travel_per_floor_minutes", 0.0))))
    walk, lift = np.array(direct).T
    out["requests"] = int(len(walk))
    out["direct_travel_minutes"] = {
        "mean": float((walk + lift).mean()),
        **{f"p{q}": float(np.percentile(walk + lift, q)) for q in (50, 90, 99)},
    }
    floor = {}
    for name, task in tasks.items():
        handling = float(task["loading_minutes"]) + float(task["receiving_minutes"])
        floor[name] = float(np.mean(handling + walk + lift > float(task["deadline_minutes"])))
    out["share_direct_time_over_deadline"] = floor

    rows = []
    rosters = {"moderate": None, "double": {"night": 16, "day": 60, "evening": 48}}
    for label, staffing in rosters.items():
        for seed in (106900, 106901, 106902):
            sim = baseline_simulation(parameters, 7, seed, staffing)
            sim.run()
            log = pd.DataFrame(sim.event_log)
            urgent = log[log.priority == 1].copy()
            det = []
            for row in urgent.itertuples():
                task = tasks[row.task_type]
                det.append(sim._deterministic_travel_minutes(row.origin, row.destination,
                                                             robot=False)
                           + float(task["loading_minutes"]) + float(task["receiving_minutes"]))
            urgent["direct"] = det
            urgent["queue_wait"] = urgent.started_at - urgent.created_at
            # pickup travel, elevator waits and congestion noise
            urgent["excess"] = urgent.duration - urgent.direct
            urgent["slack_after_direct"] = 25.0 - urgent.direct
            late = urgent[urgent.late]
            rows.append({
                "roster": label, "seed": seed, "urgent": len(urgent),
                "late_share": len(late) / len(urgent),
                "late_with_queue_wait_over_1min": float((late.queue_wait > 1).mean()),
                "late_direct_alone_over_deadline": float((late.direct > 25).mean()),
                "late_mean_queue_wait": float(late.queue_wait.mean()),
                "late_mean_excess": float(late.excess.mean()),
                "late_mean_direct": float(late.direct.mean()),
                "ontime_mean_excess": float(urgent[~urgent.late].excess.mean()),
                "ontime_mean_direct": float(urgent[~urgent.late].direct.mean()),
                "all_mean_queue_wait": float(urgent.queue_wait.mean()),
            })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "urgent_floor_runs.csv", index=False)
    out["event_log_runs"] = (
        table.drop(columns="seed").groupby("roster").mean().round(4).to_dict("index")
    )
    return out


# ----------------------------------------------------------------------------- B


def arrival_scv(e3: pd.DataFrame) -> dict:
    """Pooled SCV against the SCV of a Poisson process with the same hourly rates."""
    rows = []
    for row in e3.itertuples():
        n = row.elevator_window_arrivals - 1
        mean = row.elevator_window_interarrival_sum / n
        measured = row.elevator_window_interarrival_sq / n / mean**2 - 1.0
        hourly = np.array(row.elevator_hourly_arrivals, dtype=float)
        days = 30.0
        rate = hourly / (days * 60.0)
        share = hourly / hourly.sum()
        ok = rate > 0
        m1 = float((share[ok] / rate[ok]).sum())
        m2 = float((2.0 * share[ok] / rate[ok] ** 2).sum())
        rows.append({"cell": row.cell_id, "policy": row.policy_key, "measured_scv": measured,
                     "nhpp_scv": m2 / m1**2 - 1.0})
    table = pd.DataFrame(rows)
    table.groupby(["cell", "policy"]).mean().round(3).to_csv(OUT / "elevator_arrival_scv.csv")
    return {
        "measured_pooled_scv_median": float(table.measured_scv.median()),
        "poisson_with_hourly_profile_scv_median": float(table.nhpp_scv.median()),
        "note": "The second value has no burstiness at all; it only reflects the hourly "
                "rate profile averaged over days. Day-to-day demand variation adds more.",
    }


def demand_scv(parameters) -> dict:
    """Burstiness of the replayed order stream itself, within the hour."""
    ratios, same_minute = [], []
    for day in parameters["empirical_daily_requests"]:
        minutes = np.array([float(item[0]) for item in day["requests"]])
        same_minute.append(float(np.mean(np.diff(np.sort(minutes)) == 0)))
        counts = np.bincount((minutes // 5).astype(int), minlength=288).reshape(24, 12)
        for hour in range(7, 19):
            if counts[hour].sum() >= 12:
                # index of dispersion of 5 minute counts; 1 for Poisson
                ratios.append(counts[hour].var(ddof=1) / counts[hour].mean())
    return {
        "index_of_dispersion_5min_counts_within_hour_median": float(np.median(ratios)),
        "share_of_orders_in_same_minute_as_previous": float(np.mean(same_minute)),
    }


# ----------------------------------------------------------------------------- C


def common_scale(e2: pd.DataFrame, e3: pd.DataFrame, e9: pd.DataFrame) -> dict:
    out = {}
    late = "late_or_incomplete_fraction"
    human = e3[(e3.policy_key == "H") & (e3.label_staffing == "moderate")]
    grid = (human.groupby(["label_cycle", "label_servers"])[late].mean() * 100).unstack()
    grid.round(2).to_csv(OUT / "E3_human_levels.csv")
    base = grid.loc[2.2, 4]
    out["baseline_H_percent"] = float(base)
    out["one_step_infrastructure_pp"] = {
        "one_car_less (3 vs 4)": float(grid.loc[2.2, 3] - base),
        "two_cars_more (6 vs 4)": float(grid.loc[2.2, 6] - base),
        "cycle 1.2 vs 2.2": float(grid.loc[1.2, 4] - base),
        "cycle 4.0 vs 2.2": float(grid.loc[4.0, 4] - base),
    }
    # elasticity of lateness to bank capacity around the baseline (log-log slope)
    out["elasticity_late_to_capacity"] = {
        "3_to_4": float(np.log(base / grid.loc[2.2, 3]) / np.log(4 / 3)),
        "4_to_6": float(np.log(grid.loc[2.2, 6] / base) / np.log(6 / 4)),
    }
    main = e2[(e2.task_mix == "balanced") & (e2.label_deadline == 25)]
    levels = (main.groupby(["label_staffing", "policy_key"])[late].mean() * 100).unstack()
    out["rule_effects_pp"] = {
        staffing: {policy: float(levels.loc[staffing, policy] - levels.loc[staffing, "H"])
                   for policy in levels.columns if policy != "H"}
        for staffing in levels.index
    }
    # Rule against factors in one rank regression over the E9 sample.
    factors = [column for column in e9.columns if column.startswith("lhs_")]
    frame = e9[factors + [late]].copy()
    frame["policy_RI"] = (e9.policy_key == "RI").astype(float)
    ranks = frame.rank()
    z = (ranks - ranks.mean()) / ranks.std(ddof=0)
    predictors = factors + ["policy_RI"]
    coef, *_ = np.linalg.lstsq(z[predictors].to_numpy(), z[late].to_numpy(), rcond=None)
    fitted = z[predictors].to_numpy() @ coef
    out["E9_pooled_srrc"] = {name.replace("lhs_", ""): float(value)
                             for name, value in zip(predictors, coef)}
    out["E9_pooled_r2"] = float(1 - ((z[late] - fitted) ** 2).sum() / (z[late] ** 2).sum())
    # Share of LHS points in which the rule changes more than the nearest capacity step.
    pair = e9.pivot_table(index=["label_point", "replication"], columns="policy_key",
                          values=late) * 100
    out["E9_rule_effect_pp"] = {
        "median": float((pair.RI - pair.H).median()),
        "p10": float((pair.RI - pair.H).quantile(0.1)),
        "p90": float((pair.RI - pair.H).quantile(0.9)),
        "share_negative": float(((pair.RI - pair.H) < 0).mean()),
    }
    out["E9_H_level_percent"] = {
        "p10": float(pair.H.quantile(0.1)), "median": float(pair.H.median()),
        "p90": float(pair.H.quantile(0.9)),
    }
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parameters = json.loads(
        (CODE / "data" / "processed" / "combined_parameters.json").read_text(encoding="utf-8")
    )
    e2, e3, e9 = runs("E2_main"), runs("E3_elevator"), runs("E9_lhs")
    summary = {
        "C_common_scale": common_scale(e2, e3, e9),
        "B_elevator_arrival_scv": arrival_scv(e3),
        "B_demand_burstiness": demand_scv(parameters),
        "A_urgent_floor": urgent_floor(parameters),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hospital_sim.config import load_config, scenario_config
from hospital_sim.experiment import load_parameters
from hospital_sim.simulation import HospitalSimulation


def audit_simulation(simulation: HospitalSimulation, result: dict[str, Any]) -> dict[str, Any]:
    log = pd.DataFrame(simulation.event_log)
    created = int(result["created"])
    completed = int(result["completed"])
    checks = {
        "created_equals_completed_plus_incomplete": created
        == completed + int(result["incomplete"]),
        "measurement_task_ids_are_unique": len(simulation.measurement_task_ids) == created,
        "one_log_row_per_completion": len(log) == completed,
        "completed_task_ids_are_unique": log["task_id"].nunique() == completed,
        "valid_transport_mode": bool(log["mode"].isin(["human", "robot"]).all()),
        "mode_counts_match": int((log["mode"] == "human").sum())
        == int(result["human_completed"])
        and int((log["mode"] == "robot").sum()) == int(result["robot_completed"]),
        "timestamps_are_ordered": bool(
            (
                (log["created_at"] <= log["started_at"])
                & (log["started_at"] <= log["completed_at"])
                & (log["created_at"] <= log["due_at"])
            ).all()
        ),
        "duration_accounting_matches": bool(
            np.allclose(log["completed_at"] - log["started_at"], log["duration"])
        ),
        "wait_accounting_matches": bool(
            np.isclose(
                (log["started_at"] - log["created_at"]).sum(),
                result["total_wait_minutes"],
            )
        ),
        "cycle_accounting_matches": bool(
            np.isclose(
                (log["completed_at"] - log["created_at"]).sum(),
                result["total_cycle_minutes"],
            )
        ),
        "lateness_accounting_matches": int(log["late"].sum()) == int(result["late"]),
        "failure_interventions_match": int(result["failures"])
        == int(result["human_interventions"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"Verification failed: {failed}")
    return checks


def route_summary(parameters: dict[str, Any], config: dict[str, Any]) -> pd.DataFrame:
    routes: dict[tuple[str, str], tuple[float, int, int]] = {}
    for hourly in parameters["empirical_routes_by_hour"].values():
        for origin, destination, distance, rides, floors in hourly["entries"]:
            routes[(str(origin), str(destination))] = (
                float(distance), int(rides), int(floors)
            )
    values = np.array(list(routes.values()), dtype=float)
    distance = values[:, 0]
    rides = values[:, 1]
    floors = values[:, 2]
    hospital = config["hospital"]
    elevator = (
        rides * float(hospital["elevator_cycle_minutes"])
        + floors * float(hospital["elevator_travel_per_floor_minutes"])
    )
    human_travel = distance / float(hospital["human_speed_m_per_min"]) + elevator
    robot_travel = distance / float(hospital["robot_speed_m_per_min"]) + elevator
    rows = []
    for name, values_to_summarize in {
        "route_distance_m": distance,
        "elevator_rides": rides,
        "elevator_floors": floors,
        "human_travel_minutes": human_travel,
        "robot_travel_minutes": robot_travel,
    }.items():
        rows.append(
            {
                "measure": name,
                "count": len(values_to_summarize),
                "minimum": np.min(values_to_summarize),
                "median": np.median(values_to_summarize),
                "mean": np.mean(values_to_summarize),
                "p95": np.quantile(values_to_summarize, 0.95),
                "maximum": np.max(values_to_summarize),
            }
        )
    rows.append(
        {
            "measure": "routes_using_elevator_fraction",
            "count": len(rides),
            "minimum": np.nan,
            "median": np.nan,
            "mean": np.mean(rides > 0),
            "p95": np.nan,
            "maximum": np.nan,
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hospital_freiburg_calibrated.yaml")
    parser.add_argument("--parameters", default="data/processed/combined_parameters.json")
    args = parser.parse_args()
    base = load_config(args.config)
    parameters = load_parameters(args.parameters)
    scenarios = [
        ("human_only", 0, 1.0, 0.98, 20260923),
        ("overflow_hybrid", 2, 1.0, 0.98, 20260923),
        ("overflow_hybrid", 2, 0.75, 0.95, 20260924),
        ("overflow_hybrid", 2, 1.25, 0.995, 20260925),
    ]
    audit_rows = []
    trace = None
    for policy, fleet, demand, reliability, seed in scenarios:
        config = scenario_config(
            base,
            policy=policy,
            fleet_size=fleet,
            demand_multiplier=demand,
            reliability=reliability,
        )
        simulation = HospitalSimulation(config, parameters, seed=seed)
        result = simulation.run()
        checks = audit_simulation(simulation, result)
        for check, passed in checks.items():
            audit_rows.append(
                {
                    "policy": policy,
                    "fleet_size": fleet,
                    "demand_multiplier": demand,
                    "reliability": reliability,
                    "seed": seed,
                    "check": check,
                    "passed": passed,
                }
            )
        if policy == "overflow_hybrid" and demand == 1.0:
            trace = pd.DataFrame(simulation.event_log).head(200)

    table_dir = Path("results/tables")
    raw_dir = Path("results/raw")
    manifest_dir = Path("results/manifests")
    for directory in [table_dir, raw_dir, manifest_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    audits = pd.DataFrame(audit_rows)
    audits.to_csv(table_dir / "verification_checks.csv", index=False)
    routes = route_summary(parameters, base)
    routes.to_csv(table_dir / "route_face_validity.csv", index=False)
    if trace is None:
        raise AssertionError("Reference trace was not produced")
    trace.to_csv(raw_dir / "deterministic_event_trace.csv", index=False)
    manifest = {
        "scenario_count": len(scenarios),
        "check_count": len(audits),
        "passed": bool(audits["passed"].all()),
        "trace_rows": len(trace),
        "route_count": int(routes.iloc[0]["count"]),
    }
    (manifest_dir / "verification_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(audits.groupby("check")["passed"].agg(["count", "all"]).to_string())
    print(routes.to_string(index=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from hospital_sim.config import load_config, scenario_config
from hospital_sim.experiment import load_parameters
from hospital_sim.simulation import run_simulation


def transform_layout(
    parameters: dict[str, Any], distance_multiplier: float, elevator_mode: str
) -> dict[str, Any]:
    transformed = deepcopy(parameters)
    for hourly in transformed["empirical_routes_by_hour"].values():
        new_entries = []
        for entry in hourly["entries"]:
            origin, destination, distance, rides, floors = entry
            distance = float(distance) * float(distance_multiplier)
            rides = int(rides)
            floors = int(floors)
            if elevator_mode == "remove":
                rides, floors = 0, 0
            elif elevator_mode == "intensify":
                rides = max(1, rides + 1)
                floors = max(1, round(floors * 1.5) + 1)
            elif elevator_mode != "preserve":
                raise ValueError(f"Unknown elevator mode: {elevator_mode}")
            new_entries.append([origin, destination, distance, rides, floors])
        hourly["entries"] = new_entries
    return transformed


def run_job(job: tuple[Any, ...]) -> dict[str, Any]:
    config, parameters, seed, layout, study_fleet, replication = job
    result = run_simulation(config, parameters, seed=seed)
    result.update(
        {
            "layout": layout,
            "study_fleet_size": study_fleet,
            "replication": replication,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/layout_sensitivity.yaml")
    parser.add_argument("--parameters", default="data/processed/combined_parameters.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    path = Path(args.config)
    design = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = load_config(path.parent / design["base_config"])
    source_parameters = load_parameters(args.parameters)
    layouts = design["experiment"]["layouts"]
    if args.quick:
        layouts = {key: layouts[key] for key in ["reference", "vertical"]}
    fleets = [2] if args.quick else design["experiment"]["fleet_sizes"]
    replications = 3 if args.quick else int(design["experiment"]["replications"])
    master_seed = int(design["experiment"]["seed"])
    jobs = []
    for layout, definition in layouts.items():
        parameters = transform_layout(
            source_parameters,
            float(definition["distance_multiplier"]),
            str(definition["elevator_mode"]),
        )
        for fleet in fleets:
            for policy, run_fleet in [("human_only", 0), ("overflow_hybrid", fleet)]:
                config = scenario_config(
                    deepcopy(base),
                    policy=policy,
                    fleet_size=run_fleet,
                    demand_multiplier=float(design["comparison"]["demand_multiplier"]),
                    reliability=float(design["comparison"]["reliability"]),
                )
                config["robots"].update(design["robot_operations"])
                config["robots"]["battery_enabled"] = bool(run_fleet)
                config["robots"]["infection_control_enabled"] = bool(run_fleet)
                config["hospital"].update(design["hospital_operations"])
                for replication in range(replications):
                    jobs.append(
                        (
                            config,
                            parameters,
                            master_seed + replication,
                            layout,
                            fleet,
                            replication,
                        )
                    )
    if args.workers <= 1:
        records = [run_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            records = list(executor.map(run_job, jobs))
    output = pd.DataFrame.from_records(records)
    profile = "layout_sensitivity_quick" if args.quick else "layout_sensitivity"
    raw_path = Path(f"results/raw/{profile}_runs.csv")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(raw_path, index=False)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "profile": profile,
        "simulation_count": len(output),
        "config": str(path),
        "parameters": args.parameters,
    }
    manifest_path = Path(f"results/manifests/{profile}_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(output.groupby(["layout", "study_fleet_size", "policy"])[["late_or_incomplete_fraction", "urgent_late_fraction", "mean_elevator_wait_minutes", "human_contiguous_idle_minutes_per_100_beds_day"]].mean().to_string())


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from hospital_sim.config import load_config, scenario_config
from hospital_sim.experiment import load_parameters
from hospital_sim.simulation import run_simulation


def latin_hypercube(sample_size: int, dimensions: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    design = np.empty((sample_size, dimensions), dtype=float)
    for column in range(dimensions):
        strata = (np.arange(sample_size) + rng.random(sample_size)) / sample_size
        design[:, column] = strata[rng.permutation(sample_size)]
    return design


def apply_factors(config: dict[str, Any], factors: dict[str, float]) -> None:
    config["hospital"]["congestion_sigma"] = factors["congestion_sigma"]
    config["hospital"]["elevator_cycle_minutes"] = factors[
        "elevator_cycle_minutes"
    ]
    config["hospital"]["human_speed_m_per_min"] = factors["human_speed_m_per_min"]
    config["hospital"]["robot_speed_m_per_min"] = factors["robot_speed_m_per_min"]
    config["robots"]["coordination_minutes_mean"] = factors[
        "coordination_minutes_mean"
    ]
    config["model"]["usable_block_minutes"] = factors["usable_block_minutes"]
    multiplier = factors["service_time_multiplier"]
    for task in config["tasks"].values():
        task["loading_minutes"] *= multiplier
        task["receiving_minutes"] *= multiplier


def make_pair(
    base_config: dict[str, Any],
    factors: dict[str, float],
    policy: str,
    fleet_size: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    human = scenario_config(
        base_config,
        policy="human_only",
        fleet_size=0,
        demand_multiplier=factors["demand_multiplier"],
        reliability=factors["robot_reliability"],
    )
    robot = scenario_config(
        base_config,
        policy=policy,
        fleet_size=fleet_size,
        demand_multiplier=factors["demand_multiplier"],
        reliability=factors["robot_reliability"],
    )
    apply_factors(human, factors)
    apply_factors(robot, factors)
    return human, robot


def run_pair(job: tuple[Any, ...]) -> dict[str, Any]:
    sample_id, replication, seed, factors, human, robot, parameters = job
    human_result = run_simulation(human, parameters, seed=seed)
    robot_result = run_simulation(robot, parameters, seed=seed)
    days = float(robot["model"]["simulation_days"])
    beds_normalizer = float(robot["model"]["beds"]) / 100.0
    capacity_delta = (
        robot_result["human_contiguous_idle_minutes"]
        - human_result["human_contiguous_idle_minutes"]
    ) / days / beds_normalizer
    return {
        "sample_id": sample_id,
        "replication": replication,
        "seed": seed,
        **factors,
        "human_late_fraction": human_result["late_or_incomplete_fraction"],
        "robot_late_fraction": robot_result["late_or_incomplete_fraction"],
        "delta_late_fraction": robot_result["late_or_incomplete_fraction"]
        - human_result["late_or_incomplete_fraction"],
        "human_urgent_late_fraction": human_result["urgent_late_fraction"],
        "robot_urgent_late_fraction": robot_result["urgent_late_fraction"],
        "delta_urgent_late_fraction": robot_result["urgent_late_fraction"]
        - human_result["urgent_late_fraction"],
        "delta_contiguous_minutes_per_100_beds_day": capacity_delta,
        "robot_human_interventions": robot_result["human_interventions"],
        "robot_failures": robot_result["failures"],
        "human_incomplete": human_result["incomplete"],
        "robot_incomplete": robot_result["incomplete"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/scenarios_sensitivity.yaml")
    parser.add_argument("--parameters", default="data/processed/combined_parameters.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    sensitivity_path = Path(args.config)
    sensitivity = yaml.safe_load(sensitivity_path.read_text(encoding="utf-8"))
    base = load_config(sensitivity_path.parent / sensitivity["base_config"])
    parameters = load_parameters(args.parameters)
    factor_ranges = sensitivity["parameters"]
    factor_names = list(factor_ranges)
    sample_size = 8 if args.quick else int(sensitivity["design"]["sample_size"])
    replications = 1 if args.quick else int(sensitivity["design"]["replications"])
    master_seed = int(sensitivity["design"]["seed"])
    unit_design = latin_hypercube(sample_size, len(factor_names), master_seed)

    jobs = []
    for sample_id, unit_row in enumerate(unit_design):
        factors = {
            name: float(bounds["low"])
            + float(unit_row[index])
            * (float(bounds["high"]) - float(bounds["low"]))
            for index, (name, bounds) in enumerate(factor_ranges.items())
        }
        human, robot = make_pair(
            deepcopy(base),
            factors,
            sensitivity["comparison"]["policy"],
            int(sensitivity["comparison"]["fleet_size"]),
        )
        for replication in range(replications):
            seed = master_seed + replication
            jobs.append((sample_id, replication, seed, factors, human, robot, parameters))

    if args.workers <= 1:
        records = [run_pair(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            records = list(executor.map(run_pair, jobs))
    output = pd.DataFrame.from_records(records)
    profile = "sensitivity_quick" if args.quick else "sensitivity"
    raw_path = Path(f"results/raw/{profile}_runs.csv")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(raw_path, index=False)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "profile": profile,
        "pair_count": len(output),
        "simulation_count": 2 * len(output),
        "config": str(sensitivity_path),
        "parameters": args.parameters,
        "factor_names": factor_names,
    }
    manifest_path = Path(f"results/manifests/{profile}_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(output.describe().to_string())


if __name__ == "__main__":
    main()

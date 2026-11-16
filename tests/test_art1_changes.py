"""Checks for the SIMPAT (article 1) changes: new rules, logging, metrics, layouts.

The key guarantee: existing policies give exactly the same outcomes as the
original simulator in the repository root, so earlier results and the JIRS
model (which shares this core) stay valid.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import pytest
import yaml

from hospital_sim.config import load_config
from hospital_sim.routing import HospitalRouter, RouteEstimate
from hospital_sim.simulation import HospitalSimulation, run_simulation, run_simulation_with_log

CODE = Path(__file__).resolve().parents[1]
ORIGINAL_SRC = CODE.parents[1] / "src" / "hospital_sim"
SEED = 106999
# Outcome fields that existed before the changes (new fields are additive).
CORE_FIELDS = [
    "created", "completed", "late", "urgent_late", "robot_completed",
    "human_completed", "elevator_requests", "elevator_wait_minutes",
    "charging_sessions", "decontamination_sessions", "human_support_minutes",
    "human_empty_travel_minutes", "late_or_incomplete_fraction",
    "mean_cycle_minutes", "robot_energy_kwh",
]


@lru_cache(maxsize=1)
def _parameters() -> dict:
    with open(CODE / "data/processed/combined_parameters.json", encoding="utf-8") as handle:
        return json.load(handle)


def _config(policy: str, fleet: int, **robots) -> dict:
    """Baseline of the operational study (moderate roster, 4 servers), short horizon."""
    design = yaml.safe_load((CODE / "configs/operational_study_elev4.yaml").read_text("utf-8"))
    operations = yaml.safe_load(
        (CODE / "configs/revision_experiments.yaml").read_text("utf-8")
    )["robot_operations"]
    config = load_config(CODE / "configs/hospital_freiburg_calibrated.yaml")
    config["scenario"] = {"policy": policy, "demand_multiplier": 1.0}
    config["robots"]["fleet_size"] = fleet
    config["robots"]["reliability"] = 0.98
    config["model"]["warmup_days"] = 1
    config["model"]["simulation_days"] = 1
    config["hospital"]["human_staffing"] = [
        {"name": "night", "start_hour": 22, "end_hour": 6, "count": 8},
        {"name": "day", "start_hour": 6, "end_hour": 14, "count": 30},
        {"name": "evening", "start_hour": 14, "end_hour": 22, "count": 24},
    ]
    config["hospital"].update(design["hospital_operations"])
    config["robots"].update(operations)
    config["robots"].update(design["robot_operations"])
    for key in ("battery_enabled", "infection_control_enabled", "schedule_human_support"):
        config["robots"][key] = bool(fleet)
    config["robots"].update(robots)
    return config


def _balanced() -> dict:
    parameters = deepcopy(_parameters())
    parameters["task_mix"] = {
        "specimen": 0.40, "medication": 0.30, "supply": 0.20, "instrument": 0.10,
    }
    return parameters


def _original_run_simulation():
    name = "hospital_sim_original"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ORIGINAL_SRC / "__init__.py",
            submodule_search_locations=[str(ORIGINAL_SRC)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(f"{name}.simulation").run_simulation


@pytest.mark.skipif(not ORIGINAL_SRC.exists(), reason="original simulator not available")
@pytest.mark.parametrize(
    ("policy", "fleet"),
    [("human_only", 0), ("adaptive_hybrid", 2), ("travel_aware_hybrid", 2)],
)
def test_existing_policies_match_original_simulator(policy, fleet):
    config = _config(policy, fleet)
    # The shift-end fix is the only intended behavioural change; switched off
    # here, everything else must reproduce the original bit for bit.
    config["hospital"]["fix_shift_end_race"] = False
    new = run_simulation(deepcopy(config), _balanced(), seed=SEED)
    old = _original_run_simulation()(deepcopy(config), _balanced(), seed=SEED)
    for field in CORE_FIELDS:
        assert new[field] == old[field], field


@pytest.mark.parametrize("policy", ["robot_if_idle", "class_dedicated"])
def test_new_rules_without_robots_reproduce_human_transport(policy):
    human = run_simulation(_config("human_only", 0), _balanced(), seed=SEED)
    rule = run_simulation(_config(policy, 0), _balanced(), seed=SEED)
    for field in CORE_FIELDS:
        assert rule[field] == human[field], field
    assert rule["robot_completed"] == 0


def test_robot_if_idle_uses_robots_and_class_rule_respects_classes():
    idle = run_simulation(_config("robot_if_idle", 2), _balanced(), seed=SEED)
    assert idle["robot_completed"] > 0
    result, log = run_simulation_with_log(
        _config("class_dedicated", 2, dedicated_classes=["supply"]),
        _balanced(), seed=SEED,
    )
    assert result["robot_completed"] == len(log) > 0
    assert {entry["task_type"] for entry in log} == {"supply"}


def test_mission_log_does_not_change_outcomes_and_is_consistent():
    config = _config("robot_if_idle", 2)
    plain = run_simulation(deepcopy(config), _balanced(), seed=SEED)
    logged, log = run_simulation_with_log(deepcopy(config), _balanced(), seed=SEED)
    for key, value in plain.items():
        if key != "wall_seconds":
            assert logged[key] == value, key
    assert len(log) == plain["robot_completed"]
    for entry in log:
        assert entry["completed_at"] >= entry["started_at"] >= entry["created_at"]
        assert entry["pred_total"] >= entry["pred_base"] > 0
        assert entry["loading_wait"] >= -1e-9 and entry["receiving_wait"] >= -1e-9
        assert entry["pickup_elevator_wait"] >= -1e-9
        assert entry["transport_elevator_wait"] >= -1e-9
        # Realized components add up to the time from admission to completion.
        realized = (
            entry["acquire_wait"] + entry["forced_charge"] + entry["pickup_travel"]
            + entry["pickup_elevator_wait"] + entry["loading_wait"]
            + entry["loading_service"] + entry["transport_travel"]
            + entry["transport_elevator_wait"] + entry["receiving_wait"]
            + entry["receiving_service"]
        )
        assert realized == pytest.approx(entry["completed_at"] - entry["admitted_at"])


def test_elevator_metrics_are_bounded():
    result = run_simulation(_config("robot_if_idle", 2), _balanced(), seed=SEED)
    assert 0.0 < result["elevator_utilization"] < 1.0
    assert result["elevator_arrival_rate_per_min"] > 0
    assert result["elevator_mean_service_minutes"] > 2.2
    assert 0.0 <= result["robot_coverage"] < 1.0
    assert result["wall_seconds"] > 0


def test_router_layout_matches_observed_route_transform():
    from scripts.run_layout_sensitivity import transform_layout

    hospital = {"nodes": {"a": {"floor": 0}, "b": {"floor": 1}},
                "edges": [["a", "b", 10.0]]}
    routes = {"0": {"entries": [["a", "b", 100.0, 1, 3]]}}
    for multiplier, mode in [(1.3, "remove"), (0.9, "intensify"), (1.6, "preserve")]:
        expected = transform_layout({"empirical_routes_by_hour": routes}, multiplier, mode)
        _, _, distance, rides, floors = expected["empirical_routes_by_hour"]["0"]["entries"][0]
        router = HospitalRouter(
            {**hospital, "layout": {"distance_multiplier": multiplier, "elevator_mode": mode}},
            routes,
        )
        assert router.estimate("a", "b") == RouteEstimate(distance, rides, floors)
        assert router.estimate("a", "a") == RouteEstimate(0.0, 0, 0)


def test_router_layout_also_scales_graph_routes():
    parameters = _parameters()
    plain = HospitalRouter({"nodes": {"x": {"floor": 0}}, "edges": []},
                           None, parameters["pathway_network"])
    scaled = HospitalRouter(
        {"nodes": {"x": {"floor": 0}}, "edges": [],
         "layout": {"distance_multiplier": 1.6, "elevator_mode": "preserve"}},
        None, parameters["pathway_network"],
    )
    pair = parameters["empirical_daily_requests"][0]["requests"][0][1:3]
    base, transformed = plain.estimate(*pair), scaled.estimate(*pair)
    assert transformed.distance_m == pytest.approx(1.6 * base.distance_m)
    assert transformed.elevator_rides == base.elevator_rides


JIRS_RUNS = CODE.parents[1] / "github_repo/hospital-robot-staff-support/main_runs_subset.csv"


@pytest.mark.skipif(not JIRS_RUNS.exists(), reason="JIRS outputs not available")
def test_human_transport_reproduces_jirs_with_shift_end_fix():
    """With the fix, human transport equals the JIRS mobile, b = 0 baseline."""
    import csv

    with JIRS_RUNS.open(encoding="utf-8") as handle:
        jirs = next(
            row for row in csv.DictReader(handle)
            if row["policy"] == "human_only" and row["mode"] == "mobile"
            and float(row["background_fraction"]) == 0.0
            and float(row["information_lag"]) == 0.0 and int(row["seed"]) == 103000
        )
    config = _config("human_only", 0)
    config["model"]["warmup_days"] = 7
    config["model"]["simulation_days"] = 7
    result = run_simulation(config, _balanced(), seed=103000)
    assert result["incomplete"] == 0
    assert result["created"] == int(jirs["created"])
    assert result["late_fraction"] == pytest.approx(float(jirs["late_fraction"]), abs=1e-12)


def test_idle_positioning_default_is_stay_and_base_returns_workers():
    default = run_simulation(_config("human_only", 0), _balanced(), seed=SEED)
    config = _config("human_only", 0)
    config["hospital"]["idle_positioning"] = "stay"
    stay = run_simulation(config, _balanced(), seed=SEED)
    for field in CORE_FIELDS:
        assert stay[field] == default[field], field
    config = _config("human_only", 0)
    config["hospital"]["idle_positioning"] = "base"
    base = run_simulation(config, _balanced(), seed=SEED)
    assert base["incomplete"] == 0
    assert base["created"] == default["created"]
    # Walking back to the dispatch node adds empty travel and elevator rides.
    assert base["human_empty_travel_minutes"] > default["human_empty_travel_minutes"]
    assert base["elevator_window_arrivals"] > default["elevator_window_arrivals"]


def test_day_hour_elevator_log_adds_up():
    result = run_simulation(_config("human_only", 0), _balanced(), seed=SEED)
    cells = result["elevator_by_day_hour"]
    assert sum(cell[1] for cell in cells) == result["elevator_window_arrivals"]
    assert sum(cell[4] for cell in cells) == pytest.approx(
        result["elevator_window_wait_minutes"], abs=0.01 * len(cells)
    )
    assert all(0 <= cell[0] < 24 for cell in cells)  # one measured day in this config
    known = [value for value in result["elevator_hourly_arrival_scv"] if value is not None]
    assert known and all(value >= 0 for value in known)


def _node_cars() -> dict:
    return json.loads((CODE / "data/processed/elevator_node_cars.json").read_text("utf-8"))


def test_elevator_groups_match_network_and_recorded_routes():
    config = load_config(CODE / "configs/hospital_freiburg_calibrated.yaml")
    params = _parameters()
    router = HospitalRouter(config["hospital"], params.get("empirical_routes_by_hour"),
                            params.get("pathway_network"))
    groups = router.elevator_groups()
    cars = _node_cars()
    assert len(groups) == 34
    assert sum(max(cars.get(n, 1) for n in nodes) for nodes in groups.values()) == 61
    for (origin, destination), estimate in router.empirical_routes.items():
        rides = router.elevator_group_rides(origin, destination)
        assert len(rides) == estimate.elevator_rides
        assert sum(floors for _, floors in rides) == estimate.elevator_floors


def test_group_mode_conserves_requests_and_background_slows_elevators():
    results = []
    for share in (0.0, 0.7):
        config = _config("robot_if_idle", 2)
        config["hospital"].update(elevator_mode="groups", elevator_node_cars=_node_cars(),
                                  elevator_background_utilization=share)
        result = run_simulation(config, _parameters(), seed=SEED)
        assert result["elevator_route_mismatch"] == 0
        assert result["completed"] + result["incomplete"] == result["created"]
        results.append(result)
    assert results[1]["mean_elevator_wait_minutes"] > results[0]["mean_elevator_wait_minutes"]


def test_robot_elevator_defaults_are_neutral_and_overhead_lengthens_robot_trips():
    base = run_simulation(_config("robot_if_idle", 2), _parameters(), seed=SEED)
    explicit = _config("robot_if_idle", 2)
    explicit["hospital"].update(robot_elevator_overhead_minutes=0.0, robot_elevator_priority="fifo")
    same = run_simulation(explicit, _parameters(), seed=SEED)
    assert all(same[field] == base[field] for field in CORE_FIELDS)
    slow = _config("robot_if_idle", 2)
    slow["hospital"]["robot_elevator_overhead_minutes"] = 1.0
    fast_sim = HospitalSimulation(_config("robot_if_idle", 2), _parameters(), seed=SEED)
    slow_sim = HospitalSimulation(slow, _parameters(), seed=SEED)
    origin, destination = next(
        pair for pair, est in fast_sim.router.empirical_routes.items() if est.elevator_rides > 0
    )
    rides = fast_sim.router.estimate(origin, destination).elevator_rides
    for robot, extra in ((True, rides * 1.0), (False, 0.0)):
        gap = (slow_sim._deterministic_travel_minutes(origin, destination, robot=robot)
               - fast_sim._deterministic_travel_minutes(origin, destination, robot=robot))
        assert gap == pytest.approx(extra)
    for priority in ("first", "last"):
        config = _config("robot_if_idle", 2)
        config["hospital"]["robot_elevator_priority"] = priority
        result = run_simulation(config, _parameters(), seed=SEED)
        assert result["completed"] + result["incomplete"] == result["created"]

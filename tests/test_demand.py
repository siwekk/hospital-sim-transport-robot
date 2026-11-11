import json
from random import Random

from hospital_sim.config import load_config
from hospital_sim.demand import DEFAULT_PARAMETERS, build_task


def test_generated_tasks_use_known_nodes():
    config = load_config("configs/hospital_reference.yaml")
    nodes = set(config["hospital"]["nodes"])
    rng = Random(7)
    for task_id in range(100):
        task = build_task(task_id, 0.0, config, DEFAULT_PARAMETERS, rng)
        assert task.origin in nodes
        assert task.destination in nodes
        assert task.deadline_minutes > 0


def test_combined_parameters_generate_empirical_freiburg_pair():
    config = load_config("configs/hospital_reference.yaml")
    with open("data/processed/combined_parameters.json", encoding="utf-8") as handle:
        parameters = json.load(handle)
    task = build_task(1, 8 * 60, config, parameters, Random(11))
    hour_data = parameters["empirical_routes_by_hour"]["8"]
    observed_pairs = {(str(row[0]), str(row[1])) for row in hour_data["entries"]}
    assert (task.origin, task.destination) in observed_pairs
    assert task.origin not in config["hospital"]["nodes"]


def test_task_priority_can_be_sampled_from_scenario_probabilities():
    config = load_config("configs/hospital_reference.yaml")
    parameters = {
        **DEFAULT_PARAMETERS,
        "task_mix": {"specimen": 1.0},
        "task_priority_probabilities": {"specimen": {"2": 1.0}},
    }
    task = build_task(1, 0.0, config, parameters, Random(5))
    assert task.task_type == "specimen"
    assert task.priority == 2

from copy import deepcopy

import pytest

from hospital_sim.config import load_config, scenario_config
from hospital_sim.demand import DEFAULT_PARAMETERS
from hospital_sim.entities import DeliveryTask, HumanAssignment, SupportAssignment
from hospital_sim.simulation import HospitalSimulation


def simulation(location_aware=True):
    config = load_config("configs/hospital_reference.yaml")
    config["model"].update(warmup_days=0, simulation_days=1 / 24)
    config["hospital"].update(
        location_aware_assignment=location_aware,
        human_staffing=[dict(name="continuous", start_hour=0, end_hour=24, count=1)],
    )
    config = scenario_config(
        config, policy="human_only", fleet_size=0, demand_multiplier=1, reliability=0.98
    )
    return HospitalSimulation(config, deepcopy(DEFAULT_PARAMETERS), seed=10)


def task(identity, priority, deadline=100):
    return DeliveryTask(identity, 0, "specimen", "laboratory", "laboratory",
                        priority, deadline, 0, 0)


def test_dispatch_preserves_priority_deadline_and_insertion_order():
    model = simulation()
    priorities = [(1, 100), (4, 100), (2, 100), (5, 100), (6, 100), (3, 100),
                  (1, 90), (1, 100)]
    for identity, (priority, deadline) in enumerate(priorities):
        request = task(identity, priority, deadline)
        assignment = HumanAssignment(request, model.env.event())
        model.human_queue.put((priority, deadline, identity, assignment))
    selected = []
    for identity in range(len(priorities)):
        ready = model.env.event()
        model.available_humans[str(identity)] = (None, ready)
        model._dispatch_nearest_human()
        selected.append(ready.value.task.task_id)
    assert selected == [6, 0, 7, 2, 5, 1, 3, 4]


@pytest.mark.parametrize("location_aware", [False, True])
@pytest.mark.parametrize("support", [False, True])
def test_unfinished_assignment_is_busy_during_measurement(location_aware, support):
    model = simulation(location_aware)
    request = task(1, 1)
    duration = 48 * 60

    def generate(end_minutes):
        yield model.env.timeout(5)
        assignment = (
            SupportAssignment(request, duration, "receiving", 5, model.env.event())
            if support else HumanAssignment(request, model.env.event())
        )
        yield model.human_queue.put((1, 100, 1, assignment))
        if location_aware:
            model._dispatch_nearest_human()

    def transport(current_task, planned_duration):
        yield model.env.timeout(duration)
        return duration

    model._generate_tasks = generate
    model._execute_transport = transport
    result = model.run()
    assert result["human_idle_minutes"] == pytest.approx(5)
    assert result["human_contiguous_idle_minutes"] == 0
    assert result["human_utilization"] == pytest.approx(55 / 60)
    assert len(model.active_human_assignments) == 1

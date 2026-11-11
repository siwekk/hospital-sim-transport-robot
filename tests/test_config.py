from hospital_sim.config import load_config, scenario_config


def test_reference_config_loads():
    config = load_config("configs/hospital_reference.yaml")
    assert config["model"]["beds"] == 200


def test_scenario_does_not_modify_base():
    base = load_config("configs/hospital_reference.yaml")
    scenario = scenario_config(
        base,
        policy="human_only",
        fleet_size=0,
        demand_multiplier=1.0,
        reliability=0.98,
    )
    assert scenario["robots"]["fleet_size"] == 0
    assert base["robots"]["fleet_size"] == 2


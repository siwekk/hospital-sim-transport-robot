from hospital_sim.config import load_config, scenario_config
from hospital_sim.simulation import HospitalSimulation
from scripts.run_verification import audit_simulation


def test_request_conservation_and_event_accounting():
    base = load_config("configs/hospital_reference.yaml")
    base["model"]["warmup_days"] = 0
    base["model"]["simulation_days"] = 0.25
    config = scenario_config(
        base,
        policy="overflow_hybrid",
        fleet_size=2,
        demand_multiplier=1.0,
        reliability=0.98,
    )
    simulation = HospitalSimulation(config, seed=123)
    result = simulation.run()
    checks = audit_simulation(simulation, result)
    assert all(checks.values())

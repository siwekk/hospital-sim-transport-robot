"""Fixed elevator delay that includes the mean wait of the queue model.

Usage (from artykul_1/code):
    python scripts/run_delay_wait.py --workers 12
    python scripts/run_delay_wait.py --control --seeds 2 --out results_control

Expands block M4_delay_wait of configs/design_art1_simpat_r3.yaml with the job builder of
M1_model_factorial. Every trip over a route with an elevator takes the constant extra
wait set for its roster and number of cars. The simulator file and the stored designs
are not modified. --control sets the wait to zero, which must reproduce the delay
cells of M1_model_factorial.
"""

from __future__ import annotations

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "scripts"), str(CODE / "src")]

import run_design as rd  # noqa: E402
from hospital_sim.simulation import HospitalSimulation  # noqa: E402

BLOCK = "M4_delay_wait"
DESIGN = CODE / "configs" / "design_art1_simpat_r3.yaml"
KEY = "fixed_elevator_wait_minutes"
CONTROL = "--control" in sys.argv
_expand, _manifest, _execute_route = rd.expand, rd.manifest, HospitalSimulation._execute_route


def _route_with_wait(self, origin, destination, planned_duration, *, measured, robot=False):
    duration = yield from _execute_route(
        self, origin, destination, planned_duration, measured=measured, robot=robot
    )
    hospital = self.config["hospital"]
    wait = float(hospital.get(KEY, 0.0))
    if wait <= 0 or hospital.get("explicit_elevator_contention", False):
        return duration
    if self.router.estimate(origin, destination).elevator_rides <= 0:
        return duration
    yield self.env.timeout(wait)
    if measured:
        self.metrics.elevator_requests += 1
        self.metrics.elevator_wait_minutes += wait
    return duration + wait


def expand(design, block, seed_limit=None):
    if block != BLOCK:
        return _expand(design, block, seed_limit)
    spec = design["blocks"][BLOCK]
    jobs = []
    for cars, waits in spec["wait_minutes"].items():
        part = _expand({**design, "blocks": {"M1_model_factorial": spec}},
                       "M1_model_factorial", seed_limit)
        for job in part:
            wait = 0.0 if CONTROL else float(waits[job["labels"]["staffing"]])
            job["block"] = BLOCK
            job["labels"] = {**job["labels"], "elevator": "delay_wait", "cars": int(cars),
                             "wait": wait}
            job["cell_id"] = "|".join(f"{k}={job['labels'][k]}" for k in sorted(job["labels"]))
            job["overrides"]["hospital"][KEY] = wait
        jobs.extend(part)
    return jobs


def manifest(*args, **kwargs):
    record = _manifest(*args, **kwargs)
    record["code"]["scripts/run_delay_wait.py"] = rd._sha256(Path(__file__))
    return record


# Patched at import, so worker processes started by spawn or forkserver get it as well.
HospitalSimulation._execute_route = _route_with_wait
rd.expand, rd.manifest = expand, manifest

if __name__ == "__main__":
    if CONTROL:
        sys.argv.remove("--control")
    if "--block" not in sys.argv:
        sys.argv += ["--block", BLOCK]
    if "--design" not in sys.argv:
        sys.argv += ["--design", str(DESIGN)]
    rd.main()

"""Queue cells of the modelling-choice factorial (M1) at another elevator capacity.

Usage (from the repository root):
    python -I scripts/run_factorial_cars.py --workers 12

Expands block M3_factorial_3cars of configs/design_art1_simpat_r2.yaml with the job
builder of M1_model_factorial and adds one override, elevator_bank_capacity. The
runner, the simulator and the stored designs are not modified.
"""

from __future__ import annotations

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "scripts"), str(CODE / "src")]

import run_design as rd  # noqa: E402

BLOCK = "M3_factorial_3cars"
DESIGN = CODE / "configs" / "design_art1_simpat_r2.yaml"
_expand = rd.expand


def expand(design, block, seed_limit=None):
    if block != BLOCK:
        return _expand(design, block, seed_limit)
    spec = design["blocks"][BLOCK]
    cars = int(spec["cars"])
    jobs = _expand({**design, "blocks": {"M1_model_factorial": spec}}, "M1_model_factorial",
                   seed_limit)
    for job in jobs:
        job["block"] = BLOCK
        job["labels"] = {**job["labels"], "cars": cars}
        job["cell_id"] = "|".join(f"{key}={job['labels'][key]}" for key in sorted(job["labels"]))
        job["overrides"]["hospital"]["elevator_bank_capacity"] = cars
    return jobs


rd.expand = expand

if __name__ == "__main__":
    if "--block" not in sys.argv:
        sys.argv += ["--block", BLOCK]
    if "--design" not in sys.argv:
        sys.argv += ["--design", str(DESIGN)]
    rd.main()

"""Rerun selected stored jobs with the current code and compare every numeric field.

Usage: python -I scripts/check_identity.py BLOCK [DESIGN] [N]
Runs the first N jobs of a block (spread over policies) and reports any field that differs
from results/BLOCK/runs.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))
sys.path.insert(0, str(CODE / "src"))
import run_design as rd  # noqa: E402
from hospital_sim.config import load_config  # noqa: E402


def main() -> None:
    block = sys.argv[1]
    design_path = Path(sys.argv[2]) if len(sys.argv) > 2 else CODE / "configs" / "design_art1.yaml"
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    design = rd.load_design(design_path)
    base = load_config(CODE / "configs" / design["base_config"])
    operations = yaml.safe_load((CODE / "configs" / design["robot_operations_config"]).read_text(
        encoding="utf-8"))
    operations = operations["robot_operations"]
    stored = {}
    for line in (CODE / "results" / block / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        stored[(row["cell_id"], row["policy_key"], row["seed"])] = row
    jobs = rd.expand(design, block)
    by_policy: dict[str, list] = {}
    for job in jobs:
        by_policy.setdefault(job["policy"], []).append(job)
    chosen = [group[0] for group in by_policy.values()][:count]
    rd._initialize(str(CODE / design["parameters"]))
    bad = 0
    for job in chosen:
        config, mix = rd.build_config(design, base, operations, job)
        row = rd.run_job((job, config, mix))["row"]
        ref = stored[(job["cell_id"], job["policy"], job["seed"])]
        diffs = [k for k, v in ref.items()
                 if isinstance(v, (int, float)) and k not in {"wall_seconds"} and row.get(k) != v]
        bad += bool(diffs)
        print(job["cell_id"], job["policy"], job["seed"], "IDENTICAL" if not diffs else f"DIFF {diffs[:6]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

"""Reconcile human-only levels with arXiv:2610.05971v1 (article 1, SIMPAT).

    python -I scripts/reconcile_preprint.py --workers 12

Runs the preprint's confirmation cells (H only, 25 min deadline, rosters high
and moderate, source and balanced mixes, 2 and 4 elevator servers, seeds
20261120-20261149, 7 + 30 days) in three arms:

  preprint_fix_off  preprint config builder (run_operational_study), C9 off
  preprint_fix_on   the same with the shift-end fix (C9) on
  design_fix_on     article 1 config builder (run_design.build_config), C9 on

Writes results/reconcile_preprint/runs.jsonl (resumable).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_design
import run_operational_study as ops

from hospital_sim.config import load_config
from hospital_sim.experiment import load_parameters
from hospital_sim.simulation import run_simulation

ROSTERS = {"high": {"name": "high", "night": 15, "day": 60, "evening": 50},
           "moderate": {"name": "moderate", "night": 8, "day": 30, "evening": 24}}
BALANCED = {"specimen": 0.40, "medication": 0.30, "supply": 0.20, "instrument": 0.10}
SEEDS = range(20261120, 20261150)
OUT = Path("results/reconcile_preprint/runs.jsonl")
KEEP = ["late_or_incomplete_fraction", "urgent_late_fraction", "mean_cycle_minutes",
        "mean_elevator_wait_minutes", "incomplete", "created", "scenario_hash"]
PARAMETERS: dict | None = None


def _init(path: str) -> None:
    global PARAMETERS
    PARAMETERS = load_parameters(path)


def jobs() -> list[dict]:
    design_ops = yaml.safe_load(Path("configs/operational_study_elev4.yaml").read_text("utf-8"))
    base = load_config(Path("configs") / design_ops["base_config"])
    operations = yaml.safe_load(Path("configs/revision_experiments.yaml").read_text("utf-8"))
    operations = operations["robot_operations"]
    art1 = run_design.load_design(Path("configs/design_art1.yaml"))
    out = []
    for roster_name, roster in ROSTERS.items():
        for mix in ("source", "balanced"):
            for servers in (2, 4):
                scenario = {"staffing": roster, "staffing_name": roster_name,
                            "specimen_deadline": 25, "mix": mix, "policy": "human_only",
                            "fleet": 0, "variant": f"{roster_name}_d25_{mix}_human_only"}
                old = ops._config_for(base, design_ops, operations, scenario, "confirmation")
                old["hospital"]["elevator_bank_capacity"] = servers
                job = {"policy": "H", "overrides": {
                    "staffing": roster, "task_mix": mix,
                    "hospital": {"elevator_bank_capacity": servers}}}
                new, _ = run_design.build_config(art1, base, operations, job)
                for arm, config, fix in (("preprint_fix_off", old, False),
                                         ("preprint_fix_on", old, True),
                                         ("design_fix_on", new, True)):
                    config = deepcopy(config)
                    config["hospital"]["fix_shift_end_race"] = fix
                    for seed in SEEDS:
                        out.append({"arm": arm, "staffing": roster_name, "mix": mix,
                                    "servers": servers, "seed": seed, "config": config})
    return out


def run(job: dict) -> dict:
    parameters = deepcopy(PARAMETERS)
    if job["mix"] == "balanced":
        parameters["task_mix"] = dict(BALANCED)
    result = run_simulation(job["config"], parameters, seed=job["seed"])
    row = {k: job[k] for k in ("arm", "staffing", "mix", "servers", "seed")}
    row.update({k: result.get(k) for k in KEEP})
    return row


def key(row: dict) -> str:
    return f"{row['arm']}#{row['staffing']}#{row['mix']}#{row['servers']}#{row['seed']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--parameters", default="data/processed/combined_parameters.json")
    args = parser.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = {key(json.loads(line)) for line in OUT.read_text("utf-8").splitlines()}
    todo = [job for job in jobs() if key(job) not in done]
    print(f"{len(todo)} runs to do, {len(done)} done", flush=True)
    with OUT.open("a", encoding="utf-8") as handle, ProcessPoolExecutor(
            args.workers, initializer=_init, initargs=(args.parameters,)) as pool:
        for count, row in enumerate(pool.map(run, todo, chunksize=1), start=1):
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if count % 60 == 0:
                print(f"{count}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()

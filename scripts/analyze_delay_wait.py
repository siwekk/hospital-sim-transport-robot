"""Numbers for block M4_delay_wait: a fixed elevator delay that includes the mean wait.

Usage (from the repository root, with the Zenodo results unpacked into results/):
    python -I scripts/analyze_delay_wait.py
    python -I scripts/analyze_delay_wait.py --results results --out results/numbers_delay_wait.json

Reads M1_model_factorial, M3_factorial_3cars and M4_delay_wait and writes one JSON file:
1. the mean wait per elevator trip under human transport in the queue cells of M1 (four
   cars) and M3 (three cars), which must equal the waits set in the design;
2. the late or incomplete share, urgent lateness and mean completion time under human
   transport, and the paired effects of RI, PX and ARAD against it, for the queue, the
   fixed delay and the fixed delay with the mean wait;
3. the paired ARAD minus PX and RI minus PX contrasts in every cell.
If the control runs with zero wait are present (results/validation/control_M4_zero_wait),
they are compared with the fixed-delay cells of M1. Effects are percentage points, or
minutes for completion time, as [mean, lower, upper] with 95% Student t intervals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE = Path(__file__).resolve().parents[1]
RULES = ("RI", "PX", "ARAD")
OUTCOMES = ("late_or_incomplete", "urgent_late_or_incomplete", "mean_cycle_minutes")
NOT_COMPARED = {"block", "cell_id", "wall_seconds", "scenario_hash", "label_elevator",
                "label_cars", "label_wait"}
CELL = ("label_staffing", "label_pickup", "label_handoff", "policy_key", "seed")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def frame(rows: list[dict]) -> pd.DataFrame:
    data = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))}
                         for r in rows])
    data["late_or_incomplete"] = 100 * data["late_or_incomplete_fraction"]
    data["urgent_late_or_incomplete"] = (
        100 * (data["urgent_late"] + data["urgent_incomplete"]) / data["urgent_created"])
    return data


def paired(values: pd.Series) -> list[float]:
    x = values.to_numpy(float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [round(float(v), 4) for v in (x.mean(), x.mean() - half, x.mean() + half)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=CODE / "results")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    raw_m1 = read(args.results / "M1_model_factorial" / "runs.jsonl")
    m1, m3, m4 = (frame(raw_m1), frame(read(args.results / "M3_factorial_3cars" / "runs.jsonl")),
                  frame(read(args.results / "M4_delay_wait" / "runs.jsonl")))
    m1 = m1[m1.label_pickup == "explicit"]
    queue = {4: m1[m1.label_elevator == "queue"], 3: m3}
    delay = m1[m1.label_elevator == "delay"]
    sources = {(cars, name): data for cars in (4, 3) for name, data in (
        ("queue", queue[cars]), ("delay", delay), ("delay_wait", m4[m4.label_cars == cars]))}
    out: dict = {"runs_M4": len(m4), "mean_wait_minutes": {}, "cells": {}}

    for cars in (4, 3):
        for staffing in ("moderate", "lean"):
            human = queue[cars].query("policy_key == 'H' and label_staffing == @staffing")
            wait = human.elevator_wait_minutes.sum() / human.elevator_requests.sum()
            used = m4.query("label_cars == @cars and label_staffing == @staffing").label_wait
            assert used.nunique() == 1 and round(wait, 4) == used.iloc[0], (cars, staffing, wait)
            out["mean_wait_minutes"][f"{cars}_cars|{staffing}"] = round(float(wait), 4)

    for (cars, elevator), data in sources.items():
        for staffing in ("moderate", "lean"):
            for handoff in ("staffed", "outside"):
                def runs(policy: str) -> pd.DataFrame:
                    arrangement = "staffed" if policy == "H" else handoff
                    part = data[(data.label_staffing == staffing) & (data.policy_key == policy)
                                & (data.label_handoff == arrangement)]
                    part = part.set_index("seed").sort_index()
                    assert len(part) == 30 and part.index.is_unique
                    return part

                human, cell = runs("H"), {}
                for outcome in OUTCOMES:
                    effect = {p: runs(p)[outcome] - human[outcome] for p in RULES}
                    cell[outcome] = {
                        "H": round(float(human[outcome].mean()), 4),
                        **{p: paired(effect[p]) for p in RULES},
                        "ARAD-PX": paired(effect["ARAD"] - effect["PX"]),
                        "RI-PX": paired(effect["RI"] - effect["PX"])}
                out["cells"][f"{cars}_cars|{elevator}|{staffing}|{handoff}"] = cell

    control = args.results / "validation" / "control_M4_zero_wait" / "runs.jsonl"
    if control.exists():
        stored = {tuple(r[k] for k in CELL): r for r in raw_m1 if r["label_elevator"] == "delay"}
        rows = read(control)
        different = 0
        for row in rows:
            twin = stored[tuple(row[k] for k in CELL)]
            fields = (set(row) | set(twin)) - NOT_COMPARED
            different += any(row.get(k) != twin.get(k) for k in fields)
        out["control_zero_wait"] = {"runs": len(rows), "different_from_M1": different}

    target = args.out or args.results / "numbers_delay_wait.json"
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{target}: {len(out['cells'])} cells, waits {out['mean_wait_minutes']}, "
          f"control {out.get('control_zero_wait')}")


if __name__ == "__main__":
    main()

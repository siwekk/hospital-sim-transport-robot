"""Summaries for blocks E1 (lean roster) and E0 (run length, JIRS consistency).

    python scripts/analyze_e0_e1.py --results results \
        --jirs ../../github_repo/hospital-robot-staff-support/main_runs_subset.csv

Writes results/analysis_e0_e1.json and prints the decisions that the design
needs (lean_candidates after screening, lean_roster after confirmation).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

T975 = {4: 2.776, 9: 2.262, 14: 2.145, 19: 2.093, 29: 2.045}


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _ci(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    if len(values) < 2:
        return mean, float("nan")
    t = T975.get(len(values) - 1, 1.96)
    return mean, t * statistics.stdev(values) / math.sqrt(len(values))


def summarize_e1(rows: list[dict], criteria: dict) -> dict:
    out: dict = {}
    for stage in ("screening", "confirmation"):
        by_scale: dict[str, list[dict]] = {}
        for row in rows:
            if row["label_stage"] == stage:
                by_scale.setdefault(row["label_scale"], []).append(row)
        table = []
        for scale, runs in sorted(by_scale.items(), key=lambda item: float(item[0])):
            late, late_hw = _ci([r["late_or_incomplete_fraction"] for r in runs])
            urgent, _ = _ci([r["urgent_late_fraction"] for r in runs])
            incomplete = statistics.mean(r["incomplete"] for r in runs)
            feasible = (late <= criteria["late_max"] and urgent <= criteria["urgent_late_max"]
                        and incomplete < criteria["incomplete_mean_max"])
            table.append({
                "scale": float(scale), "runs": len(runs),
                "roster": {k: runs[0][f"staff_{k}"] for k in ("night", "day", "evening")},
                "staffed_hours": runs[0]["staffed_hours_per_day"],
                "late_or_incomplete": late, "late_half_width": late_hw,
                "urgent_late": urgent, "incomplete_mean": incomplete,
                "utilization": statistics.mean(r["human_utilization"] for r in runs),
                "feasible": feasible,
            })
        out[stage] = table
    feasible = [row["scale"] for row in out["screening"] if row["feasible"]]
    out["suggested_lean_candidates"] = sorted(feasible)[:3]
    confirmed = [row for row in out["confirmation"] if row["feasible"]]
    if confirmed:
        best = min(confirmed, key=lambda row: row["staffed_hours"])
        out["suggested_lean_roster"] = best["roster"]
    return out


def summarize_horizon(rows: list[dict]) -> dict:
    cells: dict[tuple, list[float]] = {}
    for row in rows:
        key = (row["label_warmup"], row["label_measured"], row["policy_key"])
        cells.setdefault(key, []).append(row["late_or_incomplete_fraction"])
    table = []
    for (warmup, measured, policy), values in sorted(cells.items()):
        mean, half = _ci(values)
        table.append({"warmup": warmup, "measured": measured, "policy": policy,
                      "runs": len(values), "late_or_incomplete": mean, "half_width": half})
    for row in table:
        reference = next((r for r in table if r["policy"] == row["policy"]
                          and r["warmup"] == 7 and r["measured"] == 30), None)
        if reference:
            row["difference_to_7_30"] = row["late_or_incomplete"] - reference["late_or_incomplete"]
            row["within_half_reference_ci"] = (
                abs(row["difference_to_7_30"]) <= reference["half_width"] / 2
            )
    return {"cells": table}


def compare_jirs(rows: list[dict], jirs_csv: Path) -> dict:
    import csv

    jirs = {}
    with jirs_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["policy"] == "human_only" and row["mode"] == "mobile"
                    and float(row["background_fraction"]) == 0.0
                    and float(row["information_lag"]) == 0.0):
                jirs[int(row["seed"])] = row
    pairs = []
    for row in rows:
        other = jirs.get(int(row["seed"]))
        if other is None:
            continue
        pairs.append({
            "seed": row["seed"],
            "created": (row["created"], int(other["created"])),
            "late_fraction": (row["late_fraction"], float(other["late_fraction"])),
        })
    identical = sum(p["created"][0] == p["created"][1]
                    and abs(p["late_fraction"][0] - p["late_fraction"][1]) < 1e-12
                    for p in pairs)
    summary = {"seeds_compared": len(pairs), "identical": identical}
    if pairs:
        summary["mean_late_art1"] = statistics.mean(p["late_fraction"][0] for p in pairs)
        summary["mean_late_jirs"] = statistics.mean(p["late_fraction"][1] for p in pairs)
        summary["mean_created_art1"] = statistics.mean(p["created"][0] for p in pairs)
        summary["mean_created_jirs"] = statistics.mean(p["created"][1] for p in pairs)
        summary["pairs"] = pairs
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--jirs", type=Path)
    parser.add_argument("--design", type=Path, default=Path("configs/design_art1.yaml"))
    args = parser.parse_args()
    import yaml

    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    summary = {
        "E1_lean": summarize_e1(_rows(args.results / "E1_lean" / "runs.jsonl"),
                                design["blocks"]["E1_lean"]["criteria"]),
        "E0_horizon": summarize_horizon(_rows(args.results / "E0_horizon" / "runs.jsonl")),
    }
    if args.jirs:
        summary["E0_jirs_consistency"] = compare_jirs(
            _rows(args.results / "E0_jirs_consistency" / "runs.jsonl"), args.jirs)
    (args.results / "analysis_e0_e1.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in summary.items()}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()

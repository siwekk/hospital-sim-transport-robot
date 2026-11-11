"""Analysis of the supplementary blocks S1-S3 (exploratory, added after E2-E10).

Usage (from artykul_1/code):
    python -I scripts/analyze_supplement.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE = Path(__file__).resolve().parents[1]
OUT = CODE / "results" / "analysis_strengthen"
LATE = "late_or_incomplete_fraction"


def runs(block: str) -> pd.DataFrame:
    path = CODE / "results" / block / "runs.jsonl"
    return pd.DataFrame(json.loads(line) for line in path.read_text().splitlines())


def paired(difference: pd.Series) -> dict:
    values = difference.dropna().to_numpy() * 100.0
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return {"diff_pp": float(values.mean()), "low": float(values.mean() - half),
            "high": float(values.mean() + half), "n": int(len(values))}


def substitute() -> dict:
    """Extra transporters instead of robots: what a perfect substitute could gain."""
    s1 = runs("S1_substitute")
    e2 = runs("E2_main")
    e2 = e2[(e2.task_mix == "balanced") & (e2.label_deadline == 25)]
    out = {}
    rows = []
    for staffing in ("moderate", "lean"):
        base = e2[(e2.label_staffing == staffing) & (e2.policy_key == "H")].set_index("seed")
        cell = {"H_percent": float(base[LATE].mean() * 100),
                "H_urgent_percent": float(base.urgent_late_fraction.mean() * 100)}
        for extra, group in s1[s1.label_staffing == staffing].groupby("label_extra"):
            group = group.set_index("seed")
            cell[f"plus_{extra}_transporters"] = {
                **paired(group[LATE] - base[LATE]),
                "staffed_hours": float(group.staffed_hours_per_day.mean()),
            }
            rows.append({"staffing": staffing, "arm": f"H+{extra}",
                         **paired(group[LATE] - base[LATE])})
        for policy, group in e2[(e2.label_staffing == staffing)
                                & (e2.policy_key != "H")].groupby("policy_key"):
            group = group.set_index("seed")
            cell[f"rule_{policy}"] = {**paired(group[LATE] - base[LATE]),
                                      "coverage_percent": float(group.robot_coverage.mean() * 100)}
            rows.append({"staffing": staffing, "arm": policy,
                         **paired(group[LATE] - base[LATE])})
        out[staffing] = cell
    pd.DataFrame(rows).round(3).to_csv(OUT / "S1_substitute_vs_rules.csv", index=False)
    return out


def positioning() -> dict:
    s2 = runs("S2_idle_positioning")
    out = {}
    rows = []
    for (staffing, servers), cell in s2.groupby(["label_staffing", "label_servers"]):
        table = cell.pivot_table(index="seed", columns=["label_positioning", "policy_key"],
                                 values=LATE)
        wait = cell.groupby(["label_positioning", "policy_key"]).mean_elevator_wait_minutes.mean()
        util = cell.groupby(["label_positioning", "policy_key"]).human_utilization.mean()
        entry = {}
        for place in ("stay", "base"):
            entry[place] = {
                "H_percent": float(table[(place, "H")].mean() * 100),
                "H_urgent_percent": float(
                    cell[(cell.label_positioning == place) & (cell.policy_key == "H")]
                    .urgent_late_fraction.mean() * 100),
                "RI_minus_H": paired(table[(place, "RI")] - table[(place, "H")]),
                "H_elevator_wait_min": float(wait[(place, "H")]),
                "H_utilization": float(util[(place, "H")]),
            }
            rows.append({"staffing": staffing, "servers": servers, "positioning": place,
                         "H_percent": entry[place]["H_percent"],
                         **{f"RI_minus_H_{k}": v for k, v in entry[place]["RI_minus_H"].items()}})
        entry["base_minus_stay_H"] = paired(table[("base", "H")] - table[("stay", "H")])
        out[f"{staffing}|{servers}"] = entry
    pd.DataFrame(rows).round(3).to_csv(OUT / "S2_idle_positioning.csv", index=False)
    return out


def elevator_reproduction() -> dict:
    """S3 repeats E3 with extra logging; the outcomes must be identical."""
    keys = ["cell_id", "policy_key", "seed"]
    fields = ["created", "completed", "late", "urgent_late", "robot_completed",
              "elevator_requests", "elevator_wait_minutes", LATE]
    e3 = runs("E3_elevator").set_index(keys)[fields].sort_index()
    s3 = runs("S3_elevator_scv").set_index(keys)[fields].sort_index()
    same = bool(e3.index.equals(s3.index))
    worst = float((e3 - s3).abs().to_numpy().max()) if same else float("nan")
    return {"runs": len(s3), "same_keys": same, "max_abs_difference": worst}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"S1_substitute": substitute(), "S2_idle_positioning": positioning(),
               "S3_reproduces_E3": elevator_reproduction()}
    (OUT / "summary_supplement.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

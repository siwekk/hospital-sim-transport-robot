"""First-pass analysis of blocks E2-E10 (article 1, SIMPAT).

    python scripts/analyze_main.py --results results

Paired differences are taken against human transport (H) with the same seed
in the same cell; intervals are 95% Student t over seeds. The 8 pre-specified
E2 contrasts are Holm adjusted, everything else is descriptive.
Writes results/analysis_main/*.csv and results/analysis_main/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUTCOMES = ["late_or_incomplete_fraction", "urgent_late_fraction", "mean_cycle_minutes",
            "mean_elevator_wait_minutes", "elevator_utilization", "robot_coverage"]


def load(results: Path, block: str) -> pd.DataFrame:
    path = results / block / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return pd.DataFrame(rows)


def interval(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return {"mean": mean, "low": np.nan, "high": np.nan, "n": n, "p": np.nan}
    se = values.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    p = float(2 * stats.t.sf(abs(mean / se), n - 1)) if se > 0 else (0.0 if mean else 1.0)
    return {"mean": mean, "low": mean - half, "high": mean + half, "n": n, "p": p}


def paired_vs(data: pd.DataFrame, reference: pd.DataFrame, keys: list[str],
              outcome: str = "late_or_incomplete_fraction",
              group_keys: list[str] | None = None) -> pd.DataFrame:
    """Policy minus reference by seed; pairs on keys, reports per group_keys cell."""
    ref = reference[keys + ["seed", outcome]].rename(columns={outcome: "ref"})
    merged = data.merge(ref, on=keys + ["seed"], how="inner")
    keys = group_keys or keys
    out = []
    for group, frame in merged.groupby(keys + ["policy_key"], dropna=False):
        diff = interval(100 * (frame[outcome] - frame["ref"]))  # percentage points
        out.append({**dict(zip(keys + ["policy_key"], group, strict=True)),
                    "level": 100 * frame[outcome].mean(), "ref_level": 100 * frame["ref"].mean(),
                    "diff_pp": diff["mean"], "low": diff["low"], "high": diff["high"],
                    "n": diff["n"], "p": diff["p"],
                    "coverage": 100 * frame["robot_coverage"].mean()})
    return pd.DataFrame(out)


def means(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    table = data.groupby(keys + ["policy_key"], dropna=False)[OUTCOMES].mean().reset_index()
    for column in ("late_or_incomplete_fraction", "urgent_late_fraction", "robot_coverage"):
        table[column] = 100 * table[column]
    return table


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def e2(results: Path) -> dict:
    data = load(results, "E2_main")
    keys = ["label_staffing", "label_mix", "label_deadline"]
    contrasts = paired_vs(data[data.policy_key != "H"], data[data.policy_key == "H"], keys)
    primary = contrasts[(contrasts.label_mix == "balanced") & (contrasts.label_deadline == 25)
                        & contrasts.policy_key.isin(["RI", "ARAD", "PX", "CD"])].copy()
    primary["p_holm"] = holm(primary["p"].tolist())
    return {"contrasts": contrasts, "primary": primary, "means": means(data, keys)}


def e3(results: Path) -> dict:
    data = load(results, "E3_elevator")
    keys = ["label_staffing", "label_servers", "label_cycle"]
    contrasts = paired_vs(data[data.policy_key != "H"], data[data.policy_key == "H"], keys)
    # Infrastructure effect: H at each capacity minus H at 4 servers (same cycle, roster).
    human = data[data.policy_key == "H"]
    four = human[human.label_servers == 4][["label_staffing", "label_cycle", "seed",
                                             "late_or_incomplete_fraction"]]
    four = four.rename(columns={"late_or_incomplete_fraction": "ref"})
    merged = human.merge(four, on=["label_staffing", "label_cycle", "seed"])
    infra = []
    for group, frame in merged.groupby(["label_staffing", "label_servers", "label_cycle"]):
        diff = interval(100 * (frame.late_or_incomplete_fraction - frame.ref))
        infra.append({"label_staffing": group[0], "label_servers": group[1],
                      "label_cycle": group[2], "diff_vs_4_servers_pp": diff["mean"],
                      "low": diff["low"], "high": diff["high"]})
    return {"contrasts": contrasts, "means": means(data, keys), "infrastructure": pd.DataFrame(infra)}


def simple_block(results: Path, block: str, keys: list[str],
                 reference: pd.DataFrame | None = None, ref_keys: list[str] | None = None
                 ) -> dict:
    data = load(results, block)
    if reference is None:
        reference, ref_keys = data[data.policy_key == "H"], keys
    contrasts = paired_vs(data[data.policy_key != "H"], reference, ref_keys or [],
                          group_keys=keys)
    return {"contrasts": contrasts, "means": means(data, keys)}


def e9(results: Path) -> dict:
    data = load(results, "E9_lhs")
    factors = [c for c in data.columns if c.startswith("lhs_")]
    pivot = data.groupby(["label_point", "policy_key"])["late_or_incomplete_fraction"].mean()
    pivot = pivot.unstack("policy_key")
    design = data.groupby("label_point")[factors].first().loc[pivot.index]
    targets = {"H": pivot["H"], "RI": pivot["RI"], "RI_minus_H": pivot["RI"] - pivot["H"]}
    rows = []
    ranks_x = design.rank().to_numpy()
    ranks_x = (ranks_x - ranks_x.mean(0)) / ranks_x.std(0)
    for name, target in targets.items():
        y = target.rank().to_numpy()
        y = (y - y.mean()) / y.std()
        coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), ranks_x]), y, rcond=None)
        fitted = np.column_stack([np.ones(len(y)), ranks_x]) @ coef
        r2 = 1 - ((y - fitted) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        for factor, value in zip(factors, coef[1:], strict=True):
            rows.append({"outcome": name, "factor": factor[4:], "srrc": value, "r2": r2})
    return {"srrc": pd.DataFrame(rows)}


def e10(results: Path) -> dict:
    path = results / "E10_mission_log" / "missions.jsonl"
    missions = pd.DataFrame([json.loads(line) for line in path.read_text("utf-8").splitlines()])
    runs = load(results, "E10_mission_log")[["cell_id", "policy_key", "label_staffing"]]
    missions = missions.merge(runs.drop_duplicates(), on=["cell_id", "policy_key"])
    missions["realized"] = missions.completed_at - missions.admitted_at
    missions["error"] = missions.realized - missions.pred_total
    components = {
        "acquire_wait": missions.acquire_wait,
        "forced_charge": missions.forced_charge,
        "pickup_travel_deviation": missions.pickup_travel - missions.pred_pickup,
        "pickup_elevator_wait": missions.pickup_elevator_wait,
        "loading_wait": missions.loading_wait,
        "coordination": missions.coordination,
        "recovery": missions.recovery,
        "transport_travel_deviation": missions.transport_travel - missions.pred_transport,
        "transport_elevator_wait": missions.transport_elevator_wait,
        "receiving_wait": missions.receiving_wait,
        "minus_inflation": -(missions.pred_total - missions.pred_base),
    }
    for name, values in components.items():
        missions[name] = values
    rows = []
    for (staffing, policy), frame in missions.groupby(["label_staffing", "policy_key"]):
        row = {"label_staffing": staffing, "policy_key": policy, "missions": len(frame),
               "late_share": 100 * frame.late.mean(), "mean_error": frame.error.mean(),
               "mean_pred_total": frame.pred_total.mean(), "mean_realized": frame.realized.mean()}
        row.update({name: frame[name].mean() for name in components})
        rows.append(row)
    return {"decomposition": pd.DataFrame(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.results / "analysis_main"
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}
    for name, table in e2(args.results).items():
        tables[f"E2_{name}"] = table
    for name, table in e3(args.results).items():
        tables[f"E3_{name}"] = table
    for block, keys in [("E4_passengers", ["label_passengers", "label_servers"]),
                        ("E5_pickup_ablation", ["label_pickup", "label_servers"]),
                        ("E8_layout", ["label_layout"])]:
        group = ["label_layout", "label_fleet"] if block == "E8_layout" else keys
        result = simple_block(args.results, block, group, ref_keys=keys)
        for name, table in result.items():
            tables[f"{block}_{name}"] = table
    e6 = load(args.results, "E6_fleet_charging")
    human_ref = e6[e6.policy_key == "H"]
    for block, keys in [("E6_fleet_charging", ["label_fleet", "label_battery",
                                               "label_chargers", "label_power"]),
                        ("E7_cleaning", ["label_cleaning", "label_stations", "label_fleet"])]:
        result = simple_block(args.results, block, keys, reference=human_ref, ref_keys=[])
        for name, table in result.items():
            tables[f"{block}_{name}"] = table
    tables.update({f"E9_{k}": v for k, v in e9(args.results).items()})
    tables.update({f"E10_{k}": v for k, v in e10(args.results).items()})
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    summary = {name: json.loads(table.to_json(orient="records")) for name, table in tables.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {len(tables)} tables to {out}")


if __name__ == "__main__":
    main()

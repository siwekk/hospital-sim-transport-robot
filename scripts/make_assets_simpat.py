"""Tables, figure and numbers added in version 1.2 (factorial experiment, Sobol design).

Usage (from the repository root, with the Zenodo results unpacked into results/):
    python -I scripts/make_assets_simpat.py
Reads results/ (E2, E9, R1, S3 queue check, M1, M2) and writes
assets/tables/{crn,queue,factorial,sobol}.tex, assets/figures/sobol.pdf and
assets/numbers_simpat.json. Blocks that are not present are skipped.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_assets as base  # noqa: E402
from make_assets import BLUE, INK, LATE, RED, RESULTS, TAB, FIG, plt, signed, fmt

HERE = Path(__file__).resolve().parent
FACTORS = {"elevator_bank_capacity": "Elevator cars", "elevator_cycle_minutes": "Elevator cycle",
           "demand_multiplier": "Demand", "human_speed_m_per_min": "Walking speed",
           "coordination_minutes_mean": "Coordination time",
           "handling_multiplier": "Handling time", "congestion_sigma": "Congestion spread",
           "robot_speed_m_per_min": "Robot speed", "reliability": "Robot reliability"}
RULE_NAMES = {"RI": "Robot if idle", "CD": "Class dedicated", "ARAD": "ARAD", "PX": "Proximity"}


def write(name: str, lines: list[str]) -> None:
    base.write(name, lines)


def load(block: str) -> pd.DataFrame | None:
    frames = []
    for path in sorted(RESULTS.glob(f"{block}*/runs.jsonl")):
        frames.append(pd.DataFrame(json.loads(line) for line in path.read_text().splitlines()))
    if not frames:
        return None
    data = pd.concat(frames, ignore_index=True)
    return data.drop_duplicates(subset=["cell_id", "policy_key", "seed"])


# ------------------------------------------------------------------ common random numbers

def table_crn(numbers: dict) -> None:
    e2 = base.main_cells(base.runs("E2_main"))
    lines, rows = [], {}
    for staffing, label in base.ROSTERS:
        cell = e2[e2.label_staffing == staffing]
        human = cell[cell.policy_key == "H"].set_index("seed")[LATE] * 100
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{label}}}}}\\")
        for rule in ("ARAD", "PX", "CD", "RI"):
            robot = cell[cell.policy_key == rule].set_index("seed")[LATE] * 100
            robot = robot.loc[human.index]
            n = len(human)
            t = stats.t.ppf(0.975, n - 1)
            paired = t * (robot - human).std(ddof=1) / np.sqrt(n)
            independent = t * np.sqrt((human.var(ddof=1) + robot.var(ddof=1)) / n)
            corr = float(np.corrcoef(human, robot)[0, 1])
            factor = float((human.var(ddof=1) + robot.var(ddof=1)) / (robot - human).var(ddof=1))
            rows[f"{staffing}_{rule}"] = {"corr": corr, "vrf": factor, "half_paired": float(paired),
                                          "half_independent": float(independent)}
            lines.append(rf"\quad {RULE_NAMES[rule]} & {corr:.2f} & {fmt(paired)} & "
                         rf"{fmt(independent)} & {factor:.1f}\\")
    numbers["crn"] = rows
    vrf = [row["vrf"] for row in rows.values()]
    numbers["crn_summary"] = {"vrf_min": min(vrf), "vrf_max": max(vrf),
                              "vrf_median": float(np.median(vrf)),
                              "corr_min": min(r["corr"] for r in rows.values()),
                              "corr_max": max(r["corr"] for r in rows.values())}
    # All E2 cells (both mixes, both deadlines), for the text.
    e2_all = base.runs("E2_main")
    factors = []
    for (staffing, mix, deadline), cell in e2_all.groupby(["label_staffing", "task_mix",
                                                            "label_deadline"]):
        human = cell[cell.policy_key == "H"].set_index("seed")[LATE]
        for rule in ("ARAD", "DA", "PX", "CD", "RI"):
            robot = cell[cell.policy_key == rule].set_index("seed")[LATE].loc[human.index]
            factors.append(float((human.var() + robot.var()) / (robot - human).var()))
    numbers["crn_all_e2"] = {"n": len(factors), "min": min(factors), "max": max(factors),
                             "median": float(np.median(factors))}
    write("crn.tex", lines)


# ------------------------------------------------------------------ queueing approximations

def table_queue(numbers: dict) -> None:
    data = pd.read_csv(RESULTS / "validation" / "elevator_queue_S3_elevator_scv.csv")
    calm = data[(data.max_day_hour_rho < 0.95) & (data.wait_simulated > 0.01)]
    peak = data[(data.peak_hour_rho < 0.95) & (data.wait_simulated > 0.01)]
    stable = data[data.wait_simulated_stable_hours > 0.01]

    def ratio(frame: pd.DataFrame, column: str, simulated: str = "wait_simulated") -> float:
        return float((frame[column] / frame[simulated]).median())

    rows = [
        ("Daily rate, pooled arrival variability", "wait_allen_cunneen"),
        ("Hourly rate averaged over days, Poisson arrivals", "wait_hourly_psa"),
        ("Hourly rate averaged over days, pooled arrival variability", "wait_hourly_psa_bursty"),
    ]
    lines, out = [], {}
    for label, column in rows:
        out[column] = {"calm": ratio(calm, column), "peak": ratio(peak, column)}
        lines.append(rf"{label} & {out[column]['calm']:.2f} & {out[column]['peak']:.2f}\\")
    out["wait_day_hour_psa"] = {"calm": ratio(calm, "wait_day_hour_psa")}
    lines.append(r"Every hour of every day, arrival variability within the hour & "
                 rf"{out['wait_day_hour_psa']['calm']:.2f} & --\\")
    out["stable_hours"] = {"ratio": ratio(stable, "wait_day_hour_psa_stable_hours",
                                          "wait_simulated_stable_hours"), "runs": len(stable)}
    numbers["queue"] = {"runs_calm": len(calm), "runs_peak": len(peak), "runs_total": len(data),
                        **out}
    write("queue.tex", lines)


# ------------------------------------------------------------------ given-data indices (E9)

def first_order_given_data(x: np.ndarray, y: np.ndarray, bins: int = 16) -> float:
    """Correlation ratio Var(E[Y|X])/Var(Y) with equal-count bins (integer X: its levels)."""
    levels = np.unique(x)
    if len(levels) <= 10:
        groups = [y[x == level] for level in levels]
    else:
        order = np.argsort(x)
        groups = np.array_split(y[order], bins)
    means = np.array([g.mean() for g in groups])
    weights = np.array([len(g) for g in groups]) / len(y)
    between = float(np.sum(weights * (means - y.mean()) ** 2))
    # Small-sample bias of the between-group variance: (k - 1) / n of the within variance.
    within = float(np.sum([((g - g.mean()) ** 2).sum() for g in groups]) / len(y))
    corrected = between - (len(groups) - 1) / len(y) * within
    return max(0.0, corrected / float(y.var()))


def e9_outcomes() -> pd.DataFrame:
    e9 = base.runs("E9_lhs")
    keys = ["label_point", "replication"]
    human = e9[e9.policy_key == "H"].set_index(keys)
    robot = e9[e9.policy_key == "RI"].set_index(keys)
    frame = human[[f"lhs_{name}" for name in FACTORS]].copy()
    frame["H"] = human[LATE] * 100
    frame["penalty"] = (robot[LATE] - human[LATE]) * 100
    return frame.reset_index()


def given_data_indices(numbers: dict) -> dict:
    frame = e9_outcomes()
    out = {}
    for outcome in ("H", "penalty"):
        y = frame[outcome].to_numpy()
        out[outcome] = {name: first_order_given_data(frame[f"lhs_{name}"].to_numpy(), y)
                        for name in FACTORS}
        out[outcome]["sum"] = float(sum(out[outcome].values()))
    numbers["given_data_first_order"] = out
    return out


# ------------------------------------------------------------------ Sobol indices (M2)

def sobol(numbers: dict, given: dict) -> None:
    data = load("M2_sobol")
    if data is None:
        print("M2_sobol: no results yet")
        return
    sample = json.loads((RESULTS.parent / "configs" / "sobol_sample_N512.json").read_text())
    rows_expected = len(sample["A"]) * (len(FACTORS) + 2) * 2
    numbers["sobol_runs"] = int(len(data))
    numbers["sobol_runs_expected"] = int(rows_expected)
    data["late"] = data[LATE] * 100
    wide = data.pivot_table(index=["label_row", "label_matrix"], columns="policy_key",
                            values="late")
    wide["penalty"] = wide["RI"] - wide["H"]
    names = list(FACTORS)
    rng = np.random.default_rng(20261216)
    result = {}
    for outcome in ("H", "penalty"):
        table = wide[outcome].unstack("label_matrix")
        table = table.dropna()
        f_a, f_b = table["A"].to_numpy(), table["B"].to_numpy()
        n = len(table)

        def estimate(index: np.ndarray) -> dict[str, tuple[float, float]]:
            a, b = f_a[index], f_b[index]
            variance = np.var(np.concatenate([a, b]), ddof=1)
            values = {}
            for name in names:
                ab = table[f"AB_{name}"].to_numpy()[index]
                first = np.mean(b * (ab - a)) / variance          # Saltelli et al. (2010)
                total = 0.5 * np.mean((a - ab) ** 2) / variance    # Jansen (1999)
                values[name] = (float(first), float(total))
            return values

        point = estimate(np.arange(n))
        boot = [estimate(rng.integers(0, n, n)) for _ in range(500)]
        result[outcome] = {
            "rows": n,
            "variance": float(np.var(np.concatenate([f_a, f_b]), ddof=1)),
            **{name: {"S": point[name][0], "ST": point[name][1],
                      "S_ci": [float(np.percentile([b[name][0] for b in boot], q)) for q in (2.5, 97.5)],
                      "ST_ci": [float(np.percentile([b[name][1] for b in boot], q)) for q in (2.5, 97.5)]}
               for name in names},
        }
        result[outcome]["sum_S"] = float(sum(point[name][0] for name in names))
        result[outcome]["sum_ST"] = float(sum(point[name][1] for name in names))
    numbers["sobol"] = result
    order = sorted(names, key=lambda name: -result["penalty"][name]["ST"])
    lines = []
    for name in order:
        h, p = result["H"][name], result["penalty"][name]
        lines.append(rf"{FACTORS[name]} & {fmt(h['S'])} & {fmt(h['ST'])} & "
                     rf"{fmt(given['H'][name])} & {fmt(p['S'])} & {fmt(p['ST'])} & "
                     rf"{fmt(given['penalty'][name])}\\")
    lines.append(r"\addlinespace")
    lines.append(rf"Sum & {fmt(result['H']['sum_S'])} & {fmt(result['H']['sum_ST'])} & "
                 rf"{fmt(given['H']['sum'])} & {fmt(result['penalty']['sum_S'])} & "
                 rf"{fmt(result['penalty']['sum_ST'])} & {fmt(given['penalty']['sum'])}\\")
    write("sobol.tex", lines)
    figure_sobol(result, order)


def figure_sobol(result: dict, order: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
    for axis, outcome, title, color in [
            (axes[0], "H", "Lateness of human transport", BLUE),
            (axes[1], "penalty", "Penalty of robot if idle", RED)]:
        for position, name in enumerate(order):
            entry = result[outcome][name]
            axis.barh(position - 0.18, max(entry["S"], 0), height=0.34, color=color, alpha=0.55,
                      label="First order" if position == 0 else None)
            axis.barh(position + 0.18, max(entry["ST"], 0), height=0.34, color=color,
                      label="Total" if position == 0 else None)
            for offset, key in ((-0.18, "S_ci"), (0.18, "ST_ci")):
                low, high = entry[key]
                axis.plot([max(low, 0), max(high, 0)], [position + offset] * 2, color=INK, lw=0.6)
        axis.set_xlim(0, 1.08)
        axis.set_title(title, loc="left")
        axis.set_xlabel("Sobol index")
        axis.grid(axis="x")
        axis.set_axisbelow(True)
        axis.legend(frameon=False, loc="lower right")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([FACTORS[name] for name in order])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "sobol.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ model factorial (M1)

def factorial(numbers: dict) -> None:
    data = load("M1_model_factorial")
    if data is None:
        print("M1_model_factorial: no results yet")
        return
    data["late"] = data[LATE] * 100
    numbers["factorial_runs"] = int(len(data))
    check = {}
    e2 = base.main_cells(base.runs("E2_main"))
    r1 = base.runs("R1_handoff")
    for policy in ("H", "ARAD", "PX", "RI"):
        for staffing in ("moderate", "lean"):
            ref = data[(data.label_staffing == staffing) & (data.label_pickup == "explicit") &
                       (data.label_elevator == "queue") & (data.label_handoff == "staffed") &
                       (data.policy_key == policy)].set_index("seed")[LATE]
            old = e2[(e2.label_staffing == staffing) & (e2.policy_key == policy)].set_index("seed")[LATE]
            check[f"E2_{staffing}_{policy}"] = bool((ref.sort_index() == old.loc[ref.index].sort_index()).all())
            if policy != "H":
                out = data[(data.label_staffing == staffing) & (data.label_pickup == "explicit") &
                           (data.label_elevator == "queue") & (data.label_handoff == "outside") &
                           (data.policy_key == policy)].set_index("seed")[LATE]
                prev = r1[(r1.label_staffing == staffing) & (r1.policy_key == policy)].set_index("seed")[LATE]
                check[f"R1_{staffing}_{policy}"] = bool((out.sort_index() == prev.loc[out.index].sort_index()).all())
    numbers["factorial_reproduces"] = check
    cells, effects = {}, {}
    lines = []
    variants = list(product(["explicit", "none"], ["queue", "delay"], ["staffed", "outside"]))
    labels = {"explicit": "yes", "none": "no", "queue": "queue", "delay": "delay",
              "staffed": "pool", "outside": "outside"}
    for pickup, elevator, handoff in variants:
        row = [labels[pickup], labels[elevator], labels[handoff]]
        for staffing in ("moderate", "lean"):
            sub = data[(data.label_staffing == staffing) & (data.label_pickup == pickup) &
                       (data.label_elevator == elevator)]
            human = sub[(sub.policy_key == "H")].set_index("seed")["late"]
            row.append(fmt(human.mean(), 2))
            key = f"{staffing}|{pickup}|{elevator}|{handoff}"
            cells[key] = {"H": float(human.mean())}
            for rule in ("RI", "PX", "ARAD"):
                robot = sub[(sub.policy_key == rule) & (sub.label_handoff == handoff)].set_index("seed")["late"]
                diff = (robot - human.loc[robot.index])
                mean, low, high = base.ci(diff)
                coverage = sub[(sub.policy_key == rule) & (sub.label_handoff == handoff)].robot_coverage
                cells[key][rule] = {"diff": mean, "low": low, "high": high,
                                    "coverage": float(coverage.mean() * 100)}
                mark = "" if low > 0 or high < 0 else r"$^\circ$"
                row.append(("0.00" if round(mean, 2) == 0 else signed(mean, 2)) + mark)
        lines.append(" & ".join(row) + r"\\")
    numbers["factorial"] = cells
    # Main effects and interactions of the three choices on the penalty (2^3 contrasts).
    code = {"explicit": 1, "none": -1, "queue": 1, "delay": -1, "staffed": 1, "outside": -1}
    for staffing, rule in product(("moderate", "lean"), ("RI", "PX", "ARAD")):
        values = {(p, e, s): cells[f"{staffing}|{p}|{e}|{s}"][rule]["diff"] for p, e, s in variants}
        est = {}
        for name, index in (("pickup", [0]), ("elevator", [1]), ("handoff", [2]),
                            ("pickup:elevator", [0, 1]), ("pickup:handoff", [0, 2]),
                            ("elevator:handoff", [1, 2]), ("all", [0, 1, 2])):
            total = 0.0
            for variant, value in values.items():
                sign = np.prod([code[variant[i]] for i in index])
                total += sign * value
            est[name] = float(total / 4)  # effect = mean at +1 minus mean at -1
        effects[f"{staffing}_{rule}"] = est
        signs = {variant: np.sign(value) for variant, value in values.items()}
        effects[f"{staffing}_{rule}"]["positive_cells"] = int(sum(v > 0 for v in values.values()))
    numbers["factorial_effects"] = effects
    write("factorial.tex", lines)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    numbers: dict = {}
    table_crn(numbers)
    table_queue(numbers)
    given = given_data_indices(numbers)
    sobol(numbers, given)
    factorial(numbers)
    (base.ASSETS / "numbers_simpat.json").write_text(json.dumps(numbers, indent=1, default=float), "utf-8")
    print(json.dumps({k: v for k, v in numbers.items() if k not in ("factorial", "sobol")},
                     indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()

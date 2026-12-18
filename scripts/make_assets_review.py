"""Numbers, tables and figure added in version 1.2.1 (load index, further outcomes, three cars).

Usage (from the repository root, with the Zenodo results unpacked into results/):
    python -I scripts/make_assets_review.py
Reads results/ (M1, M2, M3, E9 and numbers_simpat.json) and writes assets/numbers_review.json,
assets/tables/{sobol_direct,factorial_3cars}.tex and assets/figures/load_index.pdf.

1. Direct (class-mean) first-order and joint indices over all 5,632 points of the
   Sobol design, with a block jackknife over rows.
2. The load index (demand multiplier x elevator cycle / cars) as a single predictor.
3. The factorial experiment with mean completion time and urgent lateness as outcomes.
4. The factorial cells with a queue at three instead of four cars (block M3).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_assets import ASSETS, BLUE, FIG, INK, RED, RESULTS, TAB, plt  # noqa: E402

CODE = HERE.parent
LATE = "late_or_incomplete_fraction"
NAMES = ["demand_multiplier", "reliability", "coordination_minutes_mean", "congestion_sigma",
         "elevator_cycle_minutes", "elevator_bank_capacity", "human_speed_m_per_min",
         "robot_speed_m_per_min", "handling_multiplier"]
LABELS = {"elevator_bank_capacity": "Elevator cars", "elevator_cycle_minutes": "Elevator cycle",
          "demand_multiplier": "Demand", "human_speed_m_per_min": "Walking speed",
          "coordination_minutes_mean": "Coordination time", "handling_multiplier": "Handling time",
          "congestion_sigma": "Congestion spread", "robot_speed_m_per_min": "Robot speed",
          "reliability": "Robot reliability"}


def read(pattern: str, columns: list[str]) -> pd.DataFrame:
    rows = []
    for path in sorted(RESULTS.glob(f"{pattern}/runs.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                rows.append({c: row.get(c) for c in columns})
    return pd.DataFrame(rows).drop_duplicates(["cell_id", "policy_key", "seed"])


def explained(groups: np.ndarray, y: np.ndarray) -> float:
    """Share of Var(y) explained by group means, corrected for the bias of small groups."""
    _, g = np.unique(groups, return_inverse=True)
    n, count = len(y), np.bincount(g)
    k = len(count)
    mean = np.bincount(g, y) / count
    between = np.sum(count * (mean - y.mean()) ** 2) / n
    within = (np.sum(y ** 2) - np.sum(count * mean ** 2)) / n
    return float((between - (k - 1) / (n - k) * within) / y.var())


def classes(x: np.ndarray, k: int) -> np.ndarray:
    return np.asarray(pd.qcut(x, k, labels=False, duplicates="drop"))


def sobol(numbers: dict) -> dict:
    sample = json.loads((CODE / "configs" / "sobol_sample_N512.json").read_text())
    a, b = np.array(sample["A"]), np.array(sample["B"])
    runs = read("M2_sobol*", ["cell_id", "policy_key", "seed", "label_row", "label_matrix", LATE])
    wide = runs.pivot_table(index=["label_row", "label_matrix"], columns="policy_key", values=LATE) * 100
    tables = {"H": wide["H"].unstack(), "penalty": (wide["RI"] - wide["H"]).unstack()}
    unit, order = [a, b], ["A", "B"]
    for j, name in enumerate(NAMES):
        mixed = a.copy()
        mixed[:, j] = b[:, j]
        unit.append(mixed)
        order.append(f"AB_{name}")
    x = np.vstack(unit)
    row = np.tile(np.arange(len(a)), len(order))
    demand = 0.75 + 0.5 * x[:, 0]
    cycle = 1.2 + 2.8 * x[:, 4]
    cars = 2 + np.minimum(6, np.floor(x[:, 5] * 7)).astype(int)
    load = demand * cycle / cars
    groups = {n: (cars if n == "elevator_bank_capacity" else classes(x[:, j], 16))
              for j, n in enumerate(NAMES)}
    groups["joint3"] = cars * 100 + classes(x[:, 4], 5) * 10 + classes(x[:, 0], 4)
    groups["load"] = classes(load, 16)
    block = row % 64                                  # 64 jackknife blocks of 8 rows
    out: dict = {"points": int(len(row))}
    values = {}
    for outcome, table in tables.items():
        y = np.concatenate([table[m].to_numpy() for m in order])
        values[outcome] = y
        main3 = ("elevator_bank_capacity", "elevator_cycle_minutes", "demand_multiplier")

        def measure(mask: np.ndarray) -> dict[str, float]:
            est = {n: explained(g[mask], y[mask]) for n, g in groups.items()}
            est["sum_first_order_3"] = sum(est[n] for n in main3)
            est["interactions_3"] = est["joint3"] - est["sum_first_order_3"]
            return est

        full = measure(np.ones(len(y), bool))
        jack = pd.DataFrame([measure(block != k) for k in range(64)])
        se = np.sqrt(63 / 64 * ((jack - jack.mean()) ** 2).sum())
        fa, fb = table["A"].to_numpy(), table["B"].to_numpy()
        variance = np.var(np.r_[fa, fb], ddof=1)
        total = {n: float(0.5 * np.mean((fa - table[f"AB_{n}"]) ** 2) / variance) for n in NAMES}
        rng = np.random.default_rng(20261218)

        def saltelli(i: np.ndarray, centre: bool) -> float:
            p, q = fa[i], fb[i]
            v = np.var(np.r_[p, q], ddof=1)
            m = np.mean(np.r_[p, q]) if centre else 0.0
            return float(sum(np.mean((q - m) * (table[f"AB_{n}"].to_numpy()[i] - p)) / v for n in NAMES))

        boot = [rng.integers(0, len(fa), len(fa)) for _ in range(2000)]
        out[outcome] = {
            "direct": {n: {"value": full[n], "low": full[n] - 1.96 * se[n], "high": full[n] + 1.96 * se[n]}
                       for n in full},
            "total": total,
            "saltelli_sum": {("centred" if c else "uncentred"):
                             [saltelli(np.arange(len(fa)), c),
                              *np.percentile([saltelli(i, c) for i in boot], [2.5, 97.5]).tolist()]
                             for c in (False, True)}}
    edges = [0, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.2, 1.5, 3]
    bins = pd.DataFrame({"load": load, "row": row, **values}).assign(
        bin=lambda f: pd.cut(f.load, edges)).groupby("bin", observed=True)
    out["by_load"] = {str(k): {"n": int(len(g)), "H": float(g.H.mean()), "penalty": float(g.penalty.mean())}
                      for k, g in bins}
    numbers["sobol"] = out
    figure(load, values, row)
    table_sobol(out)
    return out


def replication_noise(numbers: dict) -> None:
    e9 = read("E9_lhs", ["cell_id", "policy_key", "seed", "label_point", "replication", LATE])
    wide = e9.pivot_table(index=["label_point", "replication"], columns="policy_key", values=LATE) * 100
    penalty = (wide["RI"] - wide["H"]).unstack()
    noise = float((penalty[0] - penalty[1]).var(ddof=1) / 2)
    numbers["noise_share_single_run"] = noise / float(np.var(penalty.to_numpy().ravel(), ddof=1))
    numbers["noise_share_mean_of_two"] = noise / 2 / float(penalty.mean(axis=1).var(ddof=1))


def figure(load: np.ndarray, values: dict, row: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7))
    keep = np.arange(len(load)) < 2 * 512              # independent rows A and B as points
    for axis, outcome, title, color in ((axes[0], "H", "Lateness of human transport", BLUE),
                                        (axes[1], "penalty", "Penalty of robot if idle", RED)):
        y = values[outcome]
        axis.scatter(load[keep], y[keep], s=4, color=color, alpha=0.25, lw=0, rasterized=False)
        g = classes(load, 16)
        mid = [load[g == k].mean() for k in range(16)]
        axis.plot(mid, [y[g == k].mean() for k in range(16)], color=INK, lw=1.2, marker="o", ms=2.5)
        axis.axvline(2.2 / 4, color=INK, lw=0.7, ls="--")
        axis.set_title(title, loc="left")
        axis.set_xlabel("Load index (demand x cycle / cars)")
        axis.grid(axis="y")
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Late or incomplete, %")
    axes[1].set_ylabel("Difference, pp")
    axes[1].axhline(0, color=INK, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "load_index.pdf")
    plt.close(fig)


def table_sobol(out: dict) -> None:
    old = json.loads((RESULTS / "numbers_simpat.json").read_text())["given_data_first_order"]

    def f(v: float) -> str:
        return f"{v:.2f}".replace("-0.00", "0.00").replace("-", "$-$")

    lines = []
    for n in sorted(NAMES, key=lambda k: -out["penalty"]["total"][k]):
        cells = []
        for o in ("H", "penalty"):
            cells += [f(out[o]["direct"][n]["value"]), f(out[o]["total"][n]), f(old[o][n])]
        lines.append(" & ".join([LABELS[n], *cells]) + r"\\")
    lines.append(r"\addlinespace")
    for key, label in (("joint3", "Cars, cycle and demand jointly"), ("load", "Load index $\\Lambda$")):
        lines.append(f"{label} & {f(out['H']['direct'][key]['value'])} & -- & -- & "
                     f"{f(out['penalty']['direct'][key]['value'])} & -- & --" + r"\\")
    (TAB / "sobol_direct.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def paired(d: pd.Series) -> list[float]:
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean()), float(d.mean() - half), float(d.mean() + half)]


def factorial(numbers: dict) -> None:
    cols = ["cell_id", "policy_key", "seed", "label_staffing", "label_pickup", "label_elevator",
            "label_handoff", LATE, "urgent_late_fraction", "mean_cycle_minutes", "robot_coverage",
            "elevator_utilization", "incomplete", "late", "urgent_late", "created", "urgent_created",
            "mean_wait_minutes", "mean_elevator_wait_minutes"]
    m1 = read("M1_model_factorial", cols).assign(cars=4)
    frames = [m1]
    stored = RESULTS / "M3_factorial_3cars" / "runs.jsonl"
    finished = sum(1 for _ in stored.open(encoding="utf-8")) if stored.exists() else 0
    if finished < 420:
        print(f"M3_factorial_3cars: {finished}/420 runs, block skipped")
    else:
        frames.append(read("M3_factorial_3cars", cols).assign(cars=3))
    data = pd.concat(frames, ignore_index=True)
    data["other_late"] = ((data.late + data.incomplete - data.urgent_late)
                          / (data.created - data.urgent_created))
    out = {}
    keys = ["cars", "label_staffing", "label_pickup", "label_elevator"]
    for key, cell in data.groupby(keys):
        human = cell[cell.policy_key == "H"].set_index("seed")
        base = "|".join(map(str, key))
        out[base] = {m: float(human[m].mean()) for m in (LATE, "urgent_late_fraction", "mean_cycle_minutes",
                                                         "elevator_utilization")} | {"seeds": len(human)}
        for (rule, handoff), robot in cell[cell.policy_key != "H"].groupby(["policy_key", "label_handoff"]):
            robot = robot.set_index("seed")
            assert set(robot.index) == set(human.index), (key, rule, handoff)
            out[base][f"{rule}|{handoff}"] = {
                LATE: paired((robot[LATE] - human[LATE]) * 100),
                "urgent_late_fraction": paired((robot.urgent_late_fraction - human.urgent_late_fraction) * 100),
                "mean_cycle_minutes": paired(robot.mean_cycle_minutes - human.mean_cycle_minutes),
                "other_late_fraction": paired((robot.other_late - human.other_late) * 100),
                "mean_wait_minutes": paired(robot.mean_wait_minutes - human.mean_wait_minutes),
                "mean_elevator_wait_minutes": paired(
                    robot.mean_elevator_wait_minutes - human.mean_elevator_wait_minutes),
                "coverage": float(robot.robot_coverage.mean() * 100)}
    numbers["factorial_outcomes"] = out
    if finished >= 420:
        table_cars3(out)
    numbers["runs_cars3"] = int((data.cars == 3).sum())


def table_cars3(out: dict) -> None:
    """Rows of the factorial table for a queue at three cars."""
    def cell(values: list[float]) -> str:
        mean, low, high = values
        text = f"{abs(mean):.2f}"
        sign = "" if text == "0.00" else "+" if mean > 0 else "$-$"
        return sign + text + (r"$^\circ$" if low <= 0 <= high else "")

    lines = []
    for handoff, label in (("staffed", "pool"), ("outside", "outside")):
        parts = ["yes", "queue", label]
        for roster in ("moderate", "lean"):
            block = out[f"3|{roster}|explicit|queue"]
            parts += [f"{block[LATE] * 100:.2f}"]
            parts += [cell(block[f"{rule}|{handoff}"][LATE]) for rule in ("RI", "PX", "ARAD")]
        lines.append(" & ".join(parts) + r"\\")
    (TAB / "factorial_3cars.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    numbers: dict = {}
    sobol(numbers)
    replication_noise(numbers)
    factorial(numbers)
    (ASSETS / "numbers_review.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

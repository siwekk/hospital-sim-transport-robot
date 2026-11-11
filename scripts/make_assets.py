"""Figures and tables of the article, generated from the result files.

Usage (from the repository root, with the Zenodo results unpacked into results/):
    python -I scripts/make_assets.py
Writes assets/figures/*.pdf, assets/tables/*.tex and assets/numbers.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
ASSETS = HERE / "assets"
FIG, TAB = ASSETS / "figures", ASSETS / "tables"
LATE = "late_or_incomplete_fraction"
BLUE, RED, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#7F7F7F"
INK = "#222222"
ROSTERS = [("moderate", "Reference roster"), ("lean", "Lean roster")]
RULES = [("ARAD", "ARAD"), ("DA", "Deadline admission"), ("PX", "Proximity"),
         ("CD", "Class dedicated"), ("RI", "Robot if idle")]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
    "xtick.color": "#555555", "ytick.color": "#555555", "text.color": INK,
    "axes.labelcolor": INK, "grid.color": "#DDDDDD", "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def runs(block: str) -> pd.DataFrame:
    path = RESULTS / block / "runs.jsonl"
    return pd.DataFrame(json.loads(line) for line in path.read_text().splitlines())


def ci(values) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "$-$")


def signed(value: float, digits: int = 2) -> str:
    return ("+" if value >= 0 else "$-$") + f"{abs(value):.{digits}f}"


def write(name: str, lines: list[str]) -> None:
    (TAB / name).write_text("\n".join(lines + [r"\bottomrule"]) + "\n", encoding="utf-8", newline="\n")


def main_cells(e2: pd.DataFrame) -> pd.DataFrame:
    return e2[(e2.task_mix == "balanced") & (e2.label_deadline == 25)]


# ----------------------------------------------------------------------------- tables


def table_main(e2, s1, numbers) -> dict:
    primary = pd.read_csv(RESULTS / "analysis_main" / "E2_primary.csv")
    holm = {(r.label_staffing, r.policy_key): r.p_holm for r in primary.itertuples()}
    cells = main_cells(e2)
    effects, lines = {}, []
    for roster, label in ROSTERS:
        base = cells[(cells.label_staffing == roster) & (cells.policy_key == "H")].set_index("seed")
        level = ci(base[LATE] * 100)
        util = float(base.human_utilization.mean() * 100)
        numbers[f"H_{roster}"] = {"late": level, "urgent": ci(base.urgent_late_fraction * 100),
                                  "utilization": util,
                                  "cycle": float(base.mean_cycle_minutes.mean()),
                                  "elevator_wait": float(base.mean_elevator_wait_minutes.mean()),
                                  "pickup": float((base.human_empty_travel_minutes
                                                   / base.human_completed).mean()),
                                  "queue_wait": float(base.mean_wait_minutes.mean()),
                                  "hours": float(base.staffed_hours_per_day.mean()),
                                  "tasks_per_day": float(base.created.mean() / 30)}
        lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{label}}} (utilization {util:.0f}\%)}}\\")
        lines.append(rf"Human transport only & -- & {fmt(level[0])} & -- & -- & --\\")
        rows = []
        for extra, group in s1[s1.label_staffing == roster].groupby("label_extra"):
            diff = ci((group.set_index("seed")[LATE] - base[LATE]) * 100)
            arm = cells[(cells.label_staffing == roster)]  # noqa: F841
            name = f"{extra} extra transporter" + ("s" if extra > 1 else "")
            rows.append((f"+{extra}", name, None, float(group[LATE].mean() * 100), diff, None))
        for key, name in RULES:
            group = cells[(cells.label_staffing == roster) & (cells.policy_key == key)]
            group = group.set_index("seed")
            diff = ci((group[LATE] - base[LATE]) * 100)
            rows.append((key, name, float(group.robot_coverage.mean() * 100),
                         float(group[LATE].mean() * 100), diff, holm.get((roster, key))))
        for key, name, coverage, lvl, diff, p in rows:
            cov = "--" if coverage is None else fmt(coverage, 1)
            ptxt = "--" if p is None else ("$<$0.001" if p < 0.001 else fmt(p, 3))
            lines.append(f"{name} & {cov} & {fmt(lvl)} & {signed(diff[0])} & "
                         f"{signed(diff[1])} to {signed(diff[2])} & {ptxt}\\\\")
            effects[(roster, key)] = diff
        if roster == "moderate":
            lines.append(r"\addlinespace")
    write("main.tex", lines)
    numbers["effects"] = {f"{r}|{k}": v for (r, k), v in effects.items()}
    return effects


def table_elevator(s3, queue, numbers) -> pd.DataFrame:
    human = s3[s3.policy_key == "H"]
    q = queue[queue.policy_key == "H"]
    share = q.groupby("cell_id").share_arrivals_in_overloaded_hours.mean() * 100
    rows, lines = [], []
    for roster, label in ROSTERS:
        cycles = [1.2, 2.2, 4.0] if roster == "moderate" else [2.2]
        for cycle in cycles:
            for servers in [2, 3, 4, 6, 8]:
                cell = human[(human.label_staffing == roster) & (human.label_cycle == cycle)
                             & (human.label_servers == servers)]
                rows.append({"roster": roster, "cycle": cycle, "servers": servers,
                             "late": cell[LATE].mean() * 100,
                             "daily": cell.elevator_utilization.mean() * 100,
                             "wait": cell.elevator_window_mean_wait_minutes.mean(),
                             "over": share[cell.cell_id.iloc[0]]})
    table = pd.DataFrame(rows)
    for roster, label in ROSTERS:
        part = table[table.roster == roster]
        for cycle, group in part.groupby("cycle"):
            lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{label}}}, cycle {cycle} min}}\\")
            for name, column, digits in [("Late or incomplete, \\%", "late", 1),
                                         ("Arrivals in overloaded hours, \\%", "over", 1),
                                         ("Daily utilization, \\%", "daily", 0),
                                         ("Mean wait, min", "wait", 2)]:
                values = " & ".join(fmt(v, digits) for v in group[column])
                lines.append(f"\\quad {name} & {values}\\\\")
    write("elevator.tex", lines)
    numbers["elevator"] = table.round(3).to_dict("records")
    return table


def table_positioning(s2, e5, numbers) -> None:
    lines, out = [], {}
    for roster, servers, label in [("moderate", 4, "Reference roster, 4 cars"),
                                   ("lean", 4, "Lean roster, 4 cars"),
                                   ("moderate", 2, "Reference roster, 2 cars")]:
        cell = s2[(s2.label_staffing == roster) & (s2.label_servers == servers)]
        table = cell.pivot_table(index="seed", columns=["label_positioning", "policy_key"],
                                 values=LATE) * 100
        entries = []
        for place in ("stay", "base"):
            diff = ci(table[(place, "RI")] - table[(place, "H")])
            entries.append((table[(place, "H")].mean(), diff))
            out[f"{roster}|{servers}|{place}"] = {"H": float(table[(place, "H")].mean()),
                                                  "RI_minus_H": diff}
        if roster == "moderate":
            cut = e5[(e5.label_servers == servers) & (~e5.label_pickup.astype(bool))]
            nop = cut.pivot_table(index="seed", columns="policy_key", values=LATE) * 100
            nodiff = ci(nop.RI - nop.H)
            none = f"{fmt(nop.H.mean())} & {signed(nodiff[0])}"
            out[f"{roster}|{servers}|none"] = {"H": float(nop.H.mean()), "RI_minus_H": nodiff}
        else:
            none = "-- & --"
        lines.append(f"{label} & {none} & {fmt(entries[0][0])} & {signed(entries[0][1][0])} & "
                     f"{fmt(entries[1][0])} & {signed(entries[1][1][0])}\\\\")
    write("positioning.tex", lines)
    numbers["positioning"] = out


def table_layout(e8, numbers) -> None:
    names = {"horizontal": "Horizontal (no elevators)", "compact": "Compact",
             "reference": "Reference", "sprawling": "Sprawling", "vertical": "Vertical"}
    lines, out = [], {}
    two = e8[e8.label_fleet == 2]
    for key, name in names.items():
        table = two[two.label_layout == key].pivot_table(index="seed", columns="policy_key",
                                                         values=LATE) * 100
        arad, ri = ci(table.ARAD - table.H), ci(table.RI - table.H)
        lines.append(f"{name} & {fmt(table.H.mean())} & {signed(arad[0])} & {signed(ri[0])}\\\\")
        out[key] = {"H": float(table.H.mean()), "ARAD": arad, "RI": ri}
    write("layout.tex", lines)
    numbers["layout"] = out


def table_decomposition(numbers) -> pd.DataFrame:
    data = pd.read_csv(RESULTS / "analysis_main" / "E10_decomposition.csv")
    data["elevator"] = data.pickup_elevator_wait + data.transport_elevator_wait
    data["other"] = (data.acquire_wait + data.forced_charge + data.pickup_travel_deviation
                     + data.transport_travel_deviation + data.recovery)
    lines = []
    for roster, label in ROSTERS:
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{label}}}}}\\")
        for key in ("RI", "PX", "ARAD"):
            row = data[(data.label_staffing == roster) & (data.policy_key == key)].iloc[0]
            lines.append(
                f"\\quad {dict(RULES)[key]} & {int(row.missions):,}".replace(",", "\\,")
                + f" & {fmt(row.late_share, 1)} & {fmt(row.mean_pred_total, 1)} & "
                f"{fmt(row.mean_realized, 1)} & {fmt(row.loading_wait, 1)} & "
                f"{fmt(row.receiving_wait, 1)} & {fmt(row.elevator, 1)} & "
                f"{fmt(row.coordination, 1)}\\\\")
    write("decomposition.tex", lines)
    numbers["decomposition"] = data.round(3).to_dict("records")
    return data


def table_passengers(e4, numbers) -> None:
    lines, out = [], {}
    for servers in (4, 2):
        cell = e4[e4.label_servers == servers]
        values, diffs = [], []
        for rate in (0, 6, 12, 24):
            table = cell[cell.label_passengers == rate].pivot_table(
                index="seed", columns="policy_key", values=LATE) * 100
            values.append(fmt(table.H.mean(), 1))
            diffs.append(signed(ci(table.RI - table.H)[0], 1))
            out[f"{servers}|{rate}"] = {"H": float(table.H.mean()),
                                        "RI_minus_H": float((table.RI - table.H).mean())}
        lines.append(f"{servers} cars, human transport, \\% & " + " & ".join(values) + "\\\\")
        lines.append(f"{servers} cars, robot if idle minus human, pp & " + " & ".join(diffs)
                     + "\\\\")
    write("passengers.tex", lines)
    numbers["passengers"] = out


def other_numbers(e6, e7, e9, e0, numbers) -> None:
    fleet = e6[e6.policy_key == "RI"].groupby("label_fleet")[LATE].agg(["min", "max"]) * 100
    numbers["fleet"] = {int(k): [float(v["min"]), float(v["max"])]
                        for k, v in e6[e6.policy_key == "RI"]
                        .groupby(["label_fleet", "cell_id"])[LATE].mean().mul(100)
                        .groupby("label_fleet").agg(["min", "max"]).iterrows()}
    del fleet
    cover = e6[e6.policy_key == "RI"].groupby("cell_id").agg(
        coverage=("robot_coverage", "mean"), late=(LATE, "mean")) * 100
    slope, intercept, r, *_ = stats.linregress(cover.coverage, cover.late)
    numbers["coverage_slope"] = {"slope": float(slope), "r": float(r),
                                 "intercept": float(intercept)}
    clean = e7.groupby("cell_id")[LATE].mean() * 100
    numbers["cleaning_range"] = {f: float(v) for f, v in
                                 e7.groupby(["label_fleet", "cell_id"])[LATE].mean().mul(100)
                                 .groupby("label_fleet").agg(lambda s: s.max() - s.min()).items()}
    del clean
    pair = e9.pivot_table(index=["label_point", "replication"], columns="policy_key",
                          values=LATE) * 100
    numbers["lhs"] = {"median_diff": float((pair.RI - pair.H).median()),
                      "p10": float((pair.RI - pair.H).quantile(0.1)),
                      "p90": float((pair.RI - pair.H).quantile(0.9)),
                      "share_positive": float(((pair.RI - pair.H) > 0).mean())}
    horizon = e0.groupby(["label_warmup", "label_measured", "policy_key"])[LATE].mean() * 100
    numbers["horizon"] = {f"{w}|{m}|{p}": float(v) for (w, m, p), v in horizon.items()}
    numbers["wall_seconds"] = float(e0[e0.label_measured == 30].wall_seconds.mean())


# ----------------------------------------------------------------------------- figures


def figure_effects(effects) -> None:
    arms = [("+1", "1 extra transporter"), ("+2", "2 extra transporters"),
            ("+4", "4 extra transporters")] + RULES
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for axis, (roster, label) in zip(axes, ROSTERS):
        for position, (key, _) in enumerate(arms):
            mean, low, high = effects[(roster, key)]
            substitute = key.startswith("+")
            color = BLUE if substitute else RED
            axis.plot([low, high], [position, position], color=color, lw=1.4)
            axis.plot(mean, position, "s" if substitute else "o", color=color, ms=5,
                      mec="white", mew=0.8)
            offset = 0.25 if mean >= 0 else -0.25
            axis.text(mean + offset, position, f"{mean:+.2f}".replace("-", "−"),
                      va="center", ha="left" if mean >= 0 else "right", fontsize=7, color=INK)
        axis.axvline(0, color="#555555", lw=0.7)
        axis.axhline(2.5, color="#BBBBBB", lw=0.6, ls=(0, (3, 3)))
        axis.set_title(label, loc="left")
        axis.set_xlim(-4.2, 6.9)
        axis.set_xlabel("Change in late or incomplete requests, pp")
        axis.grid(axis="x")
        axis.set_axisbelow(True)
    axes[0].set_yticks(range(len(arms)))
    axes[0].set_yticklabels([name for _, name in arms])
    axes[0].invert_yaxis()
    axes[0].text(6.8, 1.0, "extra staff,\nno robots", color=BLUE, fontsize=7, ha="right",
                 va="center")
    axes[0].text(6.8, 3.4, "two robots", color=RED, fontsize=7, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(FIG / "effects.pdf")
    plt.close(fig)


def figure_overload(table) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
    panels = [("daily", "Daily utilization of the elevator bank, %"),
              ("over", "Elevator arrivals in overloaded hours, %")]
    for axis, (column, label) in zip(axes, panels):
        for roster, marker, color, name in [("moderate", "o", BLUE, "Reference roster"),
                                            ("lean", "^", RED, "Lean roster")]:
            part = table[table.roster == roster]
            axis.plot(part[column], part.late, marker, color=color, ms=5.5, mec="white",
                      mew=0.8, ls="none", label=name)
        axis.set_xlabel(label)
        axis.grid(True)
        axis.set_axisbelow(True)
    base = table[(table.roster == "moderate") & (table.cycle == 2.2) & (table.servers == 4)]
    for axis, column in zip(axes, ("daily", "over")):
        axis.annotate("reference", (base[column].iloc[0], base.late.iloc[0]),
                      xytext=(8, 10), textcoords="offset points", fontsize=7, color=INK,
                      arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.6})
    axes[0].set_ylabel("Late or incomplete requests, %")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "overload.pdf")
    plt.close(fig)


def figure_decomposition(data) -> None:
    parts = [("loading_wait", "Wait for staff at loading", BLUE),
             ("receiving_wait", "Wait for staff at receiving", GREEN),
             ("elevator", "Elevator wait", RED),
             ("coordination", "Coordination", PURPLE),
             ("other", "Other", GREY)]
    fig, axis = plt.subplots(figsize=(6.3, 2.6))
    labels, position = [], 0
    for roster, label in ROSTERS:
        for key in ("RI", "PX", "ARAD"):
            row = data[(data.label_staffing == roster) & (data.policy_key == key)].iloc[0]
            left = 0.0
            for column, name, color in parts:
                value = max(0.0, float(row[column]))
                axis.barh(position, value, left=left, color=color, height=0.62,
                          edgecolor="white", linewidth=1.0,
                          label=name if position == 0 else None)
                left += value
            axis.text(left + 0.4, position, f"{left:.1f}", va="center", fontsize=7, color=INK)
            labels.append(f"{dict(RULES)[key]}, {label.split()[0].lower()}")
            position += 1
        position += 0.5
    axis.set_yticks([0, 1, 2, 3.5, 4.5, 5.5])
    axis.set_yticklabels(labels)
    axis.invert_yaxis()
    axis.set_xlabel("Unpredicted minutes per robot mission (inflation allowance not subtracted)")
    axis.grid(axis="x")
    axis.set_axisbelow(True)
    axis.set_xlim(0, 37)
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, 1.24))
    fig.tight_layout()
    fig.savefig(FIG / "decomposition.pdf")
    plt.close(fig)


def figure_sensitivity(numbers) -> None:
    data = pd.read_csv(RESULTS / "analysis_main" / "E9_srrc.csv")
    names = {"elevator_bank_capacity": "Elevator cars", "elevator_cycle_minutes": "Elevator cycle",
             "demand_multiplier": "Demand", "human_speed_m_per_min": "Walking speed",
             "coordination_minutes_mean": "Coordination time",
             "robot_speed_m_per_min": "Robot speed", "handling_multiplier": "Handling time",
             "congestion_sigma": "Congestion spread", "reliability": "Robot reliability"}
    outcomes = sorted(data.outcome.unique())
    numbers["srrc"] = {o: {r.factor: float(r.srrc) for r in data[data.outcome == o].itertuples()}
                       for o in outcomes}
    numbers["srrc_r2"] = {o: float(data[data.outcome == o].r2.iloc[0]) for o in outcomes}
    level = "H"
    diff = [o for o in outcomes if o not in ("H", "RI")][0]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for axis, outcome, title, color in [
            (axes[0], level, "Lateness of human transport", BLUE),
            (axes[1], diff, "Penalty of the robot rule", RED)]:
        part = data[data.outcome == outcome].set_index("factor")
        for position, key in enumerate(names):
            value = part.loc[key, "srrc"]
            axis.barh(position, value, color=color, height=0.6)
            axis.text(value + (0.03 if value >= 0 else -0.03), position,
                      f"{value:+.2f}".replace("-", "−"), va="center",
                      ha="left" if value >= 0 else "right", fontsize=7, color=INK)
        axis.axvline(0, color="#555555", lw=0.7)
        axis.set_xlim(-0.95, 0.85)
        axis.set_title(f"{title} ($R^2$ = {part.r2.iloc[0]:.2f})", loc="left")
        axis.set_xlabel("Standardized rank regression coefficient")
        axis.grid(axis="x")
        axis.set_axisbelow(True)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(list(names.values()))
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity.pdf")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    numbers: dict = {}
    e2, s1, s2, s3 = runs("E2_main"), runs("S1_substitute"), runs("S2_idle_positioning"), \
        runs("S3_elevator_scv")
    queue = pd.read_csv(RESULTS / "validation" / "elevator_queue_S3_elevator_scv.csv")
    effects = table_main(e2, s1, numbers)
    elevator = table_elevator(s3, queue, numbers)
    table_positioning(s2, runs("E5_pickup_ablation"), numbers)
    table_layout(runs("E8_layout"), numbers)
    decomposition = table_decomposition(numbers)
    table_passengers(runs("E4_passengers"), numbers)
    other_numbers(runs("E6_fleet_charging"), runs("E7_cleaning"), runs("E9_lhs"),
                  runs("E0_horizon"), numbers)
    figure_effects(effects)
    figure_overload(elevator)
    figure_decomposition(decomposition)
    figure_sensitivity(numbers)
    rho = {c: float(stats.spearmanr(elevator[c], elevator.late)[0]) for c in ("daily", "over")}
    numbers["overload_rank_correlation_cells"] = rho
    (ASSETS / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float), "utf-8")
    print(json.dumps({k: numbers[k] for k in (
        "H_moderate", "H_lean", "positioning", "layout", "passengers", "fleet",
        "coverage_slope", "cleaning_range", "lhs", "horizon", "wall_seconds", "srrc",
        "srrc_r2", "overload_rank_correlation_cells")}, indent=1, default=float))


if __name__ == "__main__":
    main()

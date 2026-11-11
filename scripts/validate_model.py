"""Verification and validation checks for article 1 (SIMPAT block EV).

    python scripts/validate_model.py routes   # graph router vs observed routes
    python scripts/validate_model.py demand   # observed daily and hourly demand
    python scripts/validate_model.py elevator --runs results/E3_elevator/runs.jsonl

Outputs CSV and JSON files in results/validation/.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from hospital_sim.queueing import allen_cunneen_wait, mmc_wait, moments_to_scv

from hospital_sim.config import load_config
from hospital_sim.routing import HospitalRouter

PARAMETERS = CODE / "data" / "processed" / "combined_parameters.json"
OUT = CODE / "results" / "validation"


def _parameters() -> dict:
    return json.loads(PARAMETERS.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_routes() -> dict:
    """Compare graph shortest paths (used for pickup travel) with observed routes."""
    parameters = _parameters()
    hospital = load_config(CODE / "configs" / "hospital_freiburg_calibrated.yaml")["hospital"]
    graph_only = HospitalRouter(hospital, None, parameters["pathway_network"])
    observed: dict[tuple[str, str], tuple[float, int, int]] = {}
    for hourly in parameters["empirical_routes_by_hour"].values():
        for origin, destination, distance, rides, floors in hourly["entries"]:
            observed[(str(origin), str(destination))] = (float(distance), int(rides), int(floors))
    rows = []
    for (origin, destination), (distance, rides, floors) in sorted(observed.items()):
        if origin not in graph_only.pathway_graph or destination not in graph_only.pathway_graph:
            continue
        estimate = graph_only.estimate(origin, destination)
        rows.append({
            "origin": origin, "destination": destination,
            "observed_m": distance, "graph_m": estimate.distance_m,
            "relative_error": (estimate.distance_m - distance) / distance if distance else 0.0,
            "observed_rides": rides, "graph_rides": estimate.elevator_rides,
            "observed_floors": floors, "graph_floors": estimate.elevator_floors,
        })
    errors = [abs(row["relative_error"]) for row in rows]
    summary = {
        "pairs_observed": len(observed), "pairs_compared": len(rows),
        "median_abs_relative_distance_error": statistics.median(errors),
        "p95_abs_relative_distance_error": sorted(errors)[int(0.95 * (len(errors) - 1))],
        "share_rides_equal": sum(r["observed_rides"] == r["graph_rides"] for r in rows) / len(rows),
        "share_floors_equal": sum(r["observed_floors"] == r["graph_floors"] for r in rows)
        / len(rows),
    }
    _write_csv(OUT / "routes_graph_vs_observed.csv", rows)
    return summary


def check_demand() -> dict:
    """Describe the observed daily totals and hourly profile that the model replays."""
    days = _parameters()["empirical_daily_requests"]
    totals = [len(day["requests"]) for day in days]
    hourly = Counter(int(float(minute) // 60) for day in days for minute, *_ in day["requests"])
    rows = [{"hour": hour, "mean_requests": hourly.get(hour, 0) / len(days)} for hour in range(24)]
    _write_csv(OUT / "demand_hourly_profile.csv", rows)
    return {
        "days": len(days), "requests": sum(totals),
        "daily_mean": statistics.mean(totals), "daily_sd": statistics.stdev(totals),
        "daily_min": min(totals), "daily_max": max(totals),
        "note": "Replay samples whole recorded days, so the profile is reproduced by "
                "construction; this documents the input, it does not validate outcomes.",
    }


def check_elevator(runs_path: Path) -> dict:
    """Compare simulated elevator waits with M/M/c and Allen-Cunneen per run."""
    rows = []
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        arrivals = run["elevator_window_arrivals"]
        if arrivals < 2:
            continue
        servers = int(run["elevator_bank_capacity"])
        rate = run["elevator_arrival_rate_per_min"]
        mean_service = run["elevator_mean_service_minutes"]
        service_scv = moments_to_scv(run["elevator_window_service_minutes"],
                                     run["elevator_window_service_sq"], arrivals)
        arrival_scv = moments_to_scv(run["elevator_window_interarrival_sum"],
                                     run["elevator_window_interarrival_sq"], arrivals - 1)
        days = arrivals / rate / 1440.0
        psa_wait, peak_rho = _hourly_psa(run, servers, days)
        psa_bursty, _ = _hourly_psa(run, servers, days, arrival_scv)
        day_hour = _day_hour_psa(run, servers) if "elevator_by_day_hour" in run else {}
        rows.append({
            **day_hour,
            "cell_id": run["cell_id"], "policy_key": run["policy_key"], "seed": run["seed"],
            "servers": servers, "rho": rate * mean_service / servers,
            "peak_hour_rho": peak_rho, "wait_hourly_psa": psa_wait,
            "wait_hourly_psa_bursty": psa_bursty,
            "utilization_simulated": run["elevator_utilization"],
            "arrival_scv": arrival_scv, "service_scv": service_scv,
            "wait_simulated": run["elevator_window_mean_wait_minutes"],
            "wait_mmc": mmc_wait(rate, mean_service, servers),
            "wait_allen_cunneen": allen_cunneen_wait(rate, mean_service, servers,
                                                      arrival_scv, service_scv),
            "late_or_incomplete_fraction": run["late_or_incomplete_fraction"],
        })
    if not rows:
        raise SystemExit("no runs with elevator traffic")
    _write_csv(OUT / f"elevator_queue_{runs_path.parent.name}.csv", rows)
    stable = [row for row in rows if row["peak_hour_rho"] < 0.95 and row["wait_simulated"] > 0.01]

    def median_ratio(column: str) -> float | None:
        ratios = [row[column] / row["wait_simulated"] for row in stable]
        return statistics.median(ratios) if ratios else None

    extra = {}
    if "wait_day_hour_psa" in rows[0]:
        calm = [row for row in rows
                if row["max_day_hour_rho"] < 0.95 and row["wait_simulated"] > 0.01]
        ratios = [row["wait_day_hour_psa"] / row["wait_simulated"] for row in calm]
        capped = [row["wait_day_hour_psa_stable_hours"] / row["wait_simulated_stable_hours"]
                  for row in rows if row["wait_simulated_stable_hours"] > 0.01]
        extra = {
            "runs_max_day_hour_rho_below_0_95": len(calm),
            "median_ratio_day_hour_psa_to_simulated": (
                statistics.median(ratios) if ratios else None),
            "median_ratio_day_hour_psa_stable_hours_only": (
                statistics.median(capped) if capped else None),
            "spearman_day_hour_psa_vs_simulated": _spearman(
                [row["wait_day_hour_psa"] for row in rows],
                [row["wait_simulated"] for row in rows]),
            "median_within_hour_arrival_scv": statistics.median(
                row["within_hour_arrival_scv"] for row in rows
                if row["within_hour_arrival_scv"] == row["within_hour_arrival_scv"]),
            "spearman_overloaded_hour_share_vs_late": _spearman(
                [row["share_arrivals_in_overloaded_hours"] for row in rows],
                [row["late_or_incomplete_fraction"] for row in rows]),
        }
    return {
        **extra,
        "runs": len(rows), "runs_peak_rho_below_0_95": len(stable),
        "median_ratio_daily_allen_cunneen_to_simulated": median_ratio("wait_allen_cunneen"),
        "median_ratio_hourly_psa_to_simulated": median_ratio("wait_hourly_psa"),
        "median_ratio_hourly_psa_bursty_to_simulated": median_ratio("wait_hourly_psa_bursty"),
        "spearman_hourly_psa_bursty_vs_simulated": _spearman(
            [row["wait_hourly_psa_bursty"] for row in rows], [row["wait_simulated"] for row in rows]),
        "note": "Arrivals are not Poisson (shifts, priorities, dispatch) and vary by hour; "
                "the daily stationary formula ignores peaks, the hourly pointwise "
                "stationary approximation (PSA) does not. The bursty PSA uses the measured "
                "arrival SCV instead of Poisson arrivals. All check order of magnitude "
                "and the location of the bottleneck regime, not exact waits.",
    }


def _spearman(x: list[float], y: list[float]) -> float:
    """Rank correlation; infinite approximations (peak rho >= 1) rank highest."""
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        for rank, index in enumerate(order):
            out[index] = float(rank)
        return out
    return statistics.correlation(ranks(x), ranks(y))


def _day_hour_psa(run: dict, servers: int) -> dict:
    """Pointwise stationary wait from the load of every hour of every day.

    Uses the arrival SCV measured inside the hour. Hours with load >= 0.95 have
    no stationary wait; they are reported as a share and left out of the
    'stable hours' comparison.
    """
    scv_by_hour = run["elevator_hourly_arrival_scv"]
    known = [value for value in scv_by_hour if value is not None]
    default_scv = statistics.fmean(known) if known else 1.0
    arrivals_all = wait_all = overloaded = 0.0
    arrivals_ok = predicted_ok = simulated_ok = 0.0
    predicted_all = 0.0
    peak = 0.0
    weighted_scv = 0.0
    for hour, count, service, service_sq, wait in run["elevator_by_day_hour"]:
        if count < 1:
            continue
        mean_service = service / count
        rho = count / 60.0 * mean_service / servers
        peak = max(peak, rho)
        arrival_scv = scv_by_hour[hour % 24]
        if arrival_scv is None:
            arrival_scv = default_scv
        service_scv = moments_to_scv(service, service_sq, int(count))
        if service_scv != service_scv:
            service_scv = 0.0
        predicted = allen_cunneen_wait(count / 60.0, mean_service, servers,
                                       arrival_scv, service_scv)
        arrivals_all += count
        wait_all += wait
        weighted_scv += count * arrival_scv
        predicted_all += count * predicted
        if rho >= 0.95:
            overloaded += count
        else:
            arrivals_ok += count
            predicted_ok += count * predicted
            simulated_ok += wait
    return {
        "max_day_hour_rho": peak,
        "share_arrivals_in_overloaded_hours": overloaded / arrivals_all,
        "within_hour_arrival_scv": weighted_scv / arrivals_all,
        "wait_day_hour_psa": predicted_all / arrivals_all,
        "wait_day_hour_psa_stable_hours": predicted_ok / arrivals_ok if arrivals_ok else 0.0,
        "wait_simulated_stable_hours": simulated_ok / arrivals_ok if arrivals_ok else 0.0,
    }


def _hourly_psa(run: dict, servers: int, days: float,
                arrival_scv: float = 1.0) -> tuple[float, float]:
    """Pointwise stationary Allen-Cunneen wait, weighted by hourly arrivals."""
    total_wait = total_arrivals = 0.0
    peak = 0.0
    for hour in range(24):
        arrivals = run["elevator_hourly_arrivals"][hour]
        if arrivals < 2:
            continue
        rate = arrivals / (days * 60.0)
        mean_service = run["elevator_hourly_service"][hour] / arrivals
        scv = moments_to_scv(run["elevator_hourly_service"][hour],
                             run["elevator_hourly_service_sq"][hour], int(arrivals))
        peak = max(peak, rate * mean_service / servers)
        total_wait += arrivals * allen_cunneen_wait(rate, mean_service, servers,
                                                    arrival_scv, scv)
        total_arrivals += arrivals
    return (total_wait / total_arrivals if total_arrivals else float("nan")), peak


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("check", choices=["routes", "demand", "elevator"])
    parser.add_argument("--runs", type=Path, help="runs.jsonl for the elevator check")
    args = parser.parse_args()
    if args.check == "routes":
        summary = check_routes()
    elif args.check == "demand":
        summary = check_demand()
    else:
        if not args.runs:
            parser.error("--runs is required for the elevator check")
        summary = check_elevator(args.runs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.check}_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

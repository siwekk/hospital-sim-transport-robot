"""Analytic multi-server queue approximations for checking the elevator bank."""

from __future__ import annotations

from math import factorial


def erlang_c(servers: int, offered_load: float) -> float:
    """Probability of waiting in M/M/c with offered load a = lambda * E[S]."""
    if servers < 1:
        raise ValueError("servers must be positive")
    if offered_load <= 0:
        return 0.0
    if offered_load >= servers:
        return 1.0
    top = offered_load**servers / factorial(servers) * servers / (servers - offered_load)
    bottom = sum(offered_load**k / factorial(k) for k in range(servers)) + top
    return top / bottom


def mmc_wait(arrival_rate: float, mean_service: float, servers: int) -> float:
    """Mean waiting time in queue for M/M/c; infinite when unstable."""
    load = arrival_rate * mean_service
    if load >= servers:
        return float("inf")
    if load <= 0:
        return 0.0
    return erlang_c(servers, load) * mean_service / (servers - load)


def allen_cunneen_wait(
    arrival_rate: float, mean_service: float, servers: int,
    arrival_scv: float = 1.0, service_scv: float = 1.0,
) -> float:
    """Allen-Cunneen approximation of the G/G/c mean queueing time."""
    return mmc_wait(arrival_rate, mean_service, servers) * (arrival_scv + service_scv) / 2.0


def moments_to_scv(total: float, total_sq: float, count: int) -> float:
    """Squared coefficient of variation from a sum and a sum of squares."""
    if count < 2 or total <= 0:
        return float("nan")
    mean = total / count
    variance = max(0.0, total_sq / count - mean * mean)
    return variance / (mean * mean)

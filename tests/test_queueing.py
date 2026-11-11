import math

import pytest
from hospital_sim.queueing import (
    allen_cunneen_wait,
    erlang_c,
    mmc_wait,
    moments_to_scv,
)


def test_mm1_wait_matches_closed_form():
    # rho / (mu - lambda) with lambda = 0.5, mu = 1
    assert mmc_wait(0.5, 1.0, 1) == pytest.approx(1.0)


def test_mm2_wait_matches_hand_calculation():
    # a = 1, c = 2: Erlang C = 1/3, Wq = (1/3) / (2 - 1)
    assert erlang_c(2, 1.0) == pytest.approx(1 / 3)
    assert mmc_wait(1.0, 1.0, 2) == pytest.approx(1 / 3)


def test_allen_cunneen_reduces_to_mmc_and_scales_with_variability():
    assert allen_cunneen_wait(1.0, 1.0, 2) == pytest.approx(mmc_wait(1.0, 1.0, 2))
    assert allen_cunneen_wait(1.0, 1.0, 2, 1.0, 0.0) == pytest.approx(0.5 / 3)


def test_unstable_queue_and_moments():
    assert math.isinf(mmc_wait(2.0, 1.0, 2))
    assert moments_to_scv(10.0, 20.0, 5) == pytest.approx(0.0)  # constant service 2
    assert math.isnan(moments_to_scv(1.0, 1.0, 1))

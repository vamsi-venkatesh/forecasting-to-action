"""Hand-computed checks for the thesis metrics (forecast_worker/experiments/metrics.py)."""
from __future__ import annotations

import math

import pytest

from forecast_worker.experiments import metrics as M

# training window, season m = 4
TRAIN = [10, 12, 14, 16, 11, 13, 15, 17]
# lag-4 differences: 1,1,1,1  -> s_4 = 1
# lag-1 differences: 2,2,2,-5,2,2,2 -> |.| mean = 17/7 ; squared mean = (6*4 + 25)/7 = 49/7 = 7
Y = [12, 14]
YHAT = [13, 11]          # errors (yhat - y): +1, -3


def test_scales_by_hand():
    assert M.seasonal_scale(TRAIN, 4) == 1.0
    assert M.seasonal_scale(TRAIN, 1) == pytest.approx(17 / 7)
    assert M.squared_scale(TRAIN, 1) == pytest.approx(7.0)


def test_seasonal_mase_by_hand():
    # mean |e| = (1 + 3)/2 = 2 ; / s_4 = 1  -> 2
    assert M.mase(Y, YHAT, TRAIN, 4) == pytest.approx(2.0)
    # the non-seasonal scale gives a different number: 2 / (17/7) = 14/17
    assert M.mase(Y, YHAT, TRAIN, 1) == pytest.approx(14 / 17)


def test_rmsse_by_hand():
    # mean e^2 = (1 + 9)/2 = 5 ; / 7 ; sqrt
    assert M.rmsse(Y, YHAT, TRAIN, 1) == pytest.approx(math.sqrt(5 / 7))


def test_scaled_bias_sign_and_value():
    # mean (yhat - y) = (1 - 3)/2 = -1 (under-forecast) ; / s_4 = 1
    assert M.scaled_bias(Y, YHAT, TRAIN, 4) == pytest.approx(-1.0)


def test_skill_score():
    assert M.skill_score(0.8, 1.0) == pytest.approx(0.2)
    assert M.skill_score(1.2, 1.0) == pytest.approx(-0.2)
    assert math.isnan(M.skill_score(1.0, 0.0))


def test_undefined_scales_are_nan_not_zero():
    assert math.isnan(M.seasonal_scale([5, 5, 5, 5, 5], 1))        # zero scale
    assert math.isnan(M.seasonal_scale([1, 2, 3], 12))              # shorter than one season
    assert math.isnan(M.mase([1], [2], [3, 3, 3], 1))
    assert math.isnan(M.squared_scale([4], 1))


def test_scale_uses_only_the_window_given():
    # a later observation outside the window cannot change the scale for this origin
    assert M.seasonal_scale(TRAIN, 4) == M.seasonal_scale(TRAIN[:8], 4)
    assert M.seasonal_scale(TRAIN + [100], 4) != M.seasonal_scale(TRAIN, 4)

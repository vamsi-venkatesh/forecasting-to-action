"""D5.2 (PROTOCOL_IOWA_OPS.md): the calibrated level-shift alert, a product function for any weekly item file."""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecast_worker import level_shift as L
from forecast_worker import value as V


def demand(n_items=30, T=260, groups=5, seed=1):
    rng = np.random.default_rng(seed)
    season = 1 + 0.2 * np.sin(2 * np.pi * np.arange(T) / 52)
    Y = rng.poisson(50 * season[None, :] * rng.uniform(0.5, 1.5, (n_items, 1))).astype(float)
    g = np.array([f"G{i % groups}" for i in range(n_items)])
    return Y, g


def test_threshold_uses_only_weeks_before_the_window_and_fires_at_most_1_in_26():
    Y, g = demand()
    start, end = 200, 251
    chk = L.check(Y, g, start, end)
    c = chk["calibration"]
    assert c["to_index"] == start - 1 and c["from_index"] == start - L.CAL_WEEKS
    for used, above in zip(c["weeks_used"], c["fired_weeks"]):
        assert used == L.CAL_WEEKS and above <= used // 26
    # changing anything inside the evaluation window leaves every threshold unchanged
    Y2 = Y.copy()
    Y2[:, start:] *= 3.0
    assert np.array_equal(L.check(Y2, g, start, end)["threshold"], chk["threshold"])


def test_alert_needs_two_consecutive_weeks():
    s = np.array([[0.0, 0.5, 0.0, 0.5, 0.5, 0.0]])
    A = L.alerts(s, np.array([0.1]))
    assert A.tolist() == [[False, False, False, False, True, False]]


def test_no_group_column_checks_the_total():
    Y, _ = demand()
    chk = L.check(Y, None, 200, 251)
    assert chk["names"] == ["all"] and len(chk["flagged_per_week"]) == 52


def test_too_little_history_is_not_checked():
    Y, g = demand(T=100)
    chk = L.check(Y, g, 80, 99)            # calibration weeks 63..79: 17 < 26
    assert np.isnan(chk["threshold"]).all() and sum(chk["flagged_per_week"]) == 0


def test_a_known_shift_is_detected_synthetic():
    Y, g = demand(seed=4)
    res = L.detection_test(Y, g, 200, 251, shift_at=210, n_groups=5, sizes=(0.30, -0.30), seed=7)
    assert res["synthetic"] is True and "SYNTHETIC" in res["label"]
    assert len(res["trials"]) == 10 and len(set(res["groups"])) == 5
    assert res["detected_share"] >= 0.8                    # 30 % on smooth Poisson totals is far above the noise
    assert res["median_delay_weeks"] >= 1                  # two consecutive weeks: never in the shift week itself
    again = L.detection_test(Y, g, 200, 251, shift_at=210, n_groups=5, sizes=(0.30, -0.30), seed=7)
    assert again == res                                    # fixed seed, deterministic


def test_value_report_shows_old_and_new_side_by_side():
    weeks = pd.date_range("2020-01-06", periods=260, freq="7D")
    Y, g = demand(n_items=12, T=260, groups=3, seed=2)
    rows = [{"item": f"I{i}", "week": w, "quantity": Y[i, t], "revenue": Y[i, t] * 10.0, "category": g[i], "case_size": 6}
            for i in range(Y.shape[0]) for t, w in enumerate(weeks)]
    h = V.History(pd.DataFrame(rows))
    fc = []
    for it in h.items:
        i = int(it[1:])
        for o in range(150, 259):
            for hz in (1, 2):
                if o + hz < 260:
                    m = Y[i, max(o - 7, 0): o + 1].mean()
                    fc.append({"item": it, "origin": weeks[o], "horizon": hz, "yhat": m, "lo_80": m * 0.7, "hi_80": m * 1.3})
    doc = V.report(h, pd.DataFrame(fc), None, {"cost_markup": 1.5, "window_weeks": 52})
    row = doc["cycle_log"][0]
    assert "level_shift_groups_flagged" in row and "level_shift_calibrated_groups_flagged" in row
    cs = doc["cycle_summary"]
    assert {"cycles_with_level_shift", "cycles_with_level_shift_calibrated", "alerts", "alerts_calibrated"} <= set(cs)
    ls = doc["level_shift_calibrated"]
    assert ls["calibration_to"] < doc["windows"]["evaluation"]["from"]
    assert len(ls["groups"]) == 3

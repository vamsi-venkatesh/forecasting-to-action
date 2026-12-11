"""Item 12: the prequential v9 candidates never use an error whose target is not yet published, keep nested levels,
and the v8_issued baseline really calibrates on the pool of `lag` periods earlier."""
from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")


def _frame(n=70, seed=4, jump_at=None):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        o = pd.Timestamp("2015-01-01") + pd.DateOffset(months=k)
        for s in ("a", "b", "c"):
            ds = o + pd.DateOffset(months=1)
            sd = 10.0 if jump_at is not None and k >= jump_at else 2.0
            rows.append({"model": "ets", "series": s, "origin": o, "horizon": 1, "ds": ds, "y": 100 + rng.normal(0, sd),
                         "yhat": 100.0, "s_m": 2.0, "target_available_at": pd.Timestamp(ds + pd.DateOffset(months=1), tz="UTC"),
                         "sigma": sd})
    return pd.DataFrame(rows)


def _run(f, lag=24):
    from forecast_worker.experiments.conformal_v9 import calibrate_v9
    cut = lambda o: pd.Timestamp(pd.Timestamp(o) + pd.DateOffset(months=2), tz="UTC")
    return calibrate_v9(f, cut, lambda o: pd.Timestamp(o) - pd.DateOffset(months=lag))


def test_v9_candidates_are_nested_and_never_use_a_future_residual():
    from forecast_worker.experiments.conformal_v9 import METHODS
    f = _frame()
    res, info = _run(f)
    assert set(res.method) == set(METHODS) and info["points"] > 0
    ok = res.dropna()
    assert len(ok) and ((ok.lo_90 <= ok.lo_80) & (ok.lo_80 <= ok.lo_50) & (ok.hi_50 <= ok.hi_80) & (ok.hi_80 <= ok.hi_90)).all()
    g = f.copy(); g.loc[g.origin == g.origin.max(), "y"] = 1e6        # poison the last origin's actuals
    res2, _ = _run(g)
    key = list(res.columns[:5])
    pd.testing.assert_frame_equal(res.sort_values(key).reset_index(drop=True), res2.sort_values(key).reset_index(drop=True))


def test_v8_issued_is_stale_and_latest_follows_a_volatility_jump():
    f = _frame(jump_at=45)
    res, _ = _run(f)
    last = res[res.origin == res.origin.max()].set_index("method")
    w = lambda m: float((last.loc[m, "hi_80"] - last.loc[m, "lo_80"]).mean())
    # 24 origins after the jump the latest pools see the wide errors; the 24-period-stale pool has barely any
    assert w("latest_split") > 2 * w("v8_issued")
    assert w("rolling_w12") > 2 * w("v8_issued")
    # the stale pool equals the latest pool computed 24 periods earlier
    early = res[(res.origin == res.origin.max() - pd.DateOffset(months=24)) & (res.method == "latest_recency")].reset_index(drop=True)
    stale = res[(res.origin == res.origin.max()) & (res.method == "v8_issued")].reset_index(drop=True)
    np.testing.assert_allclose((stale.hi_80 - stale.lo_80).to_numpy(), (early.hi_80 - early.lo_80).to_numpy())

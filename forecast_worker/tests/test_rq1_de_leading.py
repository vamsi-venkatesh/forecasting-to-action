"""PROTOCOL.md section 17: timing, lead structure, controls and determinism of rq1_de_leading (synthetic data only)."""
import numpy as np
import pandas as pd

from forecast_worker.experiments import de_leading_data as DL
from forecast_worker.experiments import rq1
from forecast_worker.experiments import rq1_de_leading as X


def _vint(ids=("a", "b"), start="1998-01-01", end="2012-12-01", delay_days=10, seed=0, revise=False):
    rng = np.random.default_rng(seed)
    rows = []
    for i in ids:
        x = 100.0
        for p in pd.date_range(start, end, freq="MS"):
            x *= float(np.exp(rng.normal(0, 0.02)))
            first = (p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=delay_days)).tz_localize("UTC")
            rows.append({"indicator_id": i, "period": p, "value": x, "available_at": first})
            if revise:
                rows.append({"indicator_id": i, "period": p, "value": x * 1.01, "available_at": first + pd.Timedelta(days=45)})
    return pd.DataFrame(rows)


def _cat(ids=("a", "b"), form="logchange"):
    return pd.DataFrame([{"indicator_id": i, "set": 3, "geo": "", "group": "g", "question": "", "form": form, "sa": None} for i in ids])


def test_no_late_value_enters_and_forecast_unchanged():
    v, cat = _vint(revise=True), _cat()
    O = pd.Timestamp("2010-06-01")
    probe = X.timing_probe(v, cat, O, gap=1)
    assert probe["late_rows_moved"] > 0 and probe["identical"]
    # the forecast itself: same features -> same LASSO prediction
    ts = list(pd.date_range("2002-01-01", O, freq="MS"))
    late = v.available_at > rq1.cutoff(O, 1)
    moved = v.copy()
    moved.loc[late, "value"] = moved.loc[late, "value"] * 50
    fa, _ = X.ind_table(v, cat, ts, 1)
    fb, _ = X.ind_table(moved, cat, ts, 1)
    rng = np.random.default_rng(3)
    z = rng.normal(size=len(ts) - 1)
    pa = X.lasso_predict(X.lasso_1se(fa.to_numpy()[:-1], z), fa.to_numpy()[-1:])
    pb = X.lasso_predict(X.lasso_1se(fb.to_numpy()[:-1], z), fb.to_numpy()[-1:])
    assert np.array_equal(pa, pb)


def test_moving_a_value_published_before_the_cutoff_does_change_the_columns():
    v, cat = _vint(), _cat()
    O = pd.Timestamp("2010-06-01")
    early = v.available_at <= rq1.cutoff(O, 1)
    moved = v.copy()
    moved.loc[early & (moved.period == pd.Timestamp("2010-05-01")), "value"] *= 2
    a, _ = X.ind_table(v, cat, [O], 1)
    b, _ = X.ind_table(moved, cat, [O], 1)
    assert not np.array_equal(a.to_numpy(), b.to_numpy())


def test_lead_structure_12_most_recent_published_months():
    # value = month index; level form; published 10 days after month end
    rows = [{"indicator_id": "a", "period": p, "value": float(p.year * 12 + p.month - 1),
             "available_at": (p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=10)).tz_localize("UTC")}
            for p in pd.date_range("2000-01-01", "2012-12-01", freq="MS")]
    v = pd.DataFrame(rows)
    t = pd.Timestamp("2010-06-01")                       # cutoff 2010-08-01: months <= 2010-06 published (07 at 08-10)
    f, ps = X.ind_table(v, _cat(("a",), "level"), [t], 1)
    p = 2010 * 12 + 5
    assert int(ps.iloc[0, 0]) == p
    assert [f.iloc[0][f"a|j{j}"] for j in range(12)] == [float(p - j) for j in range(12)]
    assert f.shape[1] == 12
    # log-change form: log x(p-j) - log x(p-j-12)
    g, _ = X.ind_table(v, _cat(("a",), "logchange"), [t], 1)
    assert np.isclose(g.iloc[0]["a|j0"], np.log(p / (p - 12)))


def test_revised_value_used_as_known_at_cutoff():
    v = _vint(("a",), revise=True)
    t = pd.Timestamp("2010-06-01")
    f, ps = X.ind_table(v, _cat(("a",), "level"), [t], 1)
    p = pd.Timestamp("2010-06-01")
    at_c = v[(v.period == p) & (v.available_at <= rq1.cutoff(t, 1))].sort_values("available_at").value.iloc[-1]
    assert f.iloc[0]["a|j0"] == at_c


def test_survey_availability_and_december():
    assert DL.survey_available_at(pd.Timestamp("2010-05-01")) == pd.Timestamp("2010-06-01", tz="UTC")
    assert DL.survey_available_at(pd.Timestamp("2010-12-01")) == pd.Timestamp("2011-01-15", tz="UTC")


def test_placebo_construction():
    v, cat = _vint(), _cat()
    cat = pd.concat([cat, pd.DataFrame([{"indicator_id": "s", "set": 1, "geo": "DE", "group": "20", "question": "2", "form": "level", "sa": False}])])
    s = v[v.indicator_id == "a"].assign(indicator_id="s", value=lambda x: np.linspace(-30, 10, len(x)) + np.random.default_rng(1).normal(0, 3, len(x)))
    v = pd.concat([v, s], ignore_index=True)
    p1 = X.control_vintages(v, cat, "placebo", 1)
    p1b = X.control_vintages(v, cat, "placebo", 1)
    p2 = X.control_vintages(v, cat, "placebo", 2)
    pd.testing.assert_frame_equal(p1, p1b)
    assert not np.allclose(p1.value, p2.value)
    for i in ("a", "b", "s"):
        real = v[v.indicator_id == i].sort_values("period")
        pl = p1[p1.indicator_id == i].sort_values("period")
        assert list(pl.period) == list(real.period) and list(pl.available_at) == list(real.available_at)
        assert not np.allclose(pl.value.to_numpy(), real.value.to_numpy())
    # balance placebo is additive (can go negative); log placebo stays positive
    assert (p1[p1.indicator_id == "a"].value > 0).all()


def test_shifted_copy():
    v, cat = _vint(), _cat()
    sh = X.control_vintages(v, cat, "shift", shift=24)
    a = v[v.indicator_id == "a"].set_index("period")
    sa = sh[sh.indicator_id == "a"].set_index("period")
    p = pd.Timestamp("2005-03-01")
    assert sa.loc[p, "value"] == a.loc[p - pd.DateOffset(months=24), "value"]
    assert sa.loc[p, "available_at"] == a.loc[p, "available_at"]
    assert sa.index.min() == a.index.min() + pd.DateOffset(months=24)


def test_tied_ids():
    cat = pd.DataFrame([
        {"indicator_id": "ecfin:INDU.DE.20.2.B.M", "set": 1, "group": "20", "form": "level"},
        {"indicator_id": "ecfin:INDU.EA.20.2.B.M", "set": 1, "group": "20", "form": "level"},
        {"indicator_id": "ecfin:INDU.DE.28.2.B.M", "set": 1, "group": "28", "form": "level"},
        {"indicator_id": "ecfin:INDU.DE.TOT.2.B.M", "set": 2, "group": "TOT", "form": "level"},
        {"indicator_id": "ecfin:INDU.DE.INTM.2.BS.M", "set": 2, "group": "INTM", "form": "level"},
        {"indicator_id": "ecfin:INDU.DE.INVE.2.BS.M", "set": 2, "group": "INVE", "form": "level"},
        {"indicator_id": "ecfin:CONS.DE.TOT.COF.B.M", "set": 2, "group": "CONS", "form": "level"},
        {"indicator_id": "PCOPPUSDM", "set": 3, "group": "x", "form": "logchange"},
        {"indicator_id": "bbk-production", "set": 4, "group": "bundesbank", "form": "logchange"}])
    t = X.tied_ids(cat, "20")
    assert t == ["ecfin:INDU.DE.20.2.B.M", "ecfin:INDU.EA.20.2.B.M", "ecfin:INDU.DE.TOT.2.B.M", "ecfin:INDU.DE.INTM.2.BS.M",
                 "PCOPPUSDM", "bbk-production"]


def test_lasso_same_input_same_output_and_one_se():
    rng = np.random.default_rng(0)
    Xm = rng.normal(size=(200, 40))
    y = 2 * Xm[:, 0] - Xm[:, 3] + rng.normal(0, 0.5, 200)
    a, b = X.lasso_1se(Xm, y), X.lasso_1se(Xm, y)
    assert np.array_equal(a["beta"], b["beta"]) and a["alpha"] == b["alpha"]
    nz = set(np.nonzero(a["beta"])[0])
    assert {0, 3} <= nz and len(nz) < 15
    # constant column is ignored, not an error
    Xc = np.hstack([Xm, np.ones((200, 1))])
    assert X.lasso_1se(Xc, y)["beta"][-1] == 0


def test_backfill_first_vintage():
    rows = []
    for p in pd.date_range("2000-01-01", "2010-12-01", freq="MS"):     # history loaded at once on 2008-01-03
        rows.append({"indicator_id": "a", "period": p, "value": 1.0,
                     "available_at": max(pd.Timestamp("2008-01-03"), p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=20)).tz_localize("UTC")})
    v = pd.DataFrame(rows)
    out, info = DL.backfill_first_vintage(v)
    assert info["a"]["max_lag_days"] == 20
    early = out[(out.period == pd.Timestamp("2003-05-01"))].sort_values("available_at")
    assert len(early) == 2 and early.available_at.iloc[0] == pd.Timestamp("2003-06-20", tz="UTC")

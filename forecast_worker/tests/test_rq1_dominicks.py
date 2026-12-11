"""P11 (PROTOCOL.md section 16): timing of every feature, the two controls, determinism, data helpers of
experiments/rq1_dominicks.py and dominicks_data.py. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import dominicks_data as DD
from forecast_worker.experiments import rq1_dominicks as R

VARIANTS = ["H", "H+P", "H+P_last", "H+P~shift26", "H+P~exch1", "H+P~exch2"]


def synthetic_panel(seed=0, S=12, W=120):
    rng = np.random.default_rng(seed)
    deal = (rng.random((S, W)) < 0.2).astype(float)
    price = 2.0 * (1 - 0.3 * deal)
    Y = rng.poisson(20 * (1 + 2 * deal)).astype(float)
    Y[rng.random((S, W)) < 0.05] = np.nan
    plan = {"price_ratio": price / 2.0, "deal": deal, "deal_B": deal * (rng.random((S, W)) < .5),
            "deal_C": np.zeros((S, W)), "deal_S": deal * (rng.random((S, W)) < .5)}
    stores = np.repeat(np.arange(4), S // 4)
    return {"ids": [f"x_{i}" for i in range(S)], "weeks": np.arange(156, 156 + W), "Y": Y, "plan": plan,
            "price": price, "store": stores, "upc": np.arange(S)}


def _perm(panel):
    return {s: R.exchange_perm(panel["store"], s) for s in (1, 2)}


def _copy(panel):
    return {**panel, "Y": panel["Y"].copy(), "plan": {k: v.copy() for k, v in panel["plan"].items()}}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("h", [1, 4, 8])
def test_no_later_week_enters_a_feature(variant, h):
    """Change every unit value and every plan value after the origin, except the target week's plan: no feature of
    any variant moves. Then change only the target week's plan: only H+P (and the exchanged controls, which read the
    target week of another item) move, and only in the plan columns."""
    p = synthetic_panel()
    mu = np.nanmean(p["Y"][:, :60], axis=1)
    perm = _perm(p)
    o = 80
    base = R.features(p, mu, np.array([o]), h, variant, perm)
    q = _copy(p)
    rng = np.random.default_rng(9)
    q["Y"][:, o + 1:] = rng.poisson(500, q["Y"][:, o + 1:].shape)
    for k, M in q["plan"].items():
        keep = M[:, o + h].copy()
        M[:, o + 1:] = rng.random(M[:, o + 1:].shape)
        M[:, o + h] = keep
    np.testing.assert_array_equal(base, R.features(q, mu, np.array([o]), h, variant, perm))
    r = _copy(p)
    for M in r["plan"].values():
        M[:, o + h] = M[:, o + h] + 7.0
    new = R.features(r, mu, np.array([o]), h, variant, perm)
    moved = ~((new == base) | (np.isnan(new) & np.isnan(base)))
    nh = len(R.H_COLS)
    assert not moved[:, :nh].any()
    if variant in ("H", "H+P_last", "H+P~shift26"):
        assert not moved.any()
    else:
        assert moved[:, nh:].all()


def test_target_week_units_never_enter():
    p = synthetic_panel()
    mu = np.nanmean(p["Y"][:, :60], axis=1)
    for v in VARIANTS:
        for h in (1, 8):
            a = R.features(p, mu, np.array([70]), h, v, _perm(p))
            q = _copy(p)
            q["Y"][:, 70 + h] = 1e6
            np.testing.assert_array_equal(a, R.features(q, mu, np.array([70]), h, v, _perm(p)))


def test_plan_columns_are_what_they_say():
    p = synthetic_panel()
    mu = np.ones(len(p["ids"]))
    o, h, nh = 90, 3, len(R.H_COLS)
    perm = _perm(p)
    stack = lambda j, src=p["plan"]: np.column_stack([src[c][:, j] for c in R.PLAN])
    np.testing.assert_array_equal(R.features(p, mu, np.array([o]), h, "H+P", perm)[:, nh:], stack(o + h))
    np.testing.assert_array_equal(R.features(p, mu, np.array([o]), h, "H+P_last", perm)[:, nh:], stack(o))
    np.testing.assert_array_equal(R.features(p, mu, np.array([o]), h, "H+P~shift26", perm)[:, nh:], stack(o + h - 26))
    ex = {k: v[perm[1]] for k, v in p["plan"].items()}
    np.testing.assert_array_equal(R.features(p, mu, np.array([o]), h, "H+P~exch1", perm)[:, nh:], stack(o + h, ex))
    X = R.features(p, mu, np.array([o]), h, "H", perm)
    np.testing.assert_array_equal(X[:, 0], p["Y"][:, o])
    np.testing.assert_array_equal(X[:, R.H_COLS.index("y_w-52")], p["Y"][:, o + h - 52])


def test_exchange_control():
    stores = np.array([1, 1, 1, 2, 2, 3, 4, 4, 4, 4])
    for s in (1, 2, 3):
        perm = R.exchange_perm(stores, s)
        assert sorted(perm) == list(range(len(stores)))                 # a permutation
        assert (stores[perm] == stores).all()                            # same store
        fixed = perm == np.arange(len(stores))
        assert fixed.tolist() == (stores == 3).tolist()                  # only the single-series store keeps its own
    assert not np.array_equal(R.exchange_perm(stores, 1), R.exchange_perm(stores, 2))
    np.testing.assert_array_equal(R.exchange_perm(stores, 1), R.exchange_perm(stores, 1))


def test_shift_control_reads_26_weeks_earlier_and_nan_before_start():
    p = synthetic_panel()
    X = R.features(p, np.ones(len(p["ids"])), np.array([10]), 2, "H+P~shift26", _perm(p))
    assert np.isnan(X[:, len(R.H_COLS):]).all()


def test_fit_unit_is_deterministic_and_trains_only_before_origin():
    p = synthetic_panel(S=8, W=110)
    mu = np.nanmean(p["Y"][:, :60], axis=1)
    ps = {"product": {}, "fast": {"learning_rate": 0.1, "n_estimators": 20, "min_child_samples": 5}}
    args = ("x", "H+P", p, mu, _perm(p), [90, 98], [1, 2], ps)
    a, ca, wa = R.fit_unit(args)
    b, cb, wb = R.fit_unit(args)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(wa, wb)
    # the weekly h = 2 issue at the window origin is the ordinary h = 2 forecast
    m = a[a.horizon == 2].merge(wa[wa.issue_week == wa.groupby('window').issue_week.transform('min')], on=['series', 'window', 'week'])
    np.testing.assert_allclose(m.yhat_x, m.yhat_y)
    assert (wa.week - wa.issue_week == 2).all()
    assert ca == cb
    for c in ca:
        origin_week = p["weeks"][[90, 98][c["window"]]]
        assert c["max_train_target_week"] <= origin_week


def test_series_selection_and_missing_not_zero():
    rows = []
    for upc, store, n, u in [(1, 1, 10, 5), (2, 1, 7, 50), (3, 2, 10, 3), (4, 2, 10, 9)]:
        rows += [{"upc": upc, "store": store, "week": w, "move": u} for w in range(100, 100 + n)]
    mv = pd.DataFrame(rows)
    keep = R.select_series(mv, 100, 109, 2, 0.8)
    assert keep.upc.tolist() == [4, 1]                                    # upc 2 has only 70 % valid weeks
    mv = mv.assign(unit_price=1.0, deal=0.0, deal_B=0.0, deal_C=0.0, deal_S=0.0)
    mv = mv[~((mv.upc == 4) & (mv.week == 103))]
    panel = R.build_panel(mv, keep, "x", 100, 109, 12)
    assert np.isnan(panel["Y"][0, 3]) and panel["price"][0, 3] == 1.0


def test_clean_drops_bad_rows_and_outlier_prices():
    mv = pd.DataFrame({"UPC": [1] * 5 + [1], "STORE": [1, 2, 3, 4, 1, 1], "WEEK": [5, 5, 5, 5, 6, 7],
                       "MOVE": [3, 4, 5, 6, 7, 8], "QTY": [1, 1, 1, 2, 1, 1], "PRICE": [2.0, 2.0, 20.0, 4.0, 2.2, 2.4],
                       "SALE": ["B", None, "S", "c", None, None], "PROFIT": 0, "OK": [1, 1, 1, 1, 1, 0]})
    d, rep = DD.clean(mv)
    assert rep["rows_ok"] == 5 and len(d) == 5                            # OK = 0 dropped
    assert rep["prices_outlier"] == 1                                      # 20.0 > 5 x median (2.0)
    s3 = d[(d.store == 3)].iloc[0]
    assert np.isnan(s3.unit_price)                                         # no earlier good price for store 3
    assert d[(d.store == 4)].unit_price.iloc[0] == 2.0                    # bundle: 4.0 / 2
    assert d.set_index("store").loc[[1, 2, 3, 4]].groupby(level=0).deal.first().tolist() == [1.0, 0.0, 1.0, 1.0]


def test_week_decode():
    assert DD.week_start(1) == pd.Timestamp("1989-09-14")
    assert DD.week_start(156) == pd.Timestamp("1992-09-03")
    assert DD.first_week_starting_in(1992, 9) == 156
    assert DD.first_week_starting_in(1995, 12) == 326
    assert DD.week_start(326) == pd.Timestamp("1995-12-07")


# ------------------------------------------------------------------------------------------------ PROTOCOL 16.5
def synthetic_movement(seed=0, n_store=6, weeks=range(150, 250)):
    rng = np.random.default_rng(seed)
    rows = []
    for upc in (11, 12):
        for st in range(1, n_store + 1):
            for w in weeks:
                deal = float(rng.random() < 0.2)
                pr = 2.0 * (1 - 0.25 * deal) + rng.choice([0, 0, 0.07])
                rows.append({"upc": upc, "store": st, "week": w, "move": float(rng.poisson(20 * (1 + deal))),
                             "unit_price": pr, "unit_price_rec": pr, "deal": deal, "deal_B": deal, "deal_C": 0.0, "deal_S": 0.0})
    return pd.DataFrame(rows)


def test_robust_variant_columns():
    assert R.feature_names("H+D") == R.H_COLS + [f"{c}@w" for c in R.DEAL]
    assert not any("price" in c or "chain" in c for c in R.feature_names("H+D"))
    assert R.feature_names("H+Pchain")[len(R.H_COLS)] == "chain_ratio@w"
    assert R.feature_names("H+Pcut")[len(R.H_COLS)] == "price_cut@w"
    p = synthetic_panel()
    p["plan"]["chain_ratio"] = np.random.default_rng(1).random(p["Y"].shape)
    p["plan"]["price_cut"] = (p["plan"]["price_ratio"] <= 0.95).astype(float)
    o, h, nh = 90, 3, len(R.H_COLS)
    for v in ("H+D", "H+Pchain", "H+Pcut"):
        X = R.features(p, np.ones(len(p["ids"])), np.array([o]), h, v, {})
        np.testing.assert_array_equal(X[:, nh:], np.column_stack([p["plan"][c][:, o + h] for c in R.ROBUST_COLS[v]]))


def test_chain_price_excludes_own_store_hand_case():
    mv = pd.DataFrame({"upc": 1, "store": [1, 2, 3, 4, 1, 2, 3], "week": [10, 10, 10, 10, 11, 11, 11],
                       "unit_price_rec": [9.0, 1.0, 2.0, 4.0, 9.0, 1.0, 2.0]})
    keep = pd.DataFrame({"upc": [1, 1], "store": [1, 2]})
    c = R.chain_price(mv, keep, np.array([10, 11]))
    assert c[0, 0] == 2.0                    # stores 2, 3, 4: median 2 (own 9.0 not used)
    assert c[1, 0] == 4.0                    # stores 1, 3, 4: median of 9, 2, 4
    assert np.isnan(c[0, 1]) and np.isnan(c[1, 1])    # only 2 other stores in week 11


def test_price_cut_and_inbetween_hand_case():
    pr = np.array([[2.0, 2.0, 1.52, 2.0, 1.5, 1.5, np.nan, 2.0, 0.99]])
    ib = R.inbetween(pr, half=6)
    # counts over the whole row (all within 6 weeks of week 2): 2.00 x4, 1.50 x2, 1.52 x1, 0.99 x1
    assert ib[0, 2] == 1.0 and ib[0, 8] == 1.0 and ib[0, 0] == 0.0 and ib[0, 4] == 0.0 and np.isnan(ib[0, 6])
    mv = synthetic_movement()
    keep = R.select_series(mv, 150, 220, 4, 0.8)
    panel = R.build_panel(mv, keep, "x", 150, 249, 12)
    pr = panel["plan"]["price_ratio"]
    np.testing.assert_array_equal(panel["plan"]["price_cut"], (pr <= 0.95 + 1e-12).astype(float))


@pytest.mark.parametrize("h", [1, 2, 8])
def test_chain_variant_never_reads_own_target_week_price_or_units(h):
    """Change the store's own price and units in the target week (and every later week): no H+Pchain feature moves
    and the fitted forecast does not move. Changing another store's price in the target week does move the column."""
    mv = synthetic_movement()
    keep = R.select_series(mv, 150, 220, 4, 0.8)
    o_week, mu = 230, None
    def run(m):
        panel = R.build_panel(m, keep, "x", 150, 249, 12)
        o = int(np.flatnonzero(panel["weeks"] == o_week)[0])
        mu_ = np.nanmean(panel["Y"][:, : o + 1], axis=1)
        X = R.features(panel, mu_, np.array([o]), h, "H+Pchain", {})
        ps = {"fast": {"learning_rate": 0.1, "n_estimators": 20, "min_child_samples": 5}}
        f, _, _ = R.fit_unit(("x", "H+Pchain", panel, mu_, {}, [o], [h], ps))
        return X, f.yhat.to_numpy(), panel
    X0, f0, p0 = run(mv)
    m = mv.copy()
    s0 = keep.iloc[0]
    own = (m.upc == s0.upc) & (m.store == s0.store) & (m.week > o_week)
    m.loc[own, ["unit_price", "unit_price_rec"]] = 0.37
    m.loc[own, "move"] = 999.0
    X1, f1, p1 = run(m)
    nh = len(R.H_COLS)
    np.testing.assert_array_equal(X0[:, nh:], X1[:, nh:])
    np.testing.assert_array_equal(X0, X1)
    np.testing.assert_array_equal(f0, f1)
    m2 = mv.copy()
    other = (m2.upc == s0.upc) & (m2.store != s0.store) & (m2.week == o_week + h)
    m2.loc[other, "unit_price_rec"] = 0.5
    X2, _, _ = run(m2)
    assert X2[0, nh] != X0[0, nh]

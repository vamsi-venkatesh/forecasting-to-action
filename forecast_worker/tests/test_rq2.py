"""Package P1 (thesis RQ2): probabilistic metrics, significance tests, calibration methods, reconciliation, inner
validation, and the calibration experiment kind. Hand-computed numbers are written out in the comments."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from forecast_worker import calibration as C
from forecast_worker.calendar import MONTHLY
from forecast_worker.experiments import conformal as CF
from forecast_worker.experiments import datasets as D
from forecast_worker.experiments import harness as H
from forecast_worker.experiments import metrics as M
from forecast_worker.experiments import reconcile as R
from forecast_worker.experiments import significance as SG

CFG = Path(__file__).resolve().parents[1] / "experiments/configs"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("THESIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("THESIS_FINAL_LEDGER", str(tmp_path / "ledger.jsonl"))


# ------------------------------------------------------------------------------------------- 1. metrics
def test_pinball_by_hand():
    # y=10, q=8, tau=.9: u=2 -> max(1.8, -0.2) = 1.8 ; q=12: u=-2 -> max(-1.8, 0.2) = 0.2
    assert M.pinball([10, 10], [8, 12], 0.9).tolist() == pytest.approx([1.8, 0.2])


def test_interval_score_and_coverage_by_hand():
    # [8, 12] at 80% (alpha .2): inside -> width 4; y=14 -> 4 + 10*2 = 24; y=7 -> 4 + 10*1 = 14
    assert M.interval_score([10, 14, 7], [8] * 3, [12] * 3, 80).tolist() == pytest.approx([4, 24, 14])
    assert M.covered([10, 14, 7], [8] * 3, [12] * 3).tolist() == [True, False, False]


def test_crps_and_wql_from_a_quantile_grid_by_hand():
    taus = (0.25, 0.5, 0.75)
    # y=2, q=(1,2,3): rho = .25, 0, .25 -> CRPS ~ mean(2*rho) = 1/3
    assert M.crps_from_quantiles([2], [[1, 2, 3]], taus)[0] == pytest.approx(1 / 3)
    # two identical points: per tau 2*sum(rho)/sum|y| = .25, 0, .25 -> wQL = 1/6
    assert M.weighted_quantile_loss([2, 2], [[1, 2, 3], [1, 2, 3]], taus) == pytest.approx(1 / 6)
    assert M.crps_from_quantiles([5], [[5, 5, 5]], taus)[0] == 0


def test_quantile_grid_from_interval_half_widths():
    g = M.quantiles_from_intervals([10.0], {50: [1.0], 80: [2.0], 90: [3.0]})
    assert [float(g[c][0]) for c in M.QCOLS] == [7, 8, 9, 10, 11, 12, 13]


# ---------------------------------------------------------------------------------------- 6. significance
def test_dm_hln_by_hand():
    d = [1, 2, 3, 4]
    # lags 0: mean 2.5, gamma0 = 1.25, DM = 2.5/sqrt(1.25/4) = 4.4721; HLN factor sqrt(3/4) -> 3.8730
    r = SG.dm_hln(d, 0)
    assert r["stat"] == pytest.approx(4.47214 * math.sqrt(0.75), rel=1e-4)
    assert r["p"] == pytest.approx(2 * stats.t.sf(r["stat"], 3))
    # lags 1: gamma1 = 1.25/4 = .3125, V = 1.875, DM = 3.6515; h=2 factor sqrt(1.5/4) -> sqrt(5)
    assert SG.dm_hln(d, 1)["stat"] == pytest.approx(math.sqrt(5), rel=1e-6)
    assert SG.overlap_lags(12, 1) == 11 and SG.overlap_lags(28, 7) == 3 and SG.overlap_lags(1, 3) == 0


def test_benjamini_hochberg_and_holm_by_hand():
    rej, adj = SG.benjamini_hochberg([0.01, 0.04, 0.03, 0.2], 0.05)
    assert rej.tolist() == [True, False, False, False]
    assert adj.tolist() == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.2])        # .2*4/4 = .2
    hr, hadj = SG.holm([0.01, 0.04, 0.03, 0.2], 0.05)
    assert hr.tolist() == [True, False, False, False] and hadj.tolist() == pytest.approx([0.04, 0.09, 0.09, 0.2])
    rej, adj = SG.benjamini_hochberg([0.01, np.nan], 0.05)
    assert rej.tolist() == [True, False] and math.isnan(adj[1])


def test_block_bootstrap_interval_is_seeded_and_brackets_a_constant():
    D_ = np.full((10, 3), 2.0)
    r = SG.block_bootstrap_ci(D_, 3, 200, seed=1)
    assert r["lo"] == r["hi"] == r["mean"] == 2.0
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (30, 5))
    a, b = SG.block_bootstrap_ci(X, 4, 300, seed=5), SG.block_bootstrap_ci(X, 4, 300, seed=5)
    assert a == b and a["lo"] < a["mean"] < a["hi"]


def test_verdict_needs_both_the_interval_and_the_bh_rejection():
    assert SG.verdict(-0.3, -0.1, True, "A", "B") == "A better"
    assert SG.verdict(0.1, 0.3, True, "A", "B") == "B better"
    assert SG.verdict(-0.3, 0.1, True) == "not distinguishable"
    assert SG.verdict(-0.3, -0.1, False) == "not distinguishable"


# ----------------------------------------------------------------------------------------- 2. calibration
def _cal_frame():
    """One model, one series, horizon 2, monthly origins Jan..Jun 2020; target of origin o is o + 2 months,
    published one month after its period (as M4). Errors grow so quantiles are distinguishable."""
    rows = []
    for k, o in enumerate(pd.date_range("2020-01-01", periods=6, freq="MS")):
        for s in range(12):
            ds = o + pd.offsets.MonthBegin(2)
            rows.append({"model": "m", "series": f"s{s}", "origin": o, "horizon": 2, "ds": ds, "y": 100.0 + (s + 1) * (k + 1),
                         "yhat": 100.0, "s_m": 1.0, "target_available_at": pd.Timestamp(ds + pd.offsets.MonthBegin(), tz="UTC")})
    return pd.DataFrame(rows)


def _cutoff(o):
    return pd.Timestamp(pd.Timestamp(o) + MONTHLY.periods(1), tz="UTC")


def test_usable_admits_only_published_targets_of_earlier_origins():
    f = _cal_frame()
    o = pd.Timestamp("2020-05-01")
    u = CF.usable(f, o, _cutoff(o))
    # target of origin o' is o'+2, published o'+3 <= o+1  <=>  o' <= o - 2 months
    assert sorted(u.origin.unique()) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01"), pd.Timestamp("2020-03-01")]


def test_a_future_residual_cannot_enter_any_calibration_method():
    f = _cal_frame()
    o = pd.Timestamp("2020-05-01")
    ref, _ = CF.calibrate(f, _cutoff, window=36, min_scores=10)
    at = lambda r: r[r.origin == o].sort_values(["method", "series"]).drop(columns="origin").reset_index(drop=True)
    # make every residual NOT published by o's cutoff enormous: origins 2020-04 (target 06, published 07) and later
    fut = f.copy()
    late = fut.target_available_at > _cutoff(o)
    assert late.any() and (fut.loc[late, "origin"] >= pd.Timestamp("2020-04-01")).all()
    fut.loc[late, "y"] = 1e9
    got, _ = CF.calibrate(fut, _cutoff, window=36, min_scores=10)
    pd.testing.assert_frame_equal(at(ref), at(got))
    # sensitivity check: a PAST published residual does move the intervals at o
    past = f.copy()
    past.loc[past.origin == pd.Timestamp("2020-01-01"), "y"] = 1e6
    moved, _ = CF.calibrate(past, _cutoff, window=36, min_scores=10)
    assert not at(ref).equals(at(moved))


def test_split_conformal_quantile_is_the_finite_sample_order_statistic():
    s = np.arange(1, 20, dtype=float)                       # n = 19; 80%: ceil(20*.8) = 16th smallest = 16
    assert CF.conformal_q(s, 80) == (16.0, False)
    assert CF.conformal_q(np.arange(1, 5, dtype=float), 90) == (4.0, True)     # ceil(5*.9)=5 > 4: capped


def test_product_method_reuses_calibration_py_log_ratio_quantile():
    f = _cal_frame()
    o = pd.Timestamp("2020-05-01")
    res, _ = CF.calibrate(f, _cutoff, window=36, min_scores=10)
    pool = CF.usable(f, o, _cutoff(o))
    q = C.quantile(C._log_scores(pool), 80)
    row = res[(res.method == "product") & (res.origin == o)].iloc[0]
    assert row.lo_80 == pytest.approx(100 / math.exp(q)) and row.hi_80 == pytest.approx(100 * math.exp(q))


def test_aci_widens_after_misses_and_starts_at_the_split_level():
    f = _cal_frame()
    res, _ = CF.calibrate(f, _cutoff, window=36, gamma=0.2, min_scores=10)
    split = res[res.method == "split"].set_index(["origin", "series"])
    aci = res[res.method == "aci"].set_index(["origin", "series"])
    first = sorted(res.origin.unique())[0]
    assert np.allclose(aci.loc[first].hi_80, split.loc[first].hi_80)          # no feedback yet: alpha_t = alpha
    # growing errors -> the largest series misses -> its alpha_t falls -> wider than split later on
    last = sorted(res.origin.unique())[-1]
    assert aci.loc[(last, "s11")].hi_80 >= split.loc[(last, "s11")].hi_80


# -------------------------------------------------------------------------------------- 3. reconciliation
S_TOY = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])


def test_ols_wls_and_bottom_up_by_hand():
    y = np.array([10.0, 4.0, 5.0])
    G, _ = R.projection(S_TOY, "ols")
    assert R.reconcile(S_TOY, G, y) == pytest.approx([29 / 3, 13 / 3, 16 / 3])        # (S'S)^-1 S'y = [13/3, 16/3]
    G, _ = R.projection(S_TOY, "wls_struct")
    assert R.reconcile(S_TOY, G, y) == pytest.approx([9.5, 4.25, 5.25])               # W = diag(2,1,1)
    G, _ = R.projection(S_TOY, "bottom_up")
    assert R.reconcile(S_TOY, G, y) == pytest.approx([9.0, 4.0, 5.0])
    assert R.coherence_error(S_TOY, y).tolist() == [1.0, 0.0, 0.0]


def test_mint_with_identity_errors_equals_ols_and_is_coherent():
    rng = np.random.default_rng(3)
    E = rng.normal(0, 1, (400, 3))
    E = (E - E.mean(0)) / E.std(0, ddof=1)
    G, info = R.projection(S_TOY, "mint_shrink", E)
    y = np.array([10.0, 4.0, 5.0])
    rec = R.reconcile(S_TOY, G, y)
    assert R.coherence_error(S_TOY, rec).max() < 1e-9
    W, lam = R.shrink_covariance(E)
    Winv = np.linalg.inv(W)
    want = S_TOY @ np.linalg.solve(S_TOY.T @ Winv @ S_TOY, S_TOY.T @ Winv @ y)
    assert rec == pytest.approx(want)
    samples = rng.normal(0, 1, (50, 3)) + y
    assert R.coherence_error(S_TOY, R.reconcile(S_TOY, G, samples)).max() < 1e-9


def _lambda_explicit(E):
    T, n = E.shape
    X = E - E.mean(0)
    Z = X / X.std(0, ddof=1)
    w = np.einsum("ti,tj->tij", Z, Z)
    var_r = T / (T - 1) ** 3 * ((w - w.mean(0)) ** 2).sum(0)
    R_ = Z.T @ Z / (T - 1)
    off = ~np.eye(n, dtype=bool)
    return float(np.clip(var_r[off].sum() / (R_[off] ** 2).sum(), 0, 1))


@pytest.mark.parametrize("n", [4, 70])          # 70 > 64 exercises the memory-light branch
def test_shrinkage_intensity_matches_the_schafer_strimmer_formula(n):
    rng = np.random.default_rng(n)
    E = rng.normal(0, 1, (25, n)) + rng.normal(0, 1, (25, 1))
    W, lam = R.shrink_covariance(E)
    assert lam == pytest.approx(_lambda_explicit(E), rel=1e-9)
    Sig = np.cov(E, rowvar=False)
    assert np.allclose(np.diag(W), np.diag(Sig)) and np.allclose(W[0, 1], (1 - lam) * Sig[0, 1])


def test_summing_matrix_from_the_harness_hierarchy():
    panel, _ = D.load_synthetic(None, {"seed": 7})
    spec = D.DATASETS["synthetic_monthly"]
    nodes = H.aggregate(panel, spec)
    order = {n: i for i, (n, _) in enumerate(spec.levels)}
    ids = nodes.drop_duplicates("unique_id").assign(o=lambda x: x.level.map(order)).sort_values(["o", "unique_id"]).unique_id.tolist()
    S, bottom, _ = R.summing_matrix(panel, spec.levels, ids)
    assert ids[0] == "total/total" and S[0].tolist() == [1, 1, 1, 1] and np.allclose(S[-4:], np.eye(4))
    one = nodes[nodes.ds == nodes.ds.min()].set_index("unique_id").loc[ids, "y"].to_numpy()
    assert R.coherence_error(S, one).max() < 1e-9            # the data themselves are coherent


# -------------------------------------------------------------------------------------- 1/2. models + kind
def test_quantile_wrapper_80pct_bounds_equal_the_product_wrapper():
    from forecast_worker.evaluate import _forecast_at
    from forecast_worker.experiments.models import stat_quantiles_at
    panel, _ = D.load_synthetic(None, {"seed": 7})
    o = pd.Timestamp("2016-06-01")
    prod, _ = _forecast_at(panel, o, 3, 0, {"naive", "seasonal_naive_12", "ets"}, MONTHLY, "point")
    mine, _ = stat_quantiles_at(panel, o, [1, 2, 3], 0, {"naive", "seasonal_naive_12", "ets"}, MONTHLY)
    j = prod.merge(mine, on=["model", "unique_id", "ds", "horizon"])
    assert len(j) == len(prod) == 36
    assert np.allclose(j.lo, j.q10) and np.allclose(j.hi, j.q90) and np.allclose(j.yhat_x, j.yhat_y)
    assert (np.diff(j[list(M.QCOLS)].to_numpy(), axis=1) >= -1e-9).all()


def test_calibration_kind_is_deterministic_verified_and_scores_identical_points(tmp_path):
    cfg = CFG / "synthetic_calibration_test.json"
    a, b = H.run(cfg, tmp_path / "a"), H.run(cfg, tmp_path / "b")
    for name in ("metrics.csv", "forecasts.parquet", "comparisons.csv", "results.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert H.verify(a) == []
    fc = pd.read_parquet(a / "forecasts.parquet")
    sc = fc[fc.scored]
    per = sc.groupby("method").size()
    assert set(per.index) == {"native", "split", "aci", "product"} and per.nunique() == 1   # identical points
    keys = lambda m: set(map(tuple, sc[sc.method == m][["model", "series", "origin", "horizon"]].to_numpy()))
    assert keys("aci") == keys("native") == keys("product") == keys("split")
    m = pd.read_csv(a / "metrics.csv")
    assert {"coverage_50", "coverage_80", "coverage_90", "width_s_80", "is_s_90", "crps_s", "wql"} <= set(m.columns)
    assert {"all", "calm"} <= set(m.regime)
    comps = pd.read_csv(a / "comparisons.csv")
    assert {"verdict", "dm_p_bh", "ci_lo", "ci_hi", "family_size"} <= set(comps.columns)
    man = json.loads((a / "manifest.json").read_text())
    assert set(man["outputs"]) == {"resolved_config.json", "forecasts.parquet", "metrics.csv", "comparisons.csv", "results.json", "skipped.json"}


def test_p0_configs_keep_their_hash():
    """P1 added config keys only for the new kinds: the P0 smoke run directories stay reproducible."""
    r = H.resolve_config(H.load_config(CFG / "smoke_m4_monthly.json"))
    assert "kind" not in r and "params" not in r
    assert H._canon(r).encode() and __import__("hashlib").sha256(H._canon(r).encode()).hexdigest()[:12] == "9f3cde597327"


# ----------------------------------------------------------------------------------------- 4. inner validation
def test_no_inner_fold_sees_data_after_the_outer_origin():
    from forecast_worker.experiments import rq2
    panel, _ = D.load_synthetic(None, {"seed": 7})
    o = pd.Timestamp("2016-06-01")
    from forecast_worker.baseline import training_at
    train = training_at(panel, o, 0, MONTHLY)[["unique_id", "ds", "y"]]
    seen = []

    def spy(lags, transform, params, cal):
        real = rq2._ml_model(lags, transform, params, cal)

        class Spy:
            def cross_validation(self, df, **kw):
                seen.append(pd.Timestamp(df["ds"].max()))
                cv = real.cross_validation(df=df, **kw)
                seen.append(pd.Timestamp(cv["ds"].max()))
                return cv
        return Spy()
    grid = rq2.grid_of({"lag_sets": {"a": [1, 2]}, "transforms": ["none", "diff1"], "param_sets": {"p": {"n_estimators": 5}}})
    sc = H._scales(train, 12).set_index("unique_id")["s_m"]
    best, scores, audit = rq2.inner_select(train, o, grid, 3, 2, 3, sc, MONTHLY, make=spy)
    assert len(scores) == 2 and seen and max(seen) <= o
    assert pd.Timestamp(audit["max_validation_ds"]) <= o and all(pd.Timestamp(c) < o for c in audit["inner_cutoffs"])
    leaked = pd.concat([train, pd.DataFrame({"unique_id": ["A1"], "ds": [o + MONTHLY.step], "y": [1.0]})])
    with pytest.raises(SystemExit):
        rq2.inner_select(leaked, o, grid, 3, 2, 3, sc, MONTHLY, make=spy)

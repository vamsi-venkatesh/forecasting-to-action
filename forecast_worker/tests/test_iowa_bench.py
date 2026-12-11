"""tools/iowa_bench.py: sampling, panel and scoring checks on synthetic data (no real data, no model fit)."""
import json
import numpy as np
import pandas as pd
import pytest

from tools import iowa_bench as B


def test_largest_remainder_allocation_by_hand():
    # exact shares 2.5 / 1.5 / 1.0 -> floors 2 / 1 / 1, one seat left, tie .5 / .5 broken by cell order -> a
    assert B.allocate({"a": 5, "b": 3, "c": 2}, 5) == {"a": 3, "b": 1, "c": 1}
    assert B.allocate({"a": 5, "b": 3, "c": 2}, 10) == {"a": 5, "b": 3, "c": 2}
    with pytest.raises(ValueError):
        B.allocate({"a": 1}, 2)


def _pop(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    cls = rng.choice(["smooth", "intermittent", "lumpy"], size=n, p=[0.02, 0.7, 0.28])
    band = rng.choice(["low", "mid", "high"], size=n)
    band[cls == "smooth"] = "high"
    return pd.DataFrame({"store_no": [f"{i % 97:04d}" for i in range(n)], "item_no": [f"{i}" for i in range(n)],
                         "demand_class": cls, "volume_band": band})


def test_samples_are_nested_proportional_and_reproducible():
    pop = _pop()
    s, meta = B.draw(pop, sizes=(10, 100, 1000), seed=7)
    for a, b in ((10, 100), (100, 1000)):
        assert set(s.series_id[s[f"in_{a}"]]) <= set(s.series_id[s[f"in_{b}"]])
    for n in (10, 100, 1000):
        assert int(s[f"in_{n}"].sum()) == n
        got = (s[s[f"in_{n}"]].demand_class + "/" + s[s[f"in_{n}"]].volume_band).value_counts().to_dict()
        want = {c: q for c, q in B.allocate(meta["population"], n).items() if q}
        assert got == want
    s2, _ = B.draw(pop.sample(frac=1, random_state=3), sizes=(10, 100, 1000), seed=7)    # input order does not matter
    assert s.sort_values("series_id").in_100.tolist() == s2.sort_values("series_id").in_100.tolist()
    assert s.census.sum() == (pop.demand_class == "smooth").sum()


def _rows():
    w = lambda d: pd.Timestamp(d)
    return pd.DataFrame({"series_id": ["A", "A", "A", "A", "B", "B"],
                         "week": [w("2025-09-01"), w("2025-09-15"), w("2025-09-29"), w("2025-10-13"), w("2025-09-08"), w("2025-09-22")],
                         "bottles": [5.0, -3.0, 2.0, 99.0, 4.0, -1.0], "dollars": [50.0, -30.0, 20.0, 990.0, 8.0, -2.0]})


def test_panel_fills_zeros_clips_negatives_and_writes_nothing_after_the_window():
    sales, price, c = B.build_panel(_rows(), pd.DataFrame({"series_id": ["A", "B"]}), "2025-10-06", "2025-09-22")
    a = sales[sales.series_id == "A"]
    assert a.week_start.tolist() == ["2025-09-01", "2025-09-08", "2025-09-15", "2025-09-22", "2025-09-29", "2025-10-06"]
    assert a.qty.tolist() == [5.0, 0.0, 0.0, 0.0, 2.0, 0.0]                  # zero-filled, -3 set to 0, 99 (after) gone
    assert sales[sales.series_id == "B"].qty.tolist() == [4.0, 0.0, 0.0, 0.0, 0.0]
    assert c["source_rows_after_last_week_dropped"] == 1
    assert c["negative_weeks_set_to_zero_before_holdout"] == 1 and c["negative_weeks_set_to_zero_in_holdout"] == 1
    assert c["zero_filled_weeks"] == 3 + 3 and c["negative_bottles_removed"] == 4.0
    assert (pd.to_datetime(sales.week_start) <= pd.Timestamp("2025-10-06")).all()
    assert sales.available_at.iloc[0] == "2025-09-08T00:00:00Z"
    chk = B.leak_check(sales, "2025-10-06", "2025-09-22", holdout_weeks=3)
    assert chk["ok"] and chk["rows_after_last_week"] == 0 and chk["every_series_ends_on_last_week"]
    assert price.set_index("series_id").price.to_dict() == pytest.approx({"A": 20 / 2, "B": 8 / 4})   # 52 weeks before 09-22


def test_leak_check_fails_on_a_row_after_the_window():
    sales, _, _ = B.build_panel(_rows(), pd.DataFrame({"series_id": ["A"]}), "2025-10-13", "2025-09-22")
    assert not B.leak_check(sales, "2025-10-06", "2025-09-15", holdout_weeks=4)["ok"]


def test_scores_against_hand_computed_values():
    sales = pd.DataFrame({"series_id": ["A"] * 4, "week_start": ["2025-01-06", "2025-01-13", "2025-01-20", "2025-01-27"],
                          "qty": [0.0, 2.0, 0.0, 0.0]})
    sc = B.pre_scales(sales, "2025-01-27")                    # diffs 2, -2: |d| mean 2, d^2 mean 4
    assert sc.loc["A"].tolist() == [2.0, 4.0]
    df = pd.DataFrame({"unique_id": ["A", "A"], "y": [0.0, 2.0], "yhat": [1.0, 1.0],
                       "lo_80": [0.0, 0.5], "hi_80": [2.0, 1.5], "lo_90": [0.0, 0.0], "hi_90": [3.0, 3.0]})
    m = B.metrics(df, sc, pd.Series({"A": 10.0}), mase=True)
    assert m["rmsse"] == pytest.approx(np.sqrt(1 / 4))          # mean squared error 1, scale 4
    assert m["mase"] == pytest.approx(0.5)                      # |e| 1 / 2
    assert m["bias_rel"] == 0 and m["wape_bottles"] == 1 and m["wape_dollars"] == 1
    assert m["coverage_80"] == 0.5 and m["coverage_90"] == 1 and m["ranged_80"] == 2 and m["coverage_50"] is None
    assert m["width_80"] == pytest.approx(1.5)
    assert m["pinball_10"] == pytest.approx((0.9 * 0 + 0.1 * 1.5) / 2)   # y=0 at lo 0: 0; y=2 above lo .5: .1*1.5
    assert m["pinball_90"] == pytest.approx((0.1 * 2 + 0.9 * 0.5) / 2)   # y=0 below hi 2: .1*2; y=2 above 1.5: .9*.5
    assert m["pinball_50_point"] == pytest.approx(0.5)
    assert B.pinball(np.array([3.0]), np.array([1.0]), 0.9) == pytest.approx(1.8)
    assert B.pinball(np.array([1.0]), np.array([3.0]), 0.1) == pytest.approx(1.8)


def test_paired_comparison_sign_and_counts():
    sc = pd.DataFrame({"a": [1.0] * 20, "q": [1.0] * 20}, index=[f"S{i}" for i in range(20)])
    rows = [(f"S{i}", d, 1.0) for i in range(20) for d in ("w1", "w2")]
    base = pd.DataFrame(rows, columns=["unique_id", "ds", "y"])
    good = base.assign(yhat=base.y + 0.5)
    bad = base.assign(yhat=base.y + 1.0)
    r = B.paired(good, bad, sc, n_boot=200)
    assert r["series"] == 20 and r["mean_diff_a_minus_b"] == pytest.approx(0.25 - 1.0)
    assert r["series_a_better"] == 20 and r["bootstrap_95ci"][1] < 0 and r["wilcoxon_p"] < 0.01


def test_final_window_is_refused():
    with pytest.raises(SystemExit):
        B.window_of("final")
    with pytest.raises(SystemExit):
        B.main(["sample", "--window", "final"])


# ------------------------------------------------------------------------------------------------ I5 (final window) additions
def test_final_window_needs_the_explicit_flag_and_only_then():
    assert B.window_of("final", final_ok=True).name == "final"
    with pytest.raises(SystemExit):
        B.main(["panel", "--window", "final", "--n", "100", "--work", "x"])
    assert B.window_of("development").name == "development"


def test_old_metric_values_unchanged_and_tail_shares_added():
    sc = pd.DataFrame({"a": [2.0], "q": [4.0]}, index=["A"])
    df = pd.DataFrame({"unique_id": ["A"] * 4, "y": [0.0, 2.0, 5.0, 1.0], "yhat": [1.0, 1.0, 1.0, 1.0],
                       "lo_80": [0.0, 0.5, 0.0, 2.0], "hi_80": [2.0, 1.5, 3.0, 3.0], "lo_90": [0.0] * 4, "hi_90": [3.0] * 4,
                       "lo_50": [0.5, 0.5, 0.5, 0.5], "hi_50": [1.5, 1.5, 1.5, 1.5]})
    m = B.metrics(df, sc, pd.Series({"A": 1.0}), mase=False)
    assert m["coverage_80"] == 0.25 and m["coverage_90"] == 0.75 and m["width_80"] == pytest.approx(1.75) and m["bias_rel"] == pytest.approx(-0.5)
    assert m["above_80"] == 0.5 and m["below_80"] == 0.25          # y=2 above 1.5, y=5 above 3; y=1 below 2
    assert m["above_90"] == 0.25 and m["below_90"] == 0.0
    assert m["coverage_50"] == 0.25 and m["above_50"] == 0.5 and m["below_50"] == 0.25
    assert m["above_80"] + m["below_80"] + m["coverage_80"] == pytest.approx(1.0)


def _weekly(tmp_path, n_series=23, last="2025-10-20"):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(5)
    weeks = pd.date_range("2023-01-02", last, freq="W-MON")
    rows = []
    for i in range(n_series):
        for w in weeks[rng.random(len(weeks)) < 0.4]:
            rows.append((w.date(), f"{i % 3:04d}", f"{i:05d}", float(rng.integers(-2, 9)), float(rng.integers(1, 90)), 1.0, 1))
    df = pd.DataFrame(rows, columns=["week", "store_no", "item_no", "bottles", "dollars", "liters", "lines"])
    df["week"] = pd.to_datetime(df.week).dt.date
    t = pa.Table.from_pandas(df, preserve_index=False).set_column(0, "week", pa.array(df.week, pa.date32()))
    pq.write_table(t, tmp_path / "weekly_store_item.parquet")
    ids = df.groupby(["store_no", "item_no"]).size().reset_index()[["store_no", "item_no"]]
    samp = ids.assign(series_id=ids.store_no + "|" + ids.item_no, demand_class="lumpy", volume_band="mid", cell_rank=0, in_100=True, census=False)
    samp.to_parquet(tmp_path / "samples_development.parquet", index=False)
    return len(ids)


def test_chunked_panel_equals_one_pass_and_lean_scoring_equals_csv_scoring(tmp_path):
    import shutil
    n = _weekly(tmp_path)
    one, many = tmp_path / "one", tmp_path / "many"
    B.cmd_panel("development", 100, False, one, derived=tmp_path, chunk=10_000)
    B.cmd_panel("development", 100, False, many, derived=tmp_path, chunk=5)
    a, b = one / "development" / "n100", many / "development" / "n100"
    for f in ("sales_weekly.csv", "bench_prices.csv", "bench_series.csv", "bench_scales.parquet", "bench_actuals.parquet", "bench_matail.parquet"):
        if f.endswith(".csv"):
            assert (a / f).read_bytes() == (b / f).read_bytes(), f
        else:
            pd.testing.assert_frame_equal(pd.read_parquet(a / f), pd.read_parquet(b / f))
    ma, mb = json.loads((a / "bench_panel.json").read_text()), json.loads((b / "bench_panel.json").read_text())
    assert ma["counts"] == mb["counts"] and mb["leak_check"]["ok"] and mb["leak_check"]["chunks"] == -(-n // 5)
    sales = pd.read_csv(a / "sales_weekly.csv", dtype={"series_id": str})
    sc_old = B.pre_scales(sales, "2025-09-01")
    pd.testing.assert_frame_equal(pd.read_parquet(a / "bench_scales.parquet").sort_index(), sc_old.sort_index())
    # the 13-week average at an origin: lean tail = harness's whole-series rolling mean
    ref = sales[sales.week_start == "2025-08-25"].rename(columns={"series_id": "unique_id"}).assign(ds="2025-09-01", origin="2025-08-25", horizon=1)[["unique_id", "ds", "origin", "horizon"]]
    old = B.ma13_at(sales, ref)
    new = B.ma13_from_tail(pd.read_parquet(a / "bench_matail.parquet"), ref)
    pd.testing.assert_frame_equal(old.reset_index(drop=True), new.reset_index(drop=True))
    shutil.rmtree(tmp_path / "one"); shutil.rmtree(tmp_path / "many")


def test_chunked_read_of_the_forecast_file_equals_one_read(tmp_path):
    rng = np.random.default_rng(1)
    n = 5000
    df = pd.DataFrame({"unique_id": [f"S{i % 40}" for i in range(n)], "origin": "2025-08-25", "ds": ["2025-09-01" if i % 2 else "2025-07-07" for i in range(n)],
                       "split": rng.choice(["tail", "backtest"], n), "model": "m", "yhat": rng.random(n), "lo_80": rng.random(n), "hi_80": rng.random(n)})
    p = tmp_path / "f.csv"
    df.to_csv(p, index=False)
    keep = lambda c: (c.split == "tail") & (c.ds >= "2025-09-01")
    a = B.read_filtered(p, keep, chunksize=10_000_000)
    b = B.read_filtered(p, keep, chunksize=333)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == int(((df.split == "tail") & (df.ds >= "2025-09-01")).sum())


def _fake_panel(rmsse, cov, bias, series, classes=None):
    base = {"rmsse": rmsse, "coverage_80": cov, "bias_rel": bias}
    return {"panel": {"counts": {"series": series}}, "tables": {"all": {"rule3": base}}, "runs": {}, "paired": {}}


def test_claims_apply_the_written_rules_and_say_not_reached():
    p10 = _fake_panel(0.50, 0.9, -0.04, 10_000)
    p10["tables"]["all"].update({"snaive": {"rmsse": 0.8}, "ma13": {"rmsse": 0.55}, "rule1": {"rmsse": 0.49}})
    p10["tables"]["intermittent"] = {"series_in_sample": 7000, "verdict_allowed_D5": True, "methods": {"rule3": {"coverage_80": 0.9, "bias_rel": -0.06}}}
    p10["tables"]["smooth"] = {"series_in_sample": 44, "verdict_allowed_D5": False, "methods": {}}
    p10["runs"]["rule3"] = {"status": "finished", "wall_seconds": 899.0}
    p1k = {"paired": {"A2 rule3 vs default": {"series": 1000, "rmsse_a": 0.5, "rmsse_b": 0.5, "rmsse_gap_pct": 0.5, "bootstrap_95ci": [0.01, 0.05],
                                               "mean_diff_a_minus_b": 0.03, "wilcoxon_p": 0.01, "series_a_better": 400, "series_b_better": 600}}, "tables": {"all": {}}, "runs": {}}
    res = {"panels": {"n10000": p10, "n1000": p1k, "n100000": {"runs": {"rule3": {"status": "stopped", "stopped_after_seconds": 5.0, "stopped_reason": "swap"}}, "tables": {"all": {}}}}}
    c = {x["claim"]: x for x in B.claims(res)}
    assert c["A1"]["verdict"] == "PASS" and c["A3"]["verdict"] == "FAIL" and c["S1"]["verdict"] == "PASS"
    assert c["A2"]["verdict"] == "READINGS DISAGREE"         # gap +0.5 % (within 1 %) but the paired interval lies above 0
    assert c["B1"]["verdict"] == "PASS"                      # -0.04 >= -0.05
    assert c["R1"]["verdict"] == "FAIL" and "smooth (n=44): no verdict" in c["R1"]["measured"]
    assert c["S2"]["verdict"] == "FAIL"
    assert B.claims({"panels": {}})[0]["verdict"] == "NOT REACHED"

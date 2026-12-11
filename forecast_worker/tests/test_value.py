"""Value engine (forecast_worker/value.py): the product function behind the value report and dashboard (P3)."""
import math

import numpy as np
import pandas as pd
import pytest

from forecast_worker import value as V


def _history(n_items=6, weeks=170, money=True, pack=True, seed=7):
    rng = np.random.default_rng(seed)
    wk = pd.date_range("2022-01-03", periods=weeks, freq="7D")
    rows = []
    for i in range(n_items):
        lam = 20 + 10 * i
        for t, w in enumerate(wk):
            q = rng.poisson(lam * (1.2 if t % 52 < 4 else 1.0))
            r = {"item": f"I{i}", "week": w, "quantity": q}
            if money:
                r["revenue"] = q * (10.0 + i)
            if pack:
                r["case_size"] = 6
                r["vendor"] = f"V{i % 2}"
            rows.append(r)
    return pd.DataFrame(rows)


def _forecasts(h: V.History, start_ix: int, H=2, noise=0.15, seed=3):
    """Out-of-sample forecasts at every origin from start_ix: the truth's local mean with noise (never the future)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, item in enumerate(h.items):
        for o in range(start_ix, len(h.weeks) - 1):
            base = h.Y[i, max(o - 7, 0): o + 1].mean()
            for k in range(1, H + 1):
                f = base * (1 + noise * rng.standard_normal())
                rows.append({"item": item, "origin": h.weeks[o], "horizon": k, "yhat": f, "lo_80": 0.8 * f, "hi_80": 1.2 * f})
    return pd.DataFrame(rows)


def _issued(h: V.History, W=2):
    o = h.weeks[-1]
    return pd.DataFrame([{"item": it, "origin": o, "horizon": k, "yhat": float(h.Y[i, -8:].mean())}
                         for i, it in enumerate(h.items) for k in range(1, W + 1)])


def test_critical_ratio_and_pool_ceiling():
    # p = 1.5 c, hold 0.25 / 52 per week: tau = 0.5 / (0.5 + 0.25/52) = 0.990476...
    tau = V.critical_ratio(np.array([15.0]), np.array([10.0]), 0.25, 1)[0]
    assert tau == pytest.approx(0.5 / (0.5 + 0.25 / 52))
    assert V.pool_ceiling(52) == pytest.approx(51 / 52)
    assert tau > 51 / 52                         # the case's finding: above what 52 errors can express
    assert V.pool_ceiling(260) > tau             # a longer pool can express it
    assert math.isnan(V.critical_ratio(np.array([5.0]), np.array([10.0]), 0.25, 1)[0])   # no margin: no ratio


def test_per_item_quantile_equals_grid_quantile():
    rng = np.random.default_rng(1)
    err = rng.normal(size=(52, 5))
    cum = np.abs(rng.normal(size=5)) * 10
    for t in (0.5, 0.85, 0.99):
        assert np.allclose(V.pool_quantile_per_item(cum, err, np.full(5, t)), V.pool_quantiles(cum, err, [t])[0])


def test_system_levels_tau_items_row():
    h = V.History(_history())
    fc = _forecasts(h, 60)
    F = V.forecast_tensor(fc, h.items, h.weeks, 2)
    S, _ = V.system_levels(F, h.Y, 120, 20, 2, [0.9], 52, np.full(len(h.items), 0.9))
    assert np.allclose(S[0], S[1], equal_nan=True)


def test_history_parsing_and_money_modes():
    h = V.History(_history())
    assert len(h.items) == 6 and h.has_pack and (h.pack == 6).all()
    m = h.money(110, 10, V.assumptions({"cost_markup": 1.5}))
    assert m["mode"] == "full" and np.allclose(m["P"][0], 10.0) and np.allclose(m["C"][0], 10 / 1.5)
    assert h.money(110, 10, V.assumptions({}))["mode"] == "none"          # no cost is ever invented
    h2 = V.History(_history(money=False))
    m2 = h2.money(110, 10, V.assumptions({"cost_markup": 1.5}))
    assert m2["mode"] == "none" and "money figures are not shown" in m2["source"]["note"]


def test_assumption_validation():
    with pytest.raises(ValueError):
        V.assumptions({"review_weeks": 2})
    with pytest.raises(ValueError):
        V.assumptions({"bogus": 1})
    a = V.assumptions({"service": {"mode": "target_fill"}})
    assert a["service"]["target_fill"] == 0.95 and a["pool"] == 52


def test_report_with_money_cost_based():
    h = V.History(_history())
    fc = _forecasts(h, 60)
    doc = V.report(h, fc, _issued(h), {"cost_markup": 1.5, "window_weeks": 26}, unit="bottles")
    assert doc["money"]["mode"] == "full"
    ev = doc["windows"]["evaluation"]
    assert ev["weeks"] == 26 and ev["items"] == 6
    assert doc["windows"]["selection"]["weeks"] == 26
    assert set(doc["results"]) == {"system", "spreadsheet", "fixed", "oracle"}
    assert doc["results"]["system"]["setting"] == "per item"
    assert doc["service"]["mode"] == "cost_based"
    # tau ~ 0.9905 > 51/52: every item is above the ceiling of a 52-error pool (the warm-up pool is shorter still)
    assert doc["service"]["items_requested_above_pool_ceiling"] == 6
    assert doc["results"]["oracle"]["fill_rate"] == pytest.approx(1.0)
    for r in doc["proposals"]:
        assert r["quantity"] % r["case_size"] == 0 and r["cases"] * r["case_size"] == r["quantity"]
        assert r["reason"].endswith(".") and "next 2 weeks" in r["reason"]
        assert 0 <= r["risk"]["chance_short"] <= 1
    assert doc["proposals_info"]["order_week"] == str((h.weeks[-1] + pd.Timedelta(days=7)).date())
    assert len(doc["cycle_log"]) == 26
    tiles = V.reasons(doc, {})
    assert [t["key"] for t in tiles] == [k for k, _ in V.REASONS]
    st = {t["key"]: t["state"] for t in tiles}
    assert st["stock_money"] == "measured" and st["connection"] == "not measured yet" and st["no_data_team"] == "not measured yet"
    assert "item,vendor" in V.proposals_csv(doc) and "spreadsheet" in V.summary_csv(doc)


def test_report_deterministic():
    h = V.History(_history())
    fc = _forecasts(h, 60)
    a = V.report(h, fc, _issued(h), {"cost_markup": 1.5, "window_weeks": 26})
    b = V.report(h, fc, _issued(h), {"cost_markup": 1.5, "window_weeks": 26})
    assert a == b


def test_report_without_money_is_honest():
    h = V.History(_history(money=False, pack=False))
    doc = V.report(h, _forecasts(h, 60), _issued(h), {"window_weeks": 26})
    assert doc["money"]["mode"] == "none"
    assert doc["results"]["system"].get("avg_stock_usd") is None and doc["results"]["system"]["avg_stock_units"] > 0
    assert doc["service"]["mode"] == "fixed_level"            # cost-based needs cost and price
    assert all(r["money"]["order_value"] is None for r in doc["proposals"])
    tiles = {t["key"]: t for t in V.reasons(doc)}
    assert tiles["stock_money"]["state"] == "needs cost data" and tiles["stock_money"]["headline"]["unit"] == "units"
    assert doc["assumptions"]["orders"].startswith("whole units")


def test_target_fill_mode_chooses_smallest_setting():
    h = V.History(_history())
    doc = V.report(h, _forecasts(h, 60), None, {"cost_markup": 1.5, "window_weeks": 26, "service": {"mode": "target_fill", "target_fill": 0.9}})
    sc = pd.DataFrame(doc["selection_curve"])
    for kind in ("fixed", "spreadsheet", "system"):
        c = sc[sc.method == kind]
        ok = c[c.fill_rate_used >= 0.9 - 1e-12].setting
        assert doc["chosen"][kind]["setting"] == (ok.min() if len(ok) else max(c.setting))
    assert doc["results"]["system"]["setting"] == doc["chosen"]["system"]["setting"]
    assert doc["service"]["mode"] == "target_fill" and doc["service"]["level"] == doc["chosen"]["system"]["setting"]
    assert doc["proposals"] == [] and "issue a forecast" in doc["proposals_info"]["note"]


def test_no_future_in_levels():
    """The order level at decision t reads forecasts made at origin t and errors whose window ended by t."""
    h = V.History(_history())
    fc = _forecasts(h, 60)
    F = V.forecast_tensor(fc, h.items, h.weeks, 2)
    S1, _ = V.system_levels(F, h.Y, 120, 10, 2, [0.9])
    Y2 = h.Y.copy()
    Y2[:, 131:] = 10_000.0                                  # change everything after the last decision week (129)
    S2, _ = V.system_levels(F, Y2, 120, 10, 2, [0.9])
    assert np.allclose(S1, S2, equal_nan=True)


def test_iowa_case_uses_the_product_functions():
    """The Iowa case imports the product module; its protocol constants are passed in, not copied."""
    from forecast_worker.experiments import iowa_ops as O
    for name in ("simulate_weeks", "costs", "case_round", "choose", "spreadsheet", "fixed_rule", "pool_quantiles", "lowest_cost"):
        assert getattr(O, name) is getattr(V, name)
    Y = np.random.default_rng(0).poisson(3, size=(4, 130)).astype(float)
    assert (O.eligible(Y, 120) == V.eligible(Y, 120, 104, 0.80, 8)).all()


def test_value_job_from_a_mapped_file(tmp_path):
    """The job reads the file as uploaded through the confirmed mapping, picks the chosen model's forecasts, writes
    the report, CSVs and a PDF."""
    import json
    from forecast_worker import value_job as J
    raw = _history()
    h = V.History(raw)
    f = pd.DataFrame({"Artikel": raw["item"], "Datum": raw.week.dt.strftime("%d.%m.%Y"), "Flaschen": raw.quantity,
                      "dollars": raw.revenue, "pack": raw.case_size, "vendor": raw.vendor})
    data, out = tmp_path / "in", tmp_path / "out"
    data.mkdir(), out.mkdir()
    f.to_csv(data / "lager.csv", index=False)
    fc = _forecasts(h, 60).rename(columns={"item": "unique_id"})
    fc["split"], fc["model"], fc["demand_class"] = "tail", "ets", "smooth"
    other = fc.assign(model="naive", yhat=fc.yhat * 3)                      # a model that was not chosen
    pd.concat([fc, other]).to_csv(data / "evaluation_forecasts.csv", index=False)
    (data / "evaluation_report.json").write_text(json.dumps({"selection": {"selected_by_segment": {"smooth": "ets"}}}))
    iss = _issued(h).rename(columns={"item": "unique_id", "yhat": "forecast"})
    iss.to_csv(data / "issued_forecast.csv", index=False)
    answers = {"columns": {"date": "Datum", "date_order": "dmy", "series": ["Artikel"], "lag_days": 0},
               "quantity_columns": {"Flaschen": "target"}, "frequency": "weekly"}
    res = J.run(data, out, {"answers": answers, "assumptions": {"cost_markup": 1.5, "window_weeks": 26}, "unit": "bottles"})
    assert res["outputs"] == ["value_report.json", "value_proposals.csv", "value_summary.csv", "value_report.pdf"]
    doc = json.loads((out / "value_report.json").read_text())
    assert doc["input"]["value_columns"] == {"revenue": "dollars", "case_size": "pack", "vendor": "vendor"}
    assert doc["input"]["value_columns_source"] == "suggested by column name"
    ref = V.report(h, _forecasts(h, 60), _issued(h), {"cost_markup": 1.5, "window_weeks": 26}, unit="bottles")
    assert doc["results"] == json.loads(json.dumps(ref["results"]))        # the naive model was left out
    pdf = (out / "value_report.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF") and b"The eight reasons" in pdf
    with pytest.raises(SystemExit):
        J.run(data, out, {"answers": {**answers, "frequency": "daily"}})


def test_value_job_shows_the_outside_factors_record_and_is_unchanged_without_it(tmp_path):
    """D10: the approved evaluation's outside_factors.json, staged with the inputs, is copied into the report and the PDF
    gets its section; without it the report is the same bytes as before."""
    import json
    from forecast_worker import value_job as J
    from forecast_worker.scale import factors as X
    raw = _history()
    h = V.History(raw)
    data, a, b = tmp_path / "in", tmp_path / "a", tmp_path / "b"
    for d in (data, a, b):
        d.mkdir()
    raw.assign(week=raw.week.dt.strftime("%Y-%m-%d")).rename(columns={"item": "series_id", "week": "week_start"}).to_csv(data / "sales.csv", index=False)
    _forecasts(h, 60).rename(columns={"item": "unique_id"}).to_csv(data / "evaluation_forecasts.csv", index=False)
    _issued(h).rename(columns={"item": "unique_id", "yhat": "forecast"}).to_csv(data / "issued_forecast.csv", index=False)
    p = {"assumptions": {"cost_markup": 1.5, "window_weeks": 26}, "unit": "bottles"}
    J.run(data, a, p)
    rec = {"schema": X.SCHEMA, "status": "done", "origins": ["2025-01-06"], "horizons": [1, 2], "points": 10, "used": [],
           "seconds": {"total": 3.0}, "settings": {"country": "US"}, "sentences": X.SENTENCES,
           "groups": [{"id": "W1", "name": X.CAL_NAME, "verdict": X.NOT_USED, "error_with": 0.5, "error_without": 0.49,
                       "controls": {"H+W1~shift26": 0.51}, "origins": 1, "points": 10},
                      {"id": "W2", "name": "weather", "verdict": X.NO_DATA, "error_with": None, "error_without": None,
                       "controls": {}, "origins": 0, "points": 0}]}
    (data / "outside_factors.json").write_text(json.dumps(rec))
    J.run(data, b, p)
    da, db = json.loads((a / "value_report.json").read_text()), json.loads((b / "value_report.json").read_text())
    assert "outside_factors" not in da and db.pop("outside_factors") == rec and da == db
    pdf = (b / "value_report.pdf").read_bytes()
    assert b"Outside factors" in pdf and b"tested, not used" in pdf and b"no data" in pdf and b"little power" in pdf
    assert b"Outside factors" not in (a / "value_report.pdf").read_bytes()
    # (the check of the decision-paper factor line is omitted: that module is not in this repository)


def test_value_pdf_shows_the_price_row_and_the_monthly_block(tmp_path):
    """D12 point 3: the price group is one more row of the outside-factors table and the monthly test its own block."""
    import json
    from forecast_worker import value_job as J
    from forecast_worker.scale import factors as X
    from forecast_worker.scale import leading_test as LT
    raw = _history()
    h = V.History(raw)
    data, b = tmp_path / "in", tmp_path / "b"
    data.mkdir(); b.mkdir()
    raw.assign(week=raw.week.dt.strftime("%Y-%m-%d")).rename(columns={"item": "series_id", "week": "week_start"}).to_csv(data / "sales.csv", index=False)
    _forecasts(h, 60).rename(columns={"item": "unique_id"}).to_csv(data / "evaluation_forecasts.csv", index=False)
    _issued(h).rename(columns={"item": "unique_id", "yhat": "forecast"}).to_csv(data / "issued_forecast.csv", index=False)
    rec = {"schema": X.SCHEMA, "status": "done", "origins": ["2025-01-06"], "horizons": [1, 2], "points": 10, "used": ["P"],
           "seconds": {"total": 3.0}, "settings": {"country": "US"}, "sentences": X.SENTENCES,
           "groups": [{"id": "P", "name": X.PRICE_NAME, "verdict": X.USED, "error_with": 0.48, "error_without": 0.5,
                       "controls": {"H+W1+P~perm1": 0.52, "H+W1+P~perm2": 0.51}, "origins": 1, "points": 10}],
           "monthly": {"status": "done", "tables": ["W3"], "horizons": [1, 3, 6], "targets": 12, "placebo_seeds": [1, 2, 3],
                       "seconds": 4.0, "sentence": LT.SENTENCE,
                       "series": [{"series": "all", "verdict": LT.NONE, "error_with": 1.1, "error_without": 1.0,
                                   "placebos": {"placebo1": 1.05}, "months": 69, "indicators_kept": {}}]}}
    (data / "outside_factors.json").write_text(json.dumps(rec))
    J.run(data, b, {"assumptions": {"cost_markup": 1.5, "window_weeks": 26}, "unit": "bottles"})
    pdf = (b / "value_report.pdf").read_bytes()
    assert b"Own price" in pdf and b"Monthly leading indicators" in pdf and b"tested, none found" in pdf and b"changes no forecast" in pdf

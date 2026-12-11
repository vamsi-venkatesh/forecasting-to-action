"""The value report's settings and its eight-reason tiles, without numpy (the engine imports this module; the
worker's numbers are in forecast_worker/value.py)."""
from __future__ import annotations

DEFAULTS = {
    "lead_weeks": 1,              # an order placed at the end of week t arrives at the start of week t + lead + 1
    "review_weeks": 1,            # weekly review (the only review period this version simulates)
    "hold_rate": 0.25,            # holding cost per year as a share of unit cost
    "price_weeks": 8,             # price = revenue / quantity over the item's last 8 weeks with sales
    "cost_markup": None,          # cost = price / markup when the file has no cost column; None: not derived
    "pool": 52,                   # past out-of-sample errors per item for the system's order level
    "eligibility": {"weeks": 104, "share": 0.80, "recent": 8},
    "service": {"mode": "cost_based", "target_fill": 0.95, "fixed_level": None},
    "window_weeks": 52,
    "grids": {"fixed": [round(2.0 + 0.25 * i, 2) for i in range(25)],
              "spreadsheet": [round(0.25 * i, 2) for i in range(21)],
              "system": [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 0.995, 0.999]},
}



def assumptions(given: dict | None) -> dict:
    a = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()}
    for k, v in (given or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown assumption {k}")
        a[k] = {**a[k], **v} if isinstance(a[k], dict) and isinstance(v, dict) else v
    if int(a["review_weeks"]) != 1:
        raise ValueError("this version simulates a weekly review only (review_weeks 1)")
    if not 0 <= int(a["lead_weeks"]) <= 8:
        raise ValueError("lead time must be 0 to 8 weeks")
    if not 0 < float(a["hold_rate"]) < 5:
        raise ValueError("holding rate must be above 0 and below 5 per year")
    if a["service"]["mode"] not in ("cost_based", "target_fill", "fixed_level"):
        raise ValueError("service mode must be cost_based, target_fill or fixed_level")
    if not 4 <= int(a["pool"]) <= 260:
        raise ValueError("the error pool must hold 4 to 260 past errors")
    return a



# ------------------------------------------------------------------------------------------------ the eight reasons
REASONS = [
    ("stock_money", "Less money tied up in stock"), ("lost_sales", "Fewer lost sales"),
    ("spreadsheet", "A replacement for spreadsheets"), ("no_data_team", "No data team needed"),
    ("connection", "A connection to the business system"), ("decision", "A decision, not only a number"),
    ("accountability", "Accountability"), ("keeps_running", "A service that keeps running"),
]


def _pct(a, b):
    return None if a is None or b in (None, 0) else (a - b) / b * 100.0


def reasons(doc: dict, records: dict | None = None) -> list[dict]:
    """One tile per reason: headline, evidence state (measured / not measured yet / needs cost data), period, and
    whether the number is measured or assumed. `records` are the engine's own counts (jobs, exports, approvals)."""
    rec = records or {}
    ev = (doc.get("windows") or {}).get("evaluation") or {}
    period = f"{ev.get('from')} to {ev.get('to')}" if ev else None
    res = doc.get("results") or {}
    sysr, spr, fxr = res.get("system") or {}, res.get("spreadsheet") or {}, res.get("fixed") or {}
    money = (doc.get("money") or {}).get("mode")
    out = []
    for key, title in REASONS:
        t = {"key": key, "title": title, "period": period, "state": "measured", "basis": "simulated on your own demand"}
        if key == "stock_money":
            if money in ("full", "cost_only"):
                t["headline"] = {"system": sysr.get("avg_stock_usd"), "spreadsheet": spr.get("avg_stock_usd"), "fixed": fxr.get("avg_stock_usd"),
                                 "vs_spreadsheet_pct": _pct(sysr.get("avg_stock_usd"), spr.get("avg_stock_usd")),
                                 "vs_fixed_pct": _pct(sysr.get("avg_stock_usd"), fxr.get("avg_stock_usd")), "unit": "money"}
            else:
                t.update(state="needs cost data", headline={"system": sysr.get("avg_stock_units"), "spreadsheet": spr.get("avg_stock_units"),
                                                            "fixed": fxr.get("avg_stock_units"), "unit": "units"})
        elif key == "lost_sales":
            t["headline"] = {"system": sysr.get("units_lost"), "spreadsheet": spr.get("units_lost"), "fixed": fxr.get("units_lost"),
                             "system_money": sysr.get("lost_margin"), "spreadsheet_money": spr.get("lost_margin"), "fixed_money": fxr.get("lost_margin"),
                             "fill_rate": {"system": sysr.get("fill_rate_used"), "spreadsheet": spr.get("fill_rate_used"), "fixed": fxr.get("fill_rate_used")}}
            if money != "full":
                t["state"] = "measured (units); needs cost data for money"
        elif key == "spreadsheet":
            acc = {(r["method"], r["horizon"]): r for r in doc.get("accuracy") or []}
            s1, p1 = acc.get(("system", 1)) or {}, acc.get(("spreadsheet", 1)) or {}
            t["headline"] = {"wape_system": s1.get("wape"), "wape_spreadsheet": p1.get("wape"),
                             "coverage_system": s1.get("coverage_80"), "coverage_spreadsheet": p1.get("coverage_80"), "weeks_ahead": 1}
            t["basis"] = "out-of-sample forecasts against the file's actuals"
        elif key == "no_data_team":
            st = rec.get("stages") or []
            t["headline"] = {"stages": st, "seconds": sum(x.get("seconds") or 0 for x in st) if st else None,
                             "hand_written_code": 0 if st else None}
            t["basis"] = "the product's own job records"
            if not st:
                t["state"] = "not measured yet"
        elif key == "connection":
            ex = rec.get("exports") or {}
            t["headline"] = ex
            t["basis"] = "the product's export records, read back from the business system"
            if not ex.get("verified"):
                t["state"] = "not measured yet"
        elif key == "decision":
            pi = doc.get("proposals_info") or {}
            t["headline"] = {"proposals": pi.get("proposals"), "units": pi.get("units"), "value": pi.get("value"),
                             "order_week": pi.get("order_week")}
            t["basis"] = "computed from the issued forecast and the item's own past errors"
            t["period"] = pi.get("order_week")
            if pi.get("proposals") is None:
                t["state"] = "not measured yet"
        elif key == "accountability":
            ap = rec.get("approvals") or {}
            t["headline"] = ap
            t["basis"] = "the product's approval and audit records"
            if not ap.get("approved"):
                t["state"] = "not measured yet"
        elif key == "keeps_running":
            cs = doc.get("cycle_summary") or {}
            t["headline"] = {**cs, "jobs_succeeded": rec.get("jobs_succeeded"), "jobs_failed": rec.get("jobs_failed")}
            t["basis"] = "weekly cycles replayed on the file's history (monitor checks and alerts) plus the job record"
        out.append(t)
    return out

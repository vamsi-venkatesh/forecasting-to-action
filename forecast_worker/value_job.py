"""The `value` job: the value report for one project (forecast_worker/value.py), run by the engine's job runner.

Inputs (staged by the engine): the project's data file(s) as uploaded, the current evaluation's
evaluation_forecasts.csv (+ evaluation_report.json / selection_frozen.json to pick the chosen model) and, when a
forecast was issued, its issued_forecast.csv; optionally inventory.csv (series_id, on_hand) for the order position.
Params: answers (the confirmed column mapping, from the Data tab), value_columns (which columns hold revenue, unit
cost, unit price, case size, vendor, category; suggested by name when not given and recorded as suggested),
assumptions (forecast_worker.value.DEFAULTS), eval_start / select_start (optional Mondays), unit.

Outputs: value_report.json (report + the eight reasons' worker parts), value_proposals.csv, value_summary.csv,
value_report.pdf. Weekly data only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import value as V

ROLE_HINTS = {"revenue": ("revenue", "dollars", "sales_value", "sales_amount", "umsatz", "amount", "value"),
              "unit_cost": ("unit_cost", "cost", "bottle_cost", "einkaufspreis"),
              "unit_price": ("unit_price", "price", "retail", "verkaufspreis"),
              "case_size": ("case_size", "pack", "case", "pack_size", "gebinde"),
              "vendor": ("vendor", "supplier", "vendor_number", "lieferant"),
              "category": ("category", "category_code", "group", "warengruppe")}
DATA_SKIP = {"evaluation_forecasts.csv", "issued_forecast.csv", "inventory.csv", "receipts.csv", "rules.csv"}


def suggest_roles(cols: list[str], taken: set[str]) -> dict:
    low = {c.lower().strip(): c for c in cols if c not in taken}
    out = {}
    for role, hints in ROLE_HINTS.items():
        for h in hints:
            if h in low and low[h] not in out.values():
                out[role] = low[h]
                break
    return out


def _data_files(data: Path) -> list[Path]:
    """The project's data files: one file, or (D5.4, the weekly cycle) the first file and the weeks uploaded after it,
    all with the same columns. Computed forecasts (evaluation, issued, a cycle's earlier issues) are not data."""
    files = sorted(p for p in data.glob("*.csv") if p.name not in DATA_SKIP
                   and not p.name.startswith(("archived_", "indicator", "cycle_issued_")))
    if not files:
        raise SystemExit("the value report needs the project's data file")
    return files


def load_history(path: Path | list[Path], answers: dict, roles: dict | None) -> tuple[V.History, dict]:
    """The data file(s) as a weekly item table, from the confirmed mapping (or the standard column names). Several files
    (a first file and the weeks uploaded after it) must have the same columns; they are read as one table."""
    from .mapping import parse_date
    paths = path if isinstance(path, list) else [path]
    raws = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    if any(list(r.columns) != list(raws[0].columns) for r in raws[1:]):
        raise SystemExit("the value report reads several data files only when they have the same columns: "
                         + "; ".join(f"{p.name}: {', '.join(r.columns)}" for p, r in zip(paths, raws)))
    raw = raws[0] if len(raws) == 1 else pd.concat(raws, ignore_index=True)
    del raws
    cols = list(raw.columns)
    m = (answers or {}).get("columns") or {}
    if m:
        date_col, order, series = m.get("date"), m.get("date_order") or "iso", list(m.get("series") or [])
        qcol = next(iter((answers.get("quantity_columns") or {})), None)
        freq = answers.get("frequency") or "weekly"
    else:
        date_col = next((c for c in ("week_start", "period_start", "date", "week") if c in cols), None)
        order, series = "iso", [c for c in ("series_id", "item", "item_no", "sku") if c in cols][:1]
        qcol = next((c for c in ("quantity", "qty", "units", "y") if c in cols), None)
        freq = "weekly"
    if freq != "weekly":
        raise SystemExit("the value report simulates weekly ordering: confirm the data as weekly")
    if not date_col or not qcol or date_col not in cols or qcol not in cols:
        raise SystemExit("the value report needs a confirmed date column and quantity column (Data tab)")
    taken = {date_col, qcol, *series, m.get("available_at") or ""}
    given = {k: v for k, v in (roles or {}).items() if v}
    bad = [v for v in given.values() if v not in cols]
    if bad or set(given) - set(ROLE_HINTS):
        raise SystemExit(f"value columns name columns this file does not have: {', '.join(bad) or sorted(set(given) - set(ROLE_HINTS))}")
    used = given or suggest_roles(cols, taken)
    dates = {v: parse_date(v, order) for v in raw[date_col].unique()}
    d = pd.to_datetime(raw[date_col].map(dates))
    frame = pd.DataFrame({"item": raw[series].agg("|".join, axis=1) if series else "all",
                          "week": d - pd.to_timedelta(d.dt.weekday, unit="D"),
                          "quantity": pd.to_numeric(raw[qcol], errors="coerce")})
    for role, c in used.items():
        frame[role] = raw[c] if role in ("vendor", "category") else pd.to_numeric(raw[c], errors="coerce")
    bad_rows = int(frame.week.isna().sum() + frame.quantity.isna().sum())
    frame = frame.dropna(subset=["week", "quantity"])
    info = {"file": paths[0].name if len(paths) == 1 else [p.name for p in paths], "rows": int(len(raw)), "rows_unread": bad_rows, "date": date_col, "quantity": qcol,
            "series": series or "one series", "value_columns": used, "value_columns_source": "confirmed" if given else "suggested by column name"}
    return V.History(frame), info


def load_forecasts(data: Path) -> pd.DataFrame:
    """The chosen model's out-of-sample forecasts as item, origin, horizon, yhat, lo_80, hi_80."""
    p = data / "evaluation_forecasts.csv"
    if not p.exists():
        raise SystemExit("evaluate the forecast first: the value report needs out-of-sample forecasts")
    fc = pd.read_csv(p, dtype={"unique_id": str})
    rep = json.loads((data / "evaluation_report.json").read_text()) if (data / "evaluation_report.json").exists() else {}
    seg = (rep.get("selection") or {}).get("selected_by_segment")
    if seg and "demand_class" in fc:
        fc = fc[fc.model.to_numpy() == fc.demand_class.map(seg).to_numpy()]
    else:
        sel = (rep.get("selection") or {}).get("selected")
        if not sel and (data / "selection_frozen.json").exists():
            sel = json.loads((data / "selection_frozen.json").read_text()).get("model") or json.loads((data / "selection_frozen.json").read_text()).get("selected")
        if sel:
            fc = fc[fc.model == sel]
    lo = "lo_80" if "lo_80" in fc else "lo"
    hi = "hi_80" if "hi_80" in fc else "hi"
    out = pd.DataFrame({"item": fc.unique_id.astype(str), "origin": pd.to_datetime(fc.origin), "horizon": fc.horizon.astype(int),
                        "yhat": fc.yhat, "lo_80": fc.get(lo), "hi_80": fc.get(hi)})
    # one forecast per (item, origin, horizon): the latest split wins (tail/holdout after backtest)
    return out.drop_duplicates(["item", "origin", "horizon"], keep="last")


def issued_as_forecasts(data: Path) -> pd.DataFrame:
    """D5.4: the issued forecasts of the weekly cycle as out-of-sample forecasts (item, origin, horizon, yhat, lo_80,
    hi_80): the earlier issues (cycle_issued_*.csv, staged by the engine) and this cycle's issued_forecast.csv. Each was
    made at its origin from the data up to that week only, so it is a forecast of later weeks, not a fit."""
    parts = []
    for p in sorted(data.glob("cycle_issued_*.csv")) + ([data / "issued_forecast.csv"] if (data / "issued_forecast.csv").exists() else []):
        f = pd.read_csv(p, dtype={"unique_id": str, "series_id": str})
        item = f["series_id"] if "series_id" in f else f["unique_id"]
        yhat = f["yhat"] if "yhat" in f else f["forecast"]
        org = f["origin_week"] if "origin_week" in f else f["origin"]
        parts.append(pd.DataFrame({"item": item.astype(str), "origin": pd.to_datetime(org), "horizon": f.horizon.astype(int),
                                   "yhat": yhat, "lo_80": f.get("lo_80", f.get("lo")), "hi_80": f.get("hi_80", f.get("hi")),
                                   **_guard_cols(f)})[f.horizon > 0])
    if not parts:
        return pd.DataFrame(columns=["item", "origin", "horizon", "yhat", "lo_80", "hi_80"])
    return pd.concat(parts, ignore_index=True).drop_duplicates(["item", "origin", "horizon"], keep="last")


def load_issued(data: Path) -> pd.DataFrame | None:
    p = data / "issued_forecast.csv"
    if not p.exists():
        return None
    f = pd.read_csv(p, dtype={"unique_id": str, "series_id": str})
    item = f["series_id"] if "series_id" in f else f["unique_id"]
    yhat = f["yhat"] if "yhat" in f else f["forecast"]
    org = f["origin_week"] if "origin_week" in f else f["origin"]
    return pd.DataFrame({"item": item.astype(str), "origin": pd.to_datetime(org), "horizon": f.horizon.astype(int), "yhat": yhat,
                         **_guard_cols(f)})[f.horizon > 0]


def _guard_cols(f: pd.DataFrame) -> dict:
    """D6: a guarded issue's columns (guard, model_forecast, last_sale_week), carried so the value report keeps them."""
    return {c: (f[c].fillna("").astype(str) if c == "guard" else f[c]) for c in ("guard", "model_forecast", "last_sale_week") if c in f}


def run(data: Path, out: Path, params: dict) -> dict:
    from .value_pdf import render
    hist, info = load_history(_data_files(data), params.get("answers") or {}, params.get("value_columns"))
    fc = load_forecasts(data)
    cycle_week = params.get("cycle_week")
    if cycle_week:                     # D5.4: a weekly cycle: the window runs to the new week on the issued forecasts
        fc = pd.concat([fc, issued_as_forecasts(data)], ignore_index=True).drop_duplicates(["item", "origin", "horizon"], keep="last")
    issued = load_issued(data)
    if cycle_week and (issued is None or not len(issued) or str(issued.origin.max().date()) != cycle_week):
        raise SystemExit(f"the cycle week {cycle_week} has no forecast to decide on: issue the forecast from that week's data first")
    stock = None
    if (data / "inventory.csv").exists():
        inv = pd.read_csv(data / "inventory.csv", dtype={"series_id": str})
        if {"series_id", "on_hand"} <= set(inv.columns):
            if "snapshot_time" in inv:
                inv = inv.sort_values("snapshot_time")
            stock = inv.drop_duplicates("series_id", keep="last").set_index("series_id").on_hand.astype(float).to_dict()
    from . import guards as G
    doc = V.report(hist, fc, issued, params.get("assumptions") or {}, params.get("eval_start"), params.get("select_start"),
                   params.get("unit") or "units", stock, eval_end=cycle_week, guards=G.settings(params.get("guards")))
    doc["input"] = info
    if cycle_week:
        row = (doc.get("cycle_log") or [{}])[-1]
        if row.get("cycle_week") != cycle_week:
            raise SystemExit(f"the cycle week {cycle_week} has no forecast to decide on: the window ends on {row.get('cycle_week')}")
        doc["cycle"] = {"week": cycle_week, "checks": row, "proposals_info": doc.get("proposals_info"),
                        **({"guards": doc["guards"]["last_week"]} if doc.get("guards") else {}),
                        "note": "one weekly cycle run by the product: the checks of the new week and the proposals for the "
                                "week after it, from the approved model's issued forecast"}
    doc["issued_forecast"] = None if issued is None else {"origin": str(issued.origin.max().date()), "rows": int(len(issued))}
    if (data / "outside_factors.json").exists():     # D10: the approved evaluation's outside-factors record, shown as it is
        doc["outside_factors"] = json.loads((data / "outside_factors.json").read_text())
    doc["reasons_worker"] = V.reasons(doc, {})
    (out / "value_report.json").write_text(json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n")
    (out / "value_proposals.csv").write_text(V.proposals_csv(doc))
    (out / "value_summary.csv").write_text(V.summary_csv(doc))
    (out / "value_report.pdf").write_bytes(render(doc, doc["reasons_worker"], params.get("title") or "Value report"))
    ev = doc["windows"]["evaluation"]
    return {"outputs": ["value_report.json", "value_proposals.csv", "value_summary.csv", "value_report.pdf"],
            "summary": {"engine": V.VERSION, "evaluation_from": ev["from"], "evaluation_to": ev["to"], "items": ev["items"],
                        "money": doc["money"]["mode"], "proposals": (doc["proposals_info"] or {}).get("proposals"),
                        "service_mode": doc["service"]["mode"]}}

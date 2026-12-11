"""Business planning from immutable inputs. No model calls and no external writes.

Forecasts must already have been issued by an approved model. This module reconciles them,
compares budgets, records assumption scenarios, and writes an evidence-linked management paper.
"""
from __future__ import annotations

import hashlib
import html
import json
from decimal import Decimal
from pathlib import Path

import pandas as pd


def _read(data: Path, name: str) -> pd.DataFrame:
    p = data / name
    return pd.read_csv(p, dtype={"series_id": str}) if p.exists() else pd.DataFrame()


def _number(v):
    return None if pd.isna(v) else round(float(v), 6)


def hierarchy_map(mapping: pd.DataFrame, series: set[str]) -> tuple[dict, dict]:
    """A tree, not an arbitrary join: one parent per node and no cycles or unknown leaves."""
    if mapping.empty:
        return {s: "Total" for s in series}, {"Total": "company", **{s: "series" for s in series}}
    if not {"node", "parent"} <= set(mapping):
        raise SystemExit("hierarchy.csv needs node,parent (and optional level)")
    parents, levels = {}, {"Total": "company"}
    for r in mapping.fillna("").to_dict("records"):
        node, parent = str(r["node"]).strip(), str(r["parent"]).strip()
        if not node or not parent or node == "Total":
            raise SystemExit("every hierarchy node needs a parent; Total is the root")
        if node in parents:
            raise SystemExit(f"duplicate hierarchy node: {node}; one parent per node is required")
        parents[node], levels[node] = parent, str(r.get("level") or "group")
    unknown = series - set(parents)
    if unknown:
        raise SystemExit(f"hierarchy misses series: {', '.join(sorted(unknown))}")
    for node in list(parents):
        seen, cur = set(), node
        while cur != "Total":
            if cur in seen:
                raise SystemExit("hierarchy contains a cycle")
            if cur not in parents:
                raise SystemExit(f"hierarchy parent {cur!r} has no path to Total")
            seen.add(cur)
            cur = parents[cur]
    # A data series cannot also be an aggregate: that would count it twice.
    if series & set(parents.values()):
        raise SystemExit("a data series is also a hierarchy parent; upload leaf-level observations only")
    leaves = set(parents) - set(parents.values())
    if leaves - series:
        raise SystemExit("hierarchy contains leaves with no history")
    return parents, levels


def ancestors(series: str, parents: dict) -> list[str]:
    result = [series]
    while result[-1] != "Total":
        result.append(parents[result[-1]])
    return result


def budget_gaps(agg: pd.DataFrame, unit, limit: int = 3) -> list[dict]:
    """Bounded, node-specific budget proposals. Each month is judged on its own qualified range:
    'firm' = below budget even at the top of the range; ranges are never added across months."""
    out = []
    for node, g in agg[agg["forecast"].notna() & agg["budget"].notna()].groupby("node"):
        gap = float((g["forecast"] - g["budget"]).sum())
        if gap >= 0 or float(g["budget"].sum()) <= 0 or abs(gap) / float(g["budget"].sum()) < .02:
            continue
        ranged = g[g["hi"].notna() & g["range_scope"].isin(["node", "pooled leaf"])]
        firm = ranged[ranged["hi"] < ranged["budget"]]
        possible = g[(g["forecast"] < g["budget"]) & ~g.index.isin(firm.index)]
        worst = (firm if len(firm) else g).assign(d=lambda x: x["budget"] - x["forecast"]).sort_values("d").iloc[-1]
        if len(ranged):
            certainty = f"In {len(firm)} of {len(g)} months even the top of the qualified 80% range stays below budget; {len(possible)} more months are below budget at the central forecast only."
        else:
            certainty = "No qualified range for this level, so this rests on the central forecast only."
        out.append({"kind": "sales_focus", "node": str(node), "title": f"Close the budget gap in {node}",
                    "reason": f"{node}: central forecast {abs(gap):,.0f} {unit} below budget over {len(g)} months ({abs(gap) / float(g['budget'].sum()) * 100:.1f}%). {certainty} Largest month {worst['period']}: forecast {worst['forecast']:,.0f} vs budget {worst['budget']:,.0f}.",
                    "status": "proposed", "write": "none", "evidence": "budget.csv + issued_forecast.csv + issued_ranges.csv (qualified scopes only)",
                    "bounds": {"central_gap": round(gap, 2), "months": int(len(g)), "firm_months": int(len(firm)), "possible_months": int(len(possible)),
                               "range_qualified_months": int(len(ranged)), "largest_month": str(worst["period"])}, "_rank": gap})
    out.sort(key=lambda d: d.pop("_rank"))
    return out[:limit]


def capacity_bounds(short: list[dict], agg: pd.DataFrame, volume: float) -> dict:
    """How firm each capacity overload is: 'firm' when even the bottom of the series' qualified range exceeds capacity.
    Returns (bounds, a sentence for the proposal)."""
    ranges = {(str(r.node), str(r.period)): r for r in agg.itertuples() if pd.notna(r.lo) and r.range_scope in ("node", "pooled leaf")}
    firm = [r for r in short if (str(r["series_id"]), str(r["period"])) in ranges and ranges[(str(r["series_id"]), str(r["period"]))].lo * (1 + volume / 100) > r["capacity"]]
    worst = max(short, key=lambda r: r["shortfall"])
    checked = sum((str(r["series_id"]), str(r["period"])) in ranges for r in short)
    bounds = {"overloaded_periods": len(short), "firm_periods": len(firm), "range_checked_periods": checked,
              "largest": {"series": str(worst["series_id"]), "period": str(worst["period"]), "shortfall": round(float(worst["shortfall"]), 2)}}
    detail = (f"{len(firm)} of {checked} range-checked periods exceed capacity even at the bottom of the qualified 80% range." if checked
              else "No qualified range covers these periods, so this rests on the central forecast only.")
    return bounds, detail + f" Largest: {worst['series_id']} {worst['period']}, {worst['shortfall']:,.0f} over."


def build(data: Path, params: dict) -> dict:
    from .drivers import discover
    from .monitoring import monitor, interval_evidence
    from .capacity import compare
    from .exposure import compare as compare_exposure
    histories = []
    for p in sorted(data.glob("sales_*.csv")):
        frame = pd.read_csv(p, dtype={"series_id": str})
        target = params.get("target") or "quantity"
        if target not in frame:
            qmap = (params.get("answers") or {}).get("quantity_columns") or {}
            target = next((c for c in frame if c in qmap), "quantity")
        period = "period_start" if "period_start" in frame else "week_start"
        if not {"series_id", period, target} <= set(frame):
            raise SystemExit(f"{p.name}: expected confirmed series, period and numeric target")
        frame = frame.rename(columns={period: "period", target: "actual"})
        frame["actual"] = pd.to_numeric(frame["actual"], errors="raise")
        if not frame["actual"].map(lambda x: pd.notna(x) and abs(x) < 1e18).all():
            raise SystemExit("history has a missing, infinite or out-of-range target")
        histories.append(frame)
    if not histories:
        raise SystemExit("business analysis needs confirmed sales history")
    history = pd.concat(histories).sort_values(["series_id", "period"]).drop_duplicates(["series_id", "period"], keep="last")
    history["period"] = pd.to_datetime(history["period"]).dt.strftime("%Y-%m-%d")
    if "available_at" in history:
        history = history[pd.to_datetime(history["available_at"], utc=True, format="ISO8601") <= pd.Timestamp.now(tz="UTC")]
        if history.empty:
            raise SystemExit("no target actuals are available yet")
    series = set(history["series_id"])
    units = set(history["unit"].dropna().astype(str)) if "unit" in history else set()
    if len(units) > 1:
        raise SystemExit("business targets have mixed units; provide one comparable unit before aggregating")
    unit = str(params.get("unit") or next(iter(units), params.get("currency") or "units"))
    if unit == "target" and not params.get("unit"):
        raise SystemExit("confirm the target unit in the forecasting question before business analysis")
    if params.get("unit") and units and {u.lower() for u in units} != {unit.lower()}:
        raise SystemExit("confirmed target unit differs from history; convert explicitly before analysis")
    target_kind = params.get("target_kind") or ("revenue" if unit.upper() in ("EUR", "USD", "GBP", "INR", "CHF") else "demand")
    if target_kind not in ("revenue", "order_intake", "demand"):
        raise SystemExit("target kind must be revenue, order_intake or demand")
    parents, levels = hierarchy_map(_read(data, "hierarchy.csv"), series)
    forecast = _read(data, "issued_forecast.csv")
    if not forecast.empty:
        forecast = forecast.rename(columns={"target_week": "period", "yhat": "forecast"})
        forecast = forecast[pd.to_numeric(forecast["horizon"]) > 0]
        if params.get("horizon") and int(forecast["horizon"].max()) != params["horizon"]:
            raise SystemExit("the issued forecast horizon differs from the confirmed specification; evaluate, approve and issue again")
        if set(forecast["series_id"]) - series:
            raise SystemExit("issued forecast has series outside the history")
        if forecast.duplicated(["series_id", "period"]).any():
            raise SystemExit("issued forecast contains duplicate targets")
    budget = _read(data, "budget.csv")
    currency = str(params.get("currency") or "EUR").upper()
    if len(currency) != 3 or not currency.isalpha():
        raise SystemExit("currency must be a three-letter code")
    if not budget.empty:
        if not {"series_id", "period", "budget"} <= set(budget):
            raise SystemExit("budget.csv needs series_id,period,budget and optional currency")
        if set(budget["series_id"]) - series or budget.duplicated(["series_id", "period"]).any():
            raise SystemExit("budget must have one row per known leaf series and period")
        if "currency" in budget and set(budget["currency"].str.upper()) != {currency}:
            raise SystemExit("budget currencies differ; convert explicitly before combining")
        budget["budget"] = pd.to_numeric(budget["budget"], errors="raise")
        if not budget["budget"].map(lambda x: pd.notna(x) and abs(x) < 1e18).all():
            raise SystemExit("budget values must be finite")
        budget["period"] = pd.to_datetime(budget["period"]).dt.strftime("%Y-%m-%d")
    rows = history[["series_id", "period", "actual"]].copy()
    for frame, cols in [(forecast, ["forecast", "lo", "hi"]), (budget, ["budget"])]:
        if not frame.empty:
            rows = rows.merge(frame[["series_id", "period", *cols]], how="outer", on=["series_id", "period"], validate="one_to_one")
    for c in ("forecast", "budget", "lo", "hi"):
        if c not in rows:
            rows[c] = float("nan")
    # Each leaf contributes once to each ancestor. Missing values remain missing, never zero.
    expanded = []
    for r in rows.to_dict("records"):
        expanded.extend({**r, "node": n, "leaf": r["series_id"]} for n in ancestors(r["series_id"], parents))
    # lo/hi are never summed (P5a): a sum of children's endpoints is not an aggregate range (thesis: 7.8x too wide)
    agg = pd.DataFrame(expanded).groupby(["node", "period"])[["actual", "forecast", "budget"]].sum(min_count=1).reset_index()
    # A partial aggregate must not masquerade as a complete total.
    counts = pd.DataFrame(expanded).groupby(["node", "period"])[["actual", "forecast", "budget"]].count()
    expected = {n: sum(n in ancestors(s, parents) for s in series) for n in set(agg["node"])}
    for c in ("actual", "forecast", "budget"):
        valid = [counts.loc[(r.node, r.period), c] == expected[r.node] for r in agg.itertuples()]
        agg.loc[~pd.Series(valid).to_numpy(), c] = float("nan")
    # Quantiles of sums are not sums of quantiles. Use the exact issued joint-error calibration instead.
    agg[['lo','hi']]=float('nan')
    range_rows=_read(data,'issued_ranges.csv')
    if not range_rows.empty:
        range_rows['period']=pd.to_datetime(range_rows.period).dt.strftime('%Y-%m-%d')
        if range_rows.duplicated(['node','period']).any():raise SystemExit('duplicate issued node ranges')
        valid_ranges=range_rows[range_rows.validation_scope.isin(['node','pooled leaf'])]
        keep=['node','period','lo','hi','validation_scope']+(['method'] if 'method' in valid_ranges else [])
        agg=agg.drop(columns=['lo','hi']).merge(valid_ranges[keep].rename(columns={'validation_scope':'range_scope','method':'range_method'}),on=['node','period'],how='left',validate='one_to_one')
    if 'range_scope' not in agg:agg['range_scope']='Range not qualified'
    agg['range_scope']=agg['range_scope'].fillna('Range not qualified')
    agg["variance"] = agg["actual"].combine_first(agg["forecast"]) - agg["budget"]
    agg["variance_pct"] = agg["variance"] / agg["budget"].replace(0, float("nan")) * 100
    timeline = agg[agg["node"] == "Total"].sort_values("period")
    future = timeline[timeline["forecast"].notna()]
    forecast_total = float(future["forecast"].sum()) if not future.empty else None
    budget_total = float(future["budget"].sum()) if not future.empty and future["budget"].notna().all() else None
    variance = (forecast_total / budget_total - 1) * 100 if budget_total and forecast_total is not None else None
    manifests = [{"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                 for p in sorted(data.iterdir()) if p.is_file()]
    changes = params.get("assumptions") or {}
    price, volume, capacity = (float(changes.get(k, 0)) for k in ("price_pct", "volume_pct", "capacity_pct"))
    if any(abs(x) > 90 for x in (price, volume, capacity)):
        raise SystemExit("scenario adjustments must be between -90% and +90%")
    if target_kind == "demand" and price:
        raise SystemExit("price changes do not directly multiply unit demand; provide a validated elasticity model first")
    capacity_plan = compare(forecast, _read(data, "capacity.csv"), unit, target_kind, capacity, volume)
    factor = (Decimal(str(1 + price / 100)) * Decimal(str(1 + volume / 100)))
    scenario_total = float(Decimal(str(forecast_total)) * factor) if forecast_total is not None else None
    drivers = discover(history, _read(data, "indicators.csv"), max_lag=6)
    level_rows = []
    for node, group in agg.groupby("node"):
        f = group[group["forecast"].notna()]
        last_actual = group[group["actual"].notna()].tail(max(len(f), 1))
        b = f["budget"].sum() if not f.empty and f["budget"].notna().all() else None
        v = f["forecast"].sum() if not f.empty else None
        level_rows.append({"node": node, "parent": parents.get(node), "level": levels.get(node, "series"),
                           "actual": _number(last_actual["actual"].sum()) if len(last_actual) else None,
                           "forecast": _number(v), "budget": _number(b),
                           "variance_pct": _number((v / b - 1) * 100) if b else None})
    evaluation = json.loads((data / "evaluation_report.json").read_text()) if (data / "evaluation_report.json").exists() else None
    issue_manifest=json.loads((data/'issue_manifest.json').read_text()) if (data/'issue_manifest.json').exists() else {}
    # The immutable issue manifest is authoritative. Identical JSON bytes deduplicate
    # to the evaluation artifact's earlier name, so a second basename is not reliable.
    issued_evidence=issue_manifest.get('intervals') or {}
    uncertainty=issued_evidence if 'by_horizon' in issued_evidence else None
    drivers['forecast_model']=issue_manifest.get('driver_model')
    drivers['used_features']=issue_manifest.get('driver_use',[])
    model = str(forecast["model"].iloc[0]) if not forecast.empty else None
    messages = _read(data, "context_messages.csv")
    news = _read(data, "news.csv")
    references = []
    news_hypotheses=[json.loads(p.read_text()) for p in sorted(data.glob('news_hypothesis_*.json'))]
    if not news.empty:
        if not {"news_id", "title", "url", "published_at", "available_at", "source", "license"} <= set(news):
            raise SystemExit("news.csv needs news_id,title,url,published_at,available_at,source,license")
        now = pd.Timestamp.now(tz="UTC")
        for row in news.fillna("").to_dict("records"):
            from urllib.parse import urlsplit
            if urlsplit(str(row["url"])).scheme != "https":
                raise SystemExit("news source URLs must use HTTPS")
            published, available = pd.to_datetime(row["published_at"], utc=True), pd.to_datetime(row["available_at"], utc=True)
            if published <= now and available <= now:
                row["known_at_issue"] = bool(params.get("forecast_issued_at") and available <= pd.Timestamp(params["forecast_issued_at"]))
                row["effect"] = "unknown; human review required; forecast unchanged"
                references.append(row)
    exposure=compare_exposure(_read(data,'exposure.csv'),currency,target_kind,float((params.get('assumptions') or {}).get('fx_shock_pct',0)))
    decisions = []
    if exposure['status']=='calculated' and any(r['net_foreign'] for r in exposure['rows']):
        decisions.append({'kind':'exposure','title':'Review net currency exposure and treasury policy','reason':'Supplied receivables/payables leave a net foreign-currency exposure. Inspect the explicit FX stress and company treasury policy before considering a hedge; no trade or automatic forecast change is proposed.','status':'proposed','write':'none','evidence':'exposure.csv + saved FX stress assumption; supplied rates and source references'})
    if variance is not None and variance < -5:
        decisions.append({"kind": "sales_focus", "title": "Review the forecast shortfall", "reason": f"Forecast is {abs(variance):.1f}% below budget.", "status": "proposed", "write": "none", "evidence": "budget.csv + issued_forecast.csv"})
    decisions += budget_gaps(agg, unit)
    if capacity_plan["status"] == "calculated":
        short = [r for r in capacity_plan["rows"] if r["shortfall"] and r["shortfall"] > 0]
        if short:
            bounds, detail = capacity_bounds(short, agg, volume)
            decisions.append({"kind":"capacity", "title":"Review the capacity shortfall", "reason":f"{len(short)} series-periods exceed supplied capacity. {detail} Check resource limits before choosing overtime, outsourcing or allocation.", "status":"proposed", "write":"none", "evidence":"capacity.csv + issued_forecast.csv + issued_ranges.csv; exact period shortfalls in capacity analysis", "bounds": bounds})
    if price:
        decisions.append({"kind":"pricing", "title":"Review the price assumption before applying it", "reason":f"Scenario assumes a {price:+.1f}% price change with volume held to its stated assumption; no learned elasticity or margin effect is established.", "status":"proposed", "write":"none", "evidence":"saved scenario assumptions + issued_forecast.csv"})
    if volume:
        decisions.append({"kind":"demand", "title":"Review the volume assumption", "reason":f"Scenario assumes a {volume:+.1f}% volume change. Verify demand and supply evidence before committing resources.", "status":"proposed", "write":"none", "evidence":"saved scenario assumptions + issued_forecast.csv"})
    if not drivers["validated"] and not drivers.get("forecast_model"):
        decisions.append({"kind": "research", "title": "Keep external-driver effects out of the approved forecast", "reason": "No driver passed the independent validation gates.", "status": "advisory", "write": "none", "evidence": "driver analysis"})
    if forecast_total is None:
        decisions.append({"kind": "approval", "title": "Evaluate and approve a model before issuing", "reason": "Business analysis never invents a forecast.", "status": "held", "write": "none", "evidence": "model promotion"})
    notes = ["Bottom-up totals reconcile leaf forecasts; this does not improve leaf accuracy.",
             "Ranges appear only for scopes that passed the separate held-out policy. Aggregate bounds come from joint forecast errors, never a sum of leaf quantiles; no universal future or simultaneous-path guarantee.",
             "Driver results are predictive associations, not proof of causation.",
             "Scenario price/volume effects are explicit assumptions, not learned elasticities. Capacity comparisons require demand-unit inputs and do not optimise resources.",
             "Recommendations are proposals only. No ERP, CRM or other business write occurs."]
    def records(frame):
        return [{k: (_number(v) if k not in ("node", "period", "range_scope", "range_method") else (None if k == "range_method" and pd.isna(v) else str(v))) for k, v in r.items()} for r in frame.to_dict("records")]
    return {"schema_version": 1, "specification_version": params.get("spec_version"), "fixture": bool(params.get("fixture")), "frequency": params.get("frequency", "monthly"),
            "target": params["target_label"] if isinstance(params.get("target_label"), str) and params["target_label"].strip() else {"revenue":"Revenue", "order_intake":"Order intake", "demand":"Demand"}[target_kind], "target_kind": target_kind, "unit": unit, "currency": currency,
            "forecast_horizon": int(forecast["horizon"].max()) if not forecast.empty else None,
            "dataset": {"series": len(series), "rows": len(history), "from": history["period"].min(), "to": history["period"].max()},
            "metrics": {"forecast_total": _number(forecast_total), "budget_total": _number(budget_total), "variance_pct": _number(variance), "model": model},
            "timeline": records(timeline), "levels": level_rows, "series_timeline": records(agg), "drivers": drivers,
            "scenario": {"assumptions": {"price_pct": price, "volume_pct": volume, "capacity_pct": capacity, "fx_shock_pct":float(changes.get("fx_shock_pct",0))}, "base": _number(forecast_total), "total": _number(scenario_total),
                         "delta": _number(scenario_total - forecast_total) if forecast_total is not None else None, "approved_forecast_unchanged": True},
            "monitoring": monitor(history, data), "interval_evidence": interval_evidence(data, model),
            'uncertainty':uncertainty,
            "capacity": capacity_plan, "exposure":exposure, "news_hypotheses":news_hypotheses, "news": references, "decisions": decisions, "sources": manifests, "evaluation": evaluation, "messages": messages.fillna("").to_dict("records"), "limits": notes}


def report_html(doc: dict) -> str:
    esc = lambda x: html.escape("Not available" if x is None else str(x))
    metrics = doc["metrics"]
    def money(n):
        return "Not available" if n is None else f'{doc["currency"] if doc["target_kind"] != "demand" else doc["unit"]} {n:,.2f}'
    findings = [f'Target: {doc["target"]}. Frequency: {doc["frequency"]}.',
                f'History: {doc["dataset"]["from"]} to {doc["dataset"]["to"]}; {doc["dataset"]["series"]} series.',
                f'Issued forecast total: {money(metrics["forecast_total"])}. Budget for matching periods: {money(metrics["budget_total"])}.',
                f'Model: {metrics["model"] or "none approved/issued"}. All forecast numbers come from issued_forecast.csv.',
                f'{len(doc["drivers"]["validated"])} external drivers passed this analysis; predictive association does not prove causation.']
    rows = ''.join('<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in (r['node'],r['level'],money(r['forecast']),money(r['budget']),f"{r['variance_pct']:+.1f}%" if r['variance_pct'] is not None else 'Not available')) + '</tr>' for r in doc['levels'])
    scenario = doc["scenario"]
    planning = '<h2>Saved assumption scenario</h2><p>' + esc(f'Price {scenario["assumptions"].get("price_pct",0):+.1f}%, volume {scenario["assumptions"].get("volume_pct",0):+.1f}%, capacity {scenario["assumptions"].get("capacity_pct",0):+.1f}%. Base: {money(scenario["base"])}. Scenario: {money(scenario["total"])}. Change: {money(scenario["delta"])}. The issued forecast is unchanged.') + '</p>'
    evaluation = doc.get("evaluation") or {}
    if doc.get('news_hypotheses'):
        planning+='<h2>Reviewed company context</h2><p>Qualitative questions only; no established company effect, causal claim or numeric forecast change.</p>'
        for r in doc['news_hypotheses']:
            planning+='<h3>'+esc(r['question'])+'</h3><p>Exposure: '+esc(r['company_exposure'])+'</p><p>Evidence still needed: '+esc(r['uncertainty'])+'</p><p>Source: <a href="'+esc(r['source']['url'])+'">'+esc(r['source']['title'])+'</a> · reviewed by '+esc(r['reviewed_by'])+' at '+esc(r['reviewed_at'])+'</p><p>Source snapshot: '+esc(r['source_sha256'])+'</p>'
    exposure=doc.get('exposure') or {}
    if exposure.get('status')=='calculated':
        planning+='<h2>Currency exposure stress</h2><p>'+esc(exposure['limits'])+'</p><table><tr><th>Currency</th><th>Period</th><th>Net foreign amount</th><th>Supplied rate</th><th>FX shock</th><th>Stress delta in reporting currency</th></tr>'
        for r in exposure['rows']:
            planning+='<tr>'+''.join('<td>'+esc(r[k])+'</td>' for k in ['currency','period','net_foreign','rate_to_target','shock_pct','stress_delta'])+'</tr>'
        planning+='</table>'
    uncertainty=doc.get('uncertainty') or {}
    planning += '<h2>Forecast uncertainty</h2><p>'+esc(uncertainty.get('status','No separate calibration evidence for this issued version.'))+'</p><table><tr><th>Horizon</th><th>Test points</th><th>Coverage</th><th>Mean width</th><th>Range score</th><th>Result</th></tr>'
    for row in uncertainty.get('by_horizon',[]):
        planning += '<tr>'+''.join('<td>'+esc(row.get(k))+'</td>' for k in ('horizon','n','coverage_pct','mean_width','interval_score','status'))+'</tr>'
    planning += '</table><p>'+esc(uncertainty.get('scope','No calibrated future coverage is claimed.'))+'</p>'
    driver=(doc.get('drivers') or {}).get('forecast_model')
    if driver:
        planning += '<h2>Approved driver model</h2><p>'+esc(driver['validation']['reason'])+' Held-out MAE improvement '+esc(round(driver['validation']['uplift_pct'],2))+'%. Source values were restricted to those published at the forecast origin. No causal claim.</p>'
    planning += '<h2>Model evaluation</h2><p>' + esc((evaluation.get("selection") or {}).get("reason", "No evaluation available")) + '</p><p>Final untouched comparison:</p><table><tr><th>Model</th><th>Points</th><th>MASE</th><th>MAE</th><th>Observed coverage</th></tr>'
    for model, stats in (evaluation.get("holdout") or {}).get("comparable", {}).items():
        planning += '<tr>' + ''.join('<td>' + esc(v) + '</td>' for v in (model, stats.get("n"), f"{stats["mase"]:.3f}" if stats.get("mase") is not None else None, money(stats.get("mae")), f"{stats["coverage"]*100:.1f}%" if stats.get("coverage") is not None else None)) + '</tr>'
    planning += '</table><h2>Forecast monitoring</h2><p>' + esc(doc["monitoring"]["actual_policy"]) + '</p><table><tr><th>Issued</th><th>Scored</th><th>Pending</th><th>MAE</th><th>Bias</th></tr>'
    for v in doc["monitoring"]["versions"]:
        planning += '<tr>' + ''.join('<td>' + esc(v[k]) + '</td>' for k in ("issued_at", "n", "pending", "mae", "bias")) + '</tr>'
    planning += '</table><h2>Context references</h2><ul>'
    for n in doc.get("news", []):
        planning += '<li><a href="' + esc(n["url"]) + '">' + esc(n["title"]) + '</a> · ' + esc(n["published_at"]) + ' · retrieved ' + esc(n["available_at"]) + '. Effect unknown; forecast unchanged.</li>'
    planning += '</ul><h2>Capacity</h2><p>' + esc('Status: ' + doc["capacity"]["status"] + '. ' + doc["capacity"].get("method", '')) + '</p>'
    if doc["capacity"]["rows"]:
        planning += '<table><tr><th>Series</th><th>Period</th><th>Demand</th><th>Capacity</th><th>Shortfall</th></tr>' + ''.join('<tr>' + ''.join('<td>' + esc(r[k]) + '</td>' for k in ("series_id", "period", "demand", "capacity", "shortfall")) + '</tr>' for r in doc["capacity"]["rows"]) + '</table>'
    sources = ''.join(f'<li>{esc(s["name"])} · SHA-256 <code>{esc(s["sha256"])}</code></li>' for s in doc['sources'])
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Forecast management report</title><style>body{font:15px/1.7 system-ui;margin:50px auto;max-width:1000px;padding:0 25px;color:#183327}h1{font-size:38px}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #ccd7cd}p,li,td{overflow-wrap:anywhere}code{overflow-wrap:anywhere;font-size:11px}@media(max-width:640px){body{margin:24px auto;padding:0 16px}h1{font-size:30px}table{display:block;overflow:auto;max-width:100%}td,th{padding:10px;min-width:80px}}@media print{body{margin:20px}}</style><h1>Forecast management report</h1>' + ('<p>Fictional demonstration data.</p>' if doc['fixture'] else '') + '<h2>Findings</h2><ul>' + ''.join(f'<li>{esc(x)}</li>' for x in findings) + '</ul><h2>Planning levels</h2><table><tr><th>Level</th><th>Type</th><th>Forecast</th><th>Budget</th><th>Variance %</th></tr>' + rows + '</table>' + planning + '<h2>Decision proposals</h2><ul>' + ''.join(f'<li>{esc(d["title"])}: {esc(d["reason"])} Status: {esc(d["status"])}; no business write.</li>' for d in doc['decisions']) + '</ul><h2>Limits</h2><ul>' + ''.join(f'<li>{esc(x)}</li>' for x in doc['limits']) + '</ul><h2>Evidence</h2><ul>' + sources + '</ul></html>'


def run(data: Path, out: Path, params: dict) -> dict:
    doc = build(data, params)
    (out / 'business_analysis.json').write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n')
    (out / 'management_report.html').write_text(report_html(doc))
    return {'outputs': ['business_analysis.json', 'management_report.html'], 'summary': {'series': doc['dataset']['series'], **doc['metrics'], 'validated_drivers': len(doc['drivers']['validated']), 'business_write': False}}

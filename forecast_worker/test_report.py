"""A written forecast test on the customer's own history, produced by every evaluation.

Plain language, exact numbers, the selection rule frozen before the untouched holdout, per-series
results, range coverage and limits. Every value comes from the evaluation's own outputs; nothing is
estimated for the report. All customer-supplied strings are escaped.
"""
from __future__ import annotations
import hashlib
from html import escape
from pathlib import Path

import pandas as pd

def _f(v, digits=2):
    return '—' if v is None or (isinstance(v, float) and v != v) else f'{v:,.{digits}f}'


def _pct(v):
    return '—' if v is None else f'{v * 100:.1f}%'


def per_series(holdout: pd.DataFrame, selected: str, baseline: str) -> list[dict]:
    rows = []
    h = holdout[holdout.y.notna() & ~holdout.stockout]
    for sid, g in h.groupby('unique_id'):
        a = g[g.model == selected]; b = g[g.model == baseline]
        if a.empty or b.empty:
            continue
        m = a.merge(b, on=['origin', 'ds'], suffixes=('', '_b'))
        if m.empty:
            continue
        mae, base = float((m.y - m.yhat).abs().mean()), float((m.y - m.yhat_b).abs().mean())
        rows.append({'series': str(sid), 'points': len(m), 'mae': mae, 'baseline_mae': base,
                     'change': (mae / base - 1) if base else None, 'bias': float((m.yhat - m.y).mean())})
    return sorted(rows, key=lambda r: (r['change'] is None, r['change']))


def render(data: Path, report: dict, summary: dict, holdout: pd.DataFrame, fixture_note: bool = False) -> str:
    sel = summary['selected']; comp = report['holdout']['comparable']
    baselines = [m for m in comp if m == 'naive' or m.startswith('seasonal_naive')]
    baseline = sel if sel in baselines else min(baselines, key=lambda m: comp[m].get('mae') or float('inf'), default=None)
    s, b = comp.get(sel, {}), comp.get(baseline, {}) if baseline else {}
    pop = report['population']; unit = 'periods'
    change = (s['mae'] / b['mae'] - 1) if s.get('mae') is not None and b.get('mae') else None
    if sel == baseline or change is None:
        verdict = (f"The rule kept the simple baseline <b>{escape(sel)}</b>: no candidate beat it by 5% before the test, so it is the honest choice for this history.")
    elif change < 0:
        verdict = (f"On the untouched test periods the chosen model <b>{escape(sel)}</b> was <b>{abs(change) * 100:.1f}% more accurate</b> than the best simple rule "
                   f"(<b>{escape(baseline)}</b>): average absolute error {_f(s['mae'])} versus {_f(b['mae'])}.")
    else:
        verdict = (f"On the untouched test periods the chosen model <b>{escape(sel)}</b> was <b>{change * 100:.1f}% less accurate</b> than "
                   f"<b>{escape(baseline)}</b> ({_f(s['mae'])} versus {_f(b['mae'])}). It was chosen on earlier periods; this result argues for keeping the simple rule.")
    series = per_series(holdout, sel, baseline) if baseline and sel != baseline else []
    wins = sum(1 for r in series if r['change'] is not None and r['change'] < 0)
    unc = report.get('uncertainty') or {}
    ranges = unc.get('by_horizon') or []
    passed = sum(1 for r in ranges if r['status'] == 'passed held-out coverage')
    drivers = report.get('drivers')
    files = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_size) for p in sorted(data.glob('*.csv'))]
    models = ''.join(f"<tr><td>{escape(m)}{' (chosen)' if m == sel else ''}</td><td>{v.get('n', '—')}</td><td>{_f(v.get('mae'))}</td><td>{_f(v.get('mase'), 3)}</td>"
                     f"<td>{_f(v.get('bias'))}</td><td>{_pct(v.get('coverage'))}</td></tr>" for m, v in sorted(comp.items()))
    srows = ''.join(f"<tr><td>{escape(r['series'])}</td><td>{r['points']}</td><td>{_f(r['mae'])}</td><td>{_f(r['baseline_mae'])}</td>"
                    f"<td>{'—' if r['change'] is None else f'{r['change'] * 100:+.1f}%'}</td><td>{_f(r['bias'])}</td></tr>" for r in series[:200])
    hrows = ''.join(f"<tr><td>{r['horizon']}</td><td>{r['n']}</td><td>{_f(r['coverage_pct'], 1)}%</td><td>{escape(r['status'])}</td></tr>" for r in ranges)
    frows = ''.join(f"<tr><td>{escape(n)}</td><td>{size:,} bytes</td><td><code>{h}</code></td></tr>" for n, h, size in files)
    if drivers:
        dtext = (f"External drivers were tested: {_f(drivers.get('uplift_pct'), 1)}% change in error on the test periods; "
                 f"{'accepted' if drivers.get('eligible') else 'not accepted'} by the gate (≥5% better than the base and than a placebo).")
    else:
        dtext = 'No external driver passed the earlier selection gate, so none was tested on these periods.'
    css = ('body{font:15px/1.65 system-ui,sans-serif;margin:48px auto;max-width:980px;padding:0 24px;color:#17251d}h1{font-size:34px;margin-bottom:4px}'
           'h2{margin-top:36px}table{border-collapse:collapse;width:100%;margin:12px 0}td,th{padding:9px 10px;text-align:left;border-bottom:1px solid #d5ddd6;vertical-align:top}'
           '.verdict{font-size:18px;background:#eef5ef;border-left:4px solid #2f7a4f;padding:14px 18px}.muted{color:#5b6b61}code{font-size:11px;overflow-wrap:anywhere}'
           '@media(max-width:640px){body{margin:24px auto;padding:0 16px}h1{font-size:27px}table{display:block;overflow:auto}}@media print{body{margin:16px}}')
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Forecast test report</title><style>{css}</style><h1>Forecast test on your own history</h1>'
            + ('<p class="muted">Fictional demonstration data: this tests the workflow, not real forecast quality.</p>' if fixture_note else '')
            + f'<p class="muted">{len(pop["series"])} series · {escape(summary["frequency"])} · {summary["horizon"]} {unit} ahead · '
              f'test periods from {escape(pop["holdout_from"])} · selection fingerprint <code>{escape(summary["frozen_sha256"][:16])}</code></p>'
            + f'<p class="verdict">{verdict}</p>'
            + (f'<p>The chosen model beat <b>{escape(baseline)}</b> on {wins} of {len(series)} series.</p>' if series else '')
            + '<h2>How this test was run</h2><ol><li>Models were compared on earlier rolling periods only.</li>'
              f'<li>The choice rule and the choice itself were frozen and fingerprinted <b>before</b> any test period was forecast: {escape(report["selection"]["reason"])}</li>'
              '<li>The chosen model and the simple rules then forecast the untouched test periods once. No tuning happened after that.</li></ol>'
            + f'<h2>Test-period accuracy</h2><table><tr><th>Model</th><th>Points</th><th>Avg. absolute error</th><th>MASE</th><th>Bias (forecast − actual)</th><th>Range coverage</th></tr>{models}</table>'
              '<p class="muted">MASE below 1 means better than a one-step naive forecast on the training history. Bias above 0 means forecasts ran high.</p>'
            + (f'<h2>By series (chosen model vs {escape(baseline)})</h2><table><tr><th>Series</th><th>Points</th><th>Error</th><th>Baseline error</th><th>Change</th><th>Bias</th></tr>{srows}</table>' if series else '')
            + f'<h2>Forecast ranges</h2><p>{passed} of {len(ranges)} horizons met the 75–85% coverage policy for an 80% range on the test periods. '
              'Ranges are shown in the product only where they passed.</p>'
            + (f'<table><tr><th>Horizon</th><th>Points</th><th>Coverage</th><th>Result</th></tr>{hrows}</table>' if ranges else '<p class="muted">Not enough history for a separate calibration block.</p>')
            + f'<h2>External drivers</h2><p>{dtext}</p>'
            + '<h2>What this does not show</h2><ul><li>One block of test periods is one draw; future accuracy can differ, especially after structural change.</li>'
              '<li>Accuracy is measured on your history as supplied; definitions, revisions and missing periods are as imported.</li>'
              '<li>No business outcome, cost saving or inventory effect is claimed.</li></ul>'
            + f'<h2>Inputs</h2><table><tr><th>File</th><th>Size</th><th>SHA-256</th></tr>{frows}</table>'
            + '<p class="muted">Every number above comes from this evaluation\'s saved outputs (evaluation_report.json, evaluation_forecasts.csv).</p></html>')

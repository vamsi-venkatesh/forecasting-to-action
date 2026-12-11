"""Conservative, point-in-time external-driver screening.

Discovery uses differenced targets/features on the development portion only. Every feature
is selected from a vintage available at that forecast origin. Frozen candidates face an
untouched temporal holdout and a shifted-feature negative control. No causal claim is made.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def _fdr(pvalues):
    n = len(pvalues)
    result = [1.0] * n
    running = 1.0
    for rank, index in reversed(list(enumerate(sorted(range(n), key=lambda i: pvalues[i]), start=1))):
        running = min(running, pvalues[index] * n / rank)
        result[index] = min(1.0, running)
    return result


def discover(history: pd.DataFrame, indicators: pd.DataFrame, max_lag=6) -> dict:
    result = {'method': 'past-vintage differenced regression; development selection; BH-FDR; temporal holdout; shifted negative control',
              'candidates': [], 'validated': [], 'refused': [], 'causality': 'not established', 'scope': 'monthly one-step predictive association; does not change the approved forecast'}
    if indicators.empty:
        result['refused'].append('Upload indicators.csv to evaluate external drivers. No effect is assumed.')
        return result
    need = {'indicator_id', 'period', 'value', 'available_at', 'source', 'license'}
    if not need <= set(indicators):
        raise SystemExit('indicators.csv needs indicator_id,period,value,available_at,source,license')
    x = indicators.copy()
    x['period'] = pd.to_datetime(x['period'], errors='raise').dt.to_period('M')
    x['available_at'] = pd.to_datetime(x['available_at'], utc=True, format='ISO8601', errors='raise')
    x['value'] = pd.to_numeric(x['value'], errors='raise')
    if x[['source', 'license', 'indicator_id']].isna().any().any() or not np.isfinite(x['value']).all():
        raise SystemExit('each indicator value needs finite data, a source and licence')
    if x.duplicated(['indicator_id', 'period', 'available_at']).any():
        raise SystemExit('indicator vintages must be unique per indicator, period and availability time')
    eligible_indicators=set()
    for sid, frame in history.groupby('series_id'):
        frame = frame.sort_values('period').copy()
        dates = pd.to_datetime(frame['period'])
        if not dates.dt.is_month_start.all():
            result['refused'].append(f'{sid}: external driver screening currently needs monthly targets')
            continue
        # the usable month-on-month steps of this series, computed once for every indicator and lag
        steps = []
        for pos in range(1, len(frame)):
            current, previous = frame.iloc[pos], frame.iloc[pos-1]
            t = pd.Timestamp(current['period'], tz='UTC')
            if pd.Period(current['period'], freq='M') - pd.Period(previous['period'], freq='M') != pd.offsets.MonthEnd(1):
                continue
            if 'available_at' not in previous or pd.isna(previous['available_at']):
                continue
            # decide when the previous month's figure is published (data arriving late moves the decision, never
            # the information): every indicator value used must have been published by then, and the month being
            # predicted must not be known yet
            as_of = max(t, pd.to_datetime(previous['available_at'], utc=True))
            if 'available_at' in current and pd.notna(current['available_at']) and pd.to_datetime(current['available_at'], utc=True) <= as_of:
                continue
            steps.append((np.datetime64(as_of.tz_convert(None), 'ns'), pd.Period(current['period'], freq='M'),
                          float(current['actual'] - previous['actual']), str(current['period'])))
        for indicator, g in x.groupby('indicator_id'):
            # a signal chosen for particular series (the Indicator agent's pairing) is tested only against those
            if 'for_series' in g and isinstance(g['for_series'].iloc[0], str) and g['for_series'].iloc[0] and str(sid) not in g['for_series'].iloc[0].split('|'):
                continue
            g = g.sort_values('available_at', kind='stable')
            # every vintage of every period, in availability order: "latest known value of period p at time t" is a
            # binary search instead of a scan (same answer as filtering the frame; many indicators stay fast)
            book = {p: (np.array(v['available_at'].values, dtype='datetime64[ns]'), v['value'].to_numpy()) for p, v in g.groupby('period', sort=False)}
            def known_at(period, t64):
                hit = book.get(period)
                if hit is None:
                    return None
                k = np.searchsorted(hit[0], t64, side='right')
                return None if k == 0 else float(hit[1][k-1])
            for lag in range(max_lag + 1):
                pairs = []
                for t64, cur, dy, label in steps:
                    period = cur - (lag + 1)
                    a, b = known_at(period, t64), known_at(period-1, t64)
                    if a is None or b is None:
                        continue
                    pairs.append((float(a - b), dy, label))
                if len(pairs) < 40:
                    continue
                eligible_indicators.add(indicator)
                matrix = np.array([p[:2] for p in pairs]); split = max(24, int(len(pairs)*.7))
                dev, test = matrix[:split], matrix[split:]
                if len(test) < 12 or np.std(dev[:,0]) == 0 or np.std(dev[:,1]) == 0:
                    continue
                corr, pvalue = pearsonr(dev[:,0],dev[:,1])
                slope = float(np.cov(dev[:,0],dev[:,1],ddof=0)[0,1]/(np.var(dev[:,0]) + 1e-9))
                intercept = float(dev[:,1].mean() - slope*dev[:,0].mean())
                error = float(np.mean(np.abs(test[:,1] - (intercept+slope*test[:,0]))))
                baseline = float(np.mean(np.abs(test[:,1])))
                # A temporal shift preserves part of the serial structure. It is a negative control, not a causal test.
                placebo = float(np.mean(np.abs(test[:,1] - (intercept+slope*np.roll(test[:,0],max(1,len(test)//2))))))
                result['candidates'].append({'series_id': str(sid), 'indicator_id': str(indicator), 'lag_months': lag+1,
                    'correlation': round(float(corr),4), 'direction': 'positive' if slope > 0 else 'negative', 'weight': round(slope,6),
                    'p_value': float(pvalue), 'q_value': None, 'development_points': len(dev), 'test_points': len(test),
                    'test_from': pairs[split][2], 'test_to': pairs[-1][2], 'mae': round(error,6), 'baseline_mae': round(baseline,6),
                    'uplift_pct': round((1-error/baseline)*100,3) if baseline else None,
                    'negative_control_mae': round(placebo,6), 'source': str(g.iloc[-1]['source']), 'license': str(g.iloc[-1]['license']),
                    'status': 'screened', 'causal': False})
    candidates = result['candidates']
    qvalues = _fdr([r['p_value'] for r in candidates])
    # Freeze one lag per series/indicator using development evidence only; never choose the best holdout.
    chosen = {}
    for row, q in zip(candidates,qvalues):
        row['q_value'] = round(q,6)
        key = (row['series_id'],row['indicator_id'])
        if key not in chosen or row['p_value'] < chosen[key]['p_value']:
            chosen[key] = row
    for row in candidates:
        is_chosen = chosen[(row['series_id'],row['indicator_id'])] is row
        passed = is_chosen and row['q_value'] <= .05 and row['uplift_pct'] is not None and row['uplift_pct'] >= 5 and row['mae'] < row['negative_control_mae']
        row['status'] = 'validated predictive association' if passed else 'not validated' if is_chosen else 'lag not selected on development'
        if passed:
            result['validated'].append(row)
    result['candidates'] = sorted(candidates,key=lambda r:(r['status']!='validated predictive association',r['q_value']))
    if not candidates:
        result['refused'].append('No series/indicator pair has at least 40 usable point-in-time observations and 12 test points.')
    unusable = sorted(set(x['indicator_id'])-eligible_indicators)
    if len(unusable) > 20:
        result['refused'].append(f'{len(unusable)} signals had too little aligned history to test (need at least 40 point-in-time pairs).')
        unusable = []
    for indicator in unusable:
        result['refused'].append(f'{indicator}: insufficient usable historical publication vintages (need at least 40 aligned pairs). Latest snapshots are not backdated.')
    return result

"""Chronologically separate calibration and audit of forecast ranges.

Policy v5/v6 (current v6; v6 only lengthens the daily calibration block to 73 origins five days apart, about a
year): one finite-sample quantile of absolute log ratios |log(y/yhat)| per horizon,
pooled across the population's positive leaf series, so each range scales with its own forecast.
Fewer than three positive series, or any non-positive value, falls back to the v4 additive radius
and is labelled not validated. Aggregate nodes use their own joint errors and need their own
holdout evidence; leaf bounds are never added. Coverage is empirical on a later untouched block,
not an exchangeability or future guarantee. Frozen v4 contracts replay their original v4 code.

Policy v7 (P5a, 2026-11-13, the default for new evaluations; POLICY below stays the v6 record, which the thesis
code reuses): the pooled log-ratio range over-covered low-volatility series (0.994) and under-covered
high-volatility ones (0.530) in RESULTS_RQ2_DEV.md, so it is no longer the default. Per leaf series and horizon:
  native            the model's own interval (StatsForecast models) when every calibration row carries it;
  split_conformal   otherwise, per-series split conformal: the finite-sample quantile (experiments.conformal
                    .conformal_q) of that series' own |y - yhat| over the calibration block, range yhat +- q;
  pooled_log_fallback  only for a series with too few scores for its own quantile: the v6 pooled log-ratio
                    quantile of the positive leaves, labelled as a fallback;
  additive_fallback    neither available: the v4 additive radius over the scores there are, labelled.
The method is named per series and horizon in the frozen contract, the audit and every issued range. Aggregates
keep their own joint errors (an aggregate's range is never built from its children's endpoints).
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

POLICY_V4 = {'version':4,'level':80,'calibration_windows':36,'calibration_spacing':{'monthly':1,'weekly':1,'daily':1},'minimum_calibration_scores':10,
          'minimum_holdout_points':30,'coverage_min':.75,'coverage_max':.85,
          'method':'chronological absolute-error conformal quantile per series and horizon; 36 recent origins, overlapping errors are dependent',
          'aggregate':'joint origin errors at each exact hierarchy node; leaf bounds are never added',
          'guarantee':'empirical holdout evidence only; dependent/nonstationary data do not give a universal future guarantee'}
POLICY = {'version':6,'level':80,'calibration_windows':{'monthly':36,'weekly':36,'daily':73},'calibration_spacing':{'monthly':1,'weekly':1,'daily':5},'minimum_calibration_scores':10,
          'minimum_pool_series':3,'minimum_holdout_points':30,'coverage_min':.75,'coverage_max':.85,
          'method':'pooled log-ratio conformal quantile: per horizon, the finite-sample quantile of |log(y/yhat)| across all positive leaf series and 36 recent origins; range = [yhat/exp(q), yhat*exp(q)]',
          'fallback':'fewer than minimum_pool_series positive series, or any non-positive actual/forecast in a series calibration block: v4 additive per-series radius, labelled not validated',
          'aggregate':'joint origin errors at each exact hierarchy node (log ratio when every joint value is positive, otherwise additive); leaf bounds are never added',
          'guarantee':'empirical holdout evidence only; dependent/nonstationary data do not give a universal future guarantee',
          'evidence':'docs/forecast/CALIBRATION_V5_2026-10-22.md; daily windows: CALIBRATION_V6_DAILY_2026-10-22.md'}


POLICY_V7 = {**{k: v for k, v in POLICY.items() if k not in ('method', 'fallback', 'evidence')}, 'version': 7,
             'minimum_series_scores': 10,
             'method': 'per leaf series and horizon: the model native interval when every calibration row has one; '
                       'otherwise per-series split conformal on |y - yhat| (finite-sample quantile); pooled log-ratio '
                       'quantile only for series with too few scores of their own (labelled pooled_log_fallback)',
             'fallback': 'pooled_log_fallback (series too short for per-series calibration), then additive_fallback',
             'evidence': 'docs/forecast/thesis/RESULTS_RQ2_DEV.md (pooled 0.994 low / 0.530 high volatility); '
                         'docs/forecast/PRODUCT_FIXES_2026-11-13.md'}
POLICY_V8 = None                 # defined with the v8 code below; DEFAULT_POLICY is set there
DEFAULT_POLICY = POLICY_V7


def quantile(values, level=80):
    scores=np.sort(np.asarray(values,dtype=float));scores=scores[np.isfinite(scores)]
    k=math.ceil((len(scores)+1)*level/100)
    return float(scores[k-1]) if len(scores)>=POLICY['minimum_calibration_scores'] and k<=len(scores) else None


def node_map(data:Path, ids):
    from .business import hierarchy_map, ancestors
    frame=pd.read_csv(data/'hierarchy.csv',dtype=str) if (data/'hierarchy.csv').exists() else pd.DataFrame()
    parents,_=hierarchy_map(frame,set(ids))
    return {sid:ancestors(sid,parents) for sid in ids}


def expand(frame, mapping):
    """A complete matched leaf population per origin/node/horizon only."""
    if frame.duplicated(['unique_id','origin','ds','horizon']).any():raise SystemExit('duplicate matched calibration/holdout targets')
    rows=[]
    for row in frame.to_dict('records'):
        for node in mapping.get(row['unique_id'],[]):rows.append({**row,'node':node})
    if not rows:return pd.DataFrame()
    expanded=pd.DataFrame(rows)
    expected={n:sum(n in nodes for nodes in mapping.values()) for nodes in mapping.values() for n in nodes}
    keys=['origin','horizon','ds','node']
    agg=expanded.groupby(keys,as_index=False).agg(y=('y','sum'),yhat=('yhat','sum'),count=('unique_id','nunique'))
    return agg[agg['count']==agg['node'].map(expected)].drop(columns='count')


def _audit_v4(frozen,holdout:pd.DataFrame):
    policy=frozen['policy']
    if (pd.to_datetime(holdout.ds)<pd.Timestamp(frozen['calibration_cutoff']).tz_localize(None)).any():raise SystemExit('holdout overlaps calibration')
    joint=expand(holdout,frozen['node_map'])
    radii={(x['node'],x['horizon']):x['radius'] for x in frozen['radii']}
    if joint.empty:return {'status':'insufficient evidence','by_horizon':[],'nodes':[],'policy':policy,'frozen_sha256':frozen['sha256']}
    joint['radius']=[radii.get((r.node,int(r.horizon))) for r in joint.itertuples()]
    joint=joint.dropna(subset=['radius'])
    joint['covered']=(joint.y-joint.yhat).abs()<=joint.radius
    alpha=1-policy['level']/100
    joint['interval_score']=2*joint.radius+2/alpha*((joint.y-joint.yhat).abs()-joint.radius).clip(lower=0)
    leaf=joint[joint.node.isin(frozen['series'])]
    def measure(g):
        n=len(g);coverage=float(g.covered.mean()) if n else None
        status='insufficient evidence' if n<policy['minimum_holdout_points'] else 'passed held-out coverage' if policy['coverage_min']<=coverage<=policy['coverage_max'] else 'coverage outside policy'
        return {'n':n,'coverage_pct':round(coverage*100,3) if n else None,
                'mean_width':round(float((2*g.radius).mean()),6) if n else None,
                'interval_score':round(float(g.interval_score.mean()),6) if n else None,'status':status}
    pooled=[{'horizon':int(step),**measure(g)} for step,g in leaf.groupby('horizon')]
    nodes=[{'node':str(node),'horizon':int(step),**measure(g)} for (node,step),g in joint.groupby(['node','horizon'])]
    status='passed held-out coverage' if len(pooled)==frozen['horizon'] and all(x['status']=='passed held-out coverage' for x in pooled) else 'not validated on every horizon'
    return {'status':status,'by_horizon':pooled,'nodes':nodes,'policy':policy,'frozen_sha256':frozen['sha256'],
            'scope':'Pooled leaf coverage is not per-series coverage. Aggregate nodes need their own holdout evidence. No simultaneous-path or future guarantee.'}


def _apply_leaf_v4(frame:pd.DataFrame,frozen:dict):
    result=frame.copy();radii={(x['node'],x['horizon']):x['radius'] for x in frozen['radii']}
    radius=pd.Series([radii.get((r.unique_id,int(r.horizon))) for r in result.itertuples()],index=result.index,dtype=float)
    result['lo']=result.yhat-radius;result['hi']=result.yhat+radius
    return result


def _issue_ranges_v4(fc:pd.DataFrame,frozen:dict,report:dict,data:Path):
    """Leaf and joint aggregate ranges bound to the approved hierarchy and exact horizons."""
    ids=set(fc.unique_id.unique())
    if ids!=set(frozen['series']):raise SystemExit('uncertainty population changed; evaluate and approve the new series first')
    hierarchy=hashlib.sha256((data/'hierarchy.csv').read_bytes()).hexdigest() if (data/'hierarchy.csv').exists() else None
    if hierarchy!=frozen['hierarchy_sha256']:raise SystemExit('hierarchy changed since calibration; evaluate and approve the new tree first')
    radii={(x['node'],x['horizon']):x['radius'] for x in frozen['radii']}
    node_evidence={(x['node'],x['horizon']):x for x in report.get('nodes',[])}
    pooled={x['horizon']:x for x in report.get('by_horizon',[])}
    rows=[]
    for row in fc[fc.horizon>0].to_dict('records'):
        for node in frozen['node_map'][row['unique_id']]:rows.append({**row,'node':node})
    result=[]
    for (node,ds,step),g in pd.DataFrame(rows).groupby(['node','ds','horizon']):
        expected=sum(node in v for v in frozen['node_map'].values())
        if g.unique_id.nunique()!=expected:continue
        radius=radii.get((node,int(step)));point=float(g.yhat.sum())
        evidence=node_evidence.get((node,int(step)),{})
        scope='node' if evidence.get('status')=='passed held-out coverage' else 'pooled leaf' if node in ids and pooled.get(int(step),{}).get('status')=='passed held-out coverage' else 'not validated'
        result.append({'node':node,'period':str(pd.Timestamp(ds).date()),'horizon':int(step),'forecast':point,
                       'lo':point-radius if radius is not None else None,'hi':point+radius if radius is not None else None,
                       'level':frozen['policy']['level'],'validation_scope':scope,'calibration_sha256':frozen['sha256']})
    return pd.DataFrame(result)


# ---------------------------------------------------------------- policy v5

def _log_scores(frame):
    return np.log(frame.y.astype(float)/frame.yhat.astype(float)).abs()


def bounds(entry, yhat, lo=None, hi=None):
    """(lo, hi) for one frozen radius entry; None when the entry has no qualified radius. A v7 'native' entry passes
    the forecast row's own interval (lo, hi) through."""
    if not entry:return None,None
    if entry.get('form')=='native':
        ok=lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi)
        return (float(lo),float(hi)) if ok else (None,None)
    if entry.get('form')=='log':
        q=entry.get('log_q')
        if q is None or not yhat>0:return None,None
        return yhat/math.exp(q),yhat*math.exp(q)
    r=entry.get('radius')
    return (None,None) if r is None else (yhat-r,yhat+r)


def fit(calibration:pd.DataFrame,data:Path,model:str,frequency:str,h:int,gap:int,cutoff:str,all_ids=None,context=None,policy:int=8):
    if policy>=9:return _fit_v8(calibration,data,model,frequency,h,gap,cutoff,all_ids,context,P=POLICY_V9)
    if policy>=8:return _fit_v8(calibration,data,model,frequency,h,gap,cutoff,all_ids,context)
    if policy>=7:return _fit_v7(calibration,data,model,frequency,h,gap,cutoff,all_ids,context)
    if (pd.to_datetime(calibration.ds)>=pd.Timestamp(cutoff).tz_localize(None)).any():raise SystemExit('calibration overlaps the untouched holdout')
    if 'available_at' in calibration and (pd.to_datetime(calibration.available_at,utc=True)>pd.Timestamp(cutoff)).any():raise SystemExit('unpublished actual in calibration')
    ids=sorted(all_ids if all_ids is not None else calibration.unique_id.unique())
    mapping=node_map(data,ids)
    joint=expand(calibration,mapping)
    level=POLICY['level'];radii=[]
    leaves=calibration[calibration.unique_id.isin(ids)]
    positive=sorted(s for s,g in leaves.groupby('unique_id') if len(g) and (g.y>0).all() and (g.yhat>0).all())
    pooled=len(positive)>=POLICY['minimum_pool_series']
    pool_q={}
    if pooled:
        p=leaves[leaves.unique_id.isin(positive)]
        for step,g in p.groupby('horizon'):pool_q[int(step)]=(quantile(_log_scores(g),level),len(g))
    for (node,step),g in joint.groupby(['node','horizon']) if not joint.empty else []:
        node=str(node);step=int(step);kind='leaf' if node in ids else 'aggregate'
        if kind=='leaf' and pooled and node in positive:
            q,n=pool_q.get(step,(None,0))
            radii.append({'node':node,'horizon':step,'form':'log','log_q':q,'scores':n,'kind':kind,'pool':'positive leaves'})
        elif kind=='aggregate' and (g.y>0).all() and (g.yhat>0).all():
            radii.append({'node':node,'horizon':step,'form':'log','log_q':quantile(_log_scores(g),level),'scores':len(g),'kind':kind})
        else:
            radii.append({'node':node,'horizon':step,'form':'additive','radius':quantile((g.y-g.yhat).abs(),level),'scores':len(g),'kind':kind,
                          'fallback':kind=='leaf'})
    frozen={'policy':POLICY,'model':model,'frequency':frequency,'horizon':h,'gap':gap,
            'calibration_cutoff':cutoff,'series':ids,'node_map':mapping,'radii':radii,'context':context or {},
            'pool':{'series':positive,'qualified':pooled},
            'hierarchy_sha256':hashlib.sha256((data/'hierarchy.csv').read_bytes()).hexdigest() if (data/'hierarchy.csv').exists() else None}
    digest=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    return {**frozen,'sha256':digest}


def _v5(frozen):return frozen.get('policy',{}).get('version',4)>=5


def _v7(frozen):return frozen.get('policy',{}).get('version',4)>=7


def _v8(frozen):return frozen.get('policy',{}).get('version',4)>=8


def audit(frozen,holdout:pd.DataFrame):
    if _v8(frozen):return _audit_v8(frozen,holdout)
    if _v7(frozen):return _audit_v7(frozen,holdout)
    if not _v5(frozen):return _audit_v4(frozen,holdout)
    policy=frozen['policy']
    if (pd.to_datetime(holdout.ds)<pd.Timestamp(frozen['calibration_cutoff']).tz_localize(None)).any():raise SystemExit('holdout overlaps calibration')
    joint=expand(holdout,frozen['node_map'])
    entries={(x['node'],x['horizon']):x for x in frozen['radii']}
    if joint.empty:return {'status':'insufficient evidence','by_horizon':[],'nodes':[],'policy':policy,'frozen_sha256':frozen['sha256']}
    b=[bounds(entries.get((str(r.node),int(r.horizon))),float(r.yhat)) for r in joint.itertuples()]
    joint['lo']=[x[0] for x in b];joint['hi']=[x[1] for x in b]
    joint['form']=[entries.get((str(r.node),int(r.horizon)),{}).get('form') for r in joint.itertuples()]
    joint=joint.dropna(subset=['lo','hi'])
    joint['covered']=(joint.y>=joint.lo)&(joint.y<=joint.hi)
    alpha=1-policy['level']/100
    joint['interval_score']=(joint.hi-joint.lo)+2/alpha*((joint.lo-joint.y).clip(lower=0)+(joint.y-joint.hi).clip(lower=0))
    pool=set(frozen.get('pool',{}).get('series',[])) if frozen.get('pool',{}).get('qualified') else set()
    leaf=joint[joint.node.isin(pool)&(joint.form=='log')]
    def measure(g):
        n=len(g);coverage=float(g.covered.mean()) if n else None
        status='insufficient evidence' if n<policy['minimum_holdout_points'] else 'passed held-out coverage' if policy['coverage_min']<=coverage<=policy['coverage_max'] else 'coverage outside policy'
        return {'n':n,'coverage_pct':round(coverage*100,3) if n else None,
                'mean_width':round(float((g.hi-g.lo).mean()),6) if n else None,
                'interval_score':round(float(g.interval_score.mean()),6) if n else None,'status':status}
    pooled=[{'horizon':int(step),**measure(g)} for step,g in leaf.groupby('horizon')]
    nodes=[{'node':str(node),'horizon':int(step),**measure(g)} for (node,step),g in joint.groupby(['node','horizon'])]
    status='passed held-out coverage' if len(pooled)==frozen['horizon'] and all(x['status']=='passed held-out coverage' for x in pooled) else 'not validated on every horizon'
    fallback=sorted(set(frozen['series'])-pool)
    return {'status':status,'by_horizon':pooled,'nodes':nodes,'policy':policy,'frozen_sha256':frozen['sha256'],'fallback_series':fallback,
            'scope':'Pooled coverage across positive leaf series; it is not per-series coverage. Series outside the positive pool use an unvalidated additive fallback. Aggregate nodes need their own holdout evidence. No simultaneous-path or future guarantee.'}


def apply_leaf(frame:pd.DataFrame,frozen:dict):
    if _v8(frozen):return _apply_leaf_v8(frame,frozen)
    if _v7(frozen):return _apply_leaf_v7(frame,frozen)
    if not _v5(frozen):return _apply_leaf_v4(frame,frozen)
    result=frame.copy();entries={(x['node'],x['horizon']):x for x in frozen['radii']}
    b=[bounds(entries.get((str(r.unique_id),int(r.horizon))),float(r.yhat)) for r in result.itertuples()]
    result['lo']=pd.Series([x[0] for x in b],index=result.index,dtype=float);result['hi']=pd.Series([x[1] for x in b],index=result.index,dtype=float)
    return result


def issue_ranges(fc:pd.DataFrame,frozen:dict,report:dict,data:Path):
    """Leaf and joint aggregate ranges bound to the approved hierarchy and exact horizons."""
    if not _v5(frozen):return _issue_ranges_v4(fc,frozen,report,data)
    if _v9(frozen):return _issue_ranges_v9(fc,frozen,report,data)
    if _v8(frozen):return _issue_ranges_v8(fc,frozen,report,data)
    v7=_v7(frozen)
    ids=set(fc.unique_id.unique())
    if ids!=set(frozen['series']):raise SystemExit('uncertainty population changed; evaluate and approve the new series first')
    hierarchy=hashlib.sha256((data/'hierarchy.csv').read_bytes()).hexdigest() if (data/'hierarchy.csv').exists() else None
    if hierarchy!=frozen['hierarchy_sha256']:raise SystemExit('hierarchy changed since calibration; evaluate and approve the new tree first')
    entries={(x['node'],x['horizon']):x for x in frozen['radii']}
    node_evidence={(x['node'],x['horizon']):x for x in report.get('nodes',[])}
    pooled={x['horizon']:x for x in report.get('by_horizon',[])}
    pool=set(frozen.get('pool',{}).get('series',[])) if frozen.get('pool',{}).get('qualified') else set()
    rows=[]
    for row in fc[fc.horizon>0].to_dict('records'):
        for node in frozen['node_map'][row['unique_id']]:rows.append({**row,'node':node})
    result=[]
    for (node,ds,step),g in pd.DataFrame(rows).groupby(['node','ds','horizon']):
        expected=sum(node in v for v in frozen['node_map'].values())
        if g.unique_id.nunique()!=expected:continue
        point=float(g.yhat.sum());entry=entries.get((node,int(step)))
        if v7 and node in ids:                     # a leaf: its own row's bounds (apply_leaf), one row, never a sum
            lo,hi=(None if pd.isna(g.lo.iloc[0]) else float(g.lo.iloc[0])),(None if pd.isna(g.hi.iloc[0]) else float(g.hi.iloc[0]))
        else:                                      # an aggregate: its own joint-error entry, never children's endpoints
            lo,hi=bounds(entry,point)
        evidence=node_evidence.get((node,int(step)),{})
        if v7:
            scope='node' if evidence.get('status')=='passed held-out coverage' else 'not validated'
        else:
            scope='node' if evidence.get('status')=='passed held-out coverage' else 'pooled leaf' if node in pool and pooled.get(int(step),{}).get('status')=='passed held-out coverage' else 'not validated'
        result.append({'node':node,'period':str(pd.Timestamp(ds).date()),'horizon':int(step),'forecast':point,
                       'lo':lo,'hi':hi,'level':frozen['policy']['level'],'validation_scope':scope,'calibration_sha256':frozen['sha256'],
                       **({'method':(entry or {}).get('method','range not available')} if v7 else {})})
    return pd.DataFrame(result)


# ---------------------------------------------------------------- P5c primitives (shared with the thesis harness)

def local_scale(panel: pd.DataFrame, origin, cal, gap: int, available_by=None) -> pd.Series:
    """sigma per series at an origin: mean |y_t - y_{t-m}| (m = cal.season) over the series' last m KNOWN periods,
    using only rows published by the origin's cutoff (no forward fill). At least m/2 defined differences and
    sigma > 0, otherwise the series is absent (undefined). Index: unique_id."""
    cutoff = pd.Timestamp(available_by) if available_by is not None else pd.Timestamp(pd.Timestamp(origin) + cal.periods(gap + 1), tz='UTC')
    known = panel[(panel.ds <= origin) & panel.available_at.notna() & (panel.available_at <= cutoff) & panel.y.notna()]
    if 'imputed' in known:known = known[~known.imputed.astype(bool)]
    known = known[['unique_id', 'ds', 'y']]
    if known.empty:return pd.Series(dtype=float)
    lag = known.assign(ds=known.ds + cal.periods(cal.season))
    m = known.merge(lag, on=['unique_id', 'ds'], suffixes=('', '_lag'))
    last = known.groupby('unique_id').ds.max()
    start = last - cal.periods(cal.season)
    m = m[m.ds > m.unique_id.map(start)]
    d = m.assign(a=(m.y - m.y_lag).abs()).groupby('unique_id').a.agg(['mean', 'size'])
    d = d[(d['size'] >= math.ceil(cal.season / 2)) & (d['mean'] > 0) & np.isfinite(d['mean'])]
    return d['mean'].astype(float)


def weighted_conformal_q(scores, weights, level: int) -> tuple[float, bool]:
    """Non-exchangeable split conformal (Barber et al. 2023): the smallest score whose normalised cumulative weight,
    with weight 1 reserved for the test point, reaches the level; (value, capped) — capped when it never does."""
    s = np.asarray(scores, dtype=float); w = np.asarray(weights, dtype=float)
    ok = np.isfinite(s) & np.isfinite(w) & (w > 0); s, w = s[ok], w[ok]
    if not len(s):return math.nan, False
    order = np.argsort(s, kind='mergesort'); s, w = s[order], w[order]
    cum = np.cumsum(w) / (w.sum() + 1.0)
    hit = np.nonzero(cum >= level / 100 - 1e-12)[0]
    return (float(s[hit[0]]), False) if len(hit) else (float(s[-1]), True)


def nested_q(scores, levels=(50, 80, 90)) -> dict:
    """Finite-sample split-conformal quantiles at nested levels from ONE sorted score set: monotone by construction."""
    from .experiments.conformal import conformal_q
    out, prev = {}, -math.inf
    for L in sorted(levels):
        q, capped = conformal_q(np.asarray(scores, dtype=float), L)
        q = max(q, prev) if math.isfinite(q) else q
        out[str(L)] = q; prev = q
    return out


# ---------------------------------------------------------------- policy v7 (P5a)

def _fit_v7(calibration,data,model,frequency,h,gap,cutoff,all_ids,context):
    from .experiments.conformal import conformal_q
    if (pd.to_datetime(calibration.ds)>=pd.Timestamp(cutoff).tz_localize(None)).any():raise SystemExit('calibration overlaps the untouched holdout')
    if 'available_at' in calibration and (pd.to_datetime(calibration.available_at,utc=True)>pd.Timestamp(cutoff)).any():raise SystemExit('unpublished actual in calibration')
    P=POLICY_V7;level=P['level']
    ids=sorted(all_ids if all_ids is not None else calibration.unique_id.unique())
    mapping=node_map(data,ids);joint=expand(calibration,mapping)
    leaves=calibration[calibration.unique_id.isin(ids)]
    has_native={'lo','hi'}<=set(leaves.columns)
    positive=sorted(s for s,g in leaves.groupby('unique_id') if len(g) and (g.y>0).all() and (g.yhat>0).all())
    pooled=len(positive)>=P['minimum_pool_series'];pool_q={}
    if pooled:
        p=leaves[leaves.unique_id.isin(positive)]
        for step,g in p.groupby('horizon'):pool_q[int(step)]=(quantile(_log_scores(g),level),len(g))
    radii=[]
    for (sid,step),g in leaves.groupby(['unique_id','horizon']):
        sid=str(sid);step=int(step);base={'node':sid,'horizon':step,'kind':'leaf','scores':len(g)}
        if has_native and len(g) and g.lo.notna().all() and g.hi.notna().all() and np.isfinite(g[['lo','hi']].to_numpy(float)).all():
            cover=float(((g.y>=g.lo)&(g.y<=g.hi)).mean())
            radii.append({**base,'form':'native','method':'native','calibration_coverage':round(cover,4)})
            continue
        scores=(g.y-g.yhat).abs().to_numpy(float);scores=scores[np.isfinite(scores)]
        if len(scores)>=P['minimum_series_scores']:
            q,capped=conformal_q(scores,level)
            radii.append({**base,'form':'additive','radius':q,'method':'split_conformal','capped':capped})
        elif pooled and sid in positive and pool_q.get(step,(None,0))[0] is not None:
            q,n=pool_q[step]
            radii.append({**base,'form':'log','log_q':q,'scores':n,'method':'pooled_log_fallback','pool':'positive leaves',
                          'fallback':f'only {len(scores)} own scores (fewer than {P["minimum_series_scores"]})'})
        else:
            radii.append({**base,'form':'additive','radius':quantile(scores,level),'method':'additive_fallback','fallback':True})
    for (node,step),g in joint.groupby(['node','horizon']) if not joint.empty else []:
        node=str(node);step=int(step)
        if node in ids:continue
        if (g.y>0).all() and (g.yhat>0).all():
            radii.append({'node':node,'horizon':step,'form':'log','log_q':quantile(_log_scores(g),level),'scores':len(g),'kind':'aggregate','method':'aggregate_joint_log'})
        else:
            radii.append({'node':node,'horizon':step,'form':'additive','radius':quantile((g.y-g.yhat).abs(),level),'scores':len(g),'kind':'aggregate','method':'aggregate_joint_additive'})
    frozen={'policy':P,'model':model,'frequency':frequency,'horizon':h,'gap':gap,
            'calibration_cutoff':cutoff,'series':ids,'node_map':mapping,'radii':radii,'context':context or {},
            'pool':{'series':positive,'qualified':pooled},
            'hierarchy_sha256':hashlib.sha256((data/'hierarchy.csv').read_bytes()).hexdigest() if (data/'hierarchy.csv').exists() else None}
    digest=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    return {**frozen,'sha256':digest}


def _row_bounds(frame,entries,key='unique_id'):
    out=[]
    for r in frame.itertuples():
        e=entries.get((str(getattr(r,key)),int(r.horizon)))
        lo=getattr(r,'lo',None);hi=getattr(r,'hi',None)
        out.append(bounds(e,float(r.yhat),None if lo is None or pd.isna(lo) else float(lo),None if hi is None or pd.isna(hi) else float(hi)))
    return out


def _apply_leaf_v7(frame,frozen):
    result=frame.copy();entries={(x['node'],x['horizon']):x for x in frozen['radii']}
    b=_row_bounds(result,entries)
    result['lo']=pd.Series([x[0] for x in b],index=result.index,dtype=float);result['hi']=pd.Series([x[1] for x in b],index=result.index,dtype=float)
    result['range_method']=[(entries.get((str(r.unique_id),int(r.horizon))) or {}).get('method','range not available') for r in result.itertuples()]
    return result


def _measure(g,policy):
    alpha=1-policy['level']/100
    n=len(g);coverage=float(g.covered.mean()) if n else None
    score=(g.hi-g.lo)+2/alpha*((g.lo-g.y).clip(lower=0)+(g.y-g.hi).clip(lower=0))
    status='insufficient evidence' if n<policy['minimum_holdout_points'] else 'passed held-out coverage' if policy['coverage_min']<=coverage<=policy['coverage_max'] else 'coverage outside policy'
    return {'n':n,'coverage_pct':round(coverage*100,3) if n else None,'mean_width':round(float((g.hi-g.lo).mean()),6) if n else None,
            'interval_score':round(float(score.mean()),6) if n else None,'status':status}


def _audit_v7(frozen,holdout):
    policy=frozen['policy']
    if (pd.to_datetime(holdout.ds)<pd.Timestamp(frozen['calibration_cutoff']).tz_localize(None)).any():raise SystemExit('holdout overlaps calibration')
    entries={(x['node'],x['horizon']):x for x in frozen['radii']}
    leaf=holdout[holdout.unique_id.isin(frozen['series'])].copy()
    if leaf.empty:return {'status':'insufficient evidence','by_horizon':[],'nodes':[],'by_method':[],'policy':policy,'frozen_sha256':frozen['sha256']}
    b=_row_bounds(leaf,entries);leaf['lo']=[x[0] for x in b];leaf['hi']=[x[1] for x in b]
    leaf['method']=[(entries.get((str(r.unique_id),int(r.horizon))) or {}).get('method','range not available') for r in leaf.itertuples()]
    leaf=leaf.dropna(subset=['lo','hi']);leaf['covered']=(leaf.y>=leaf.lo)&(leaf.y<=leaf.hi);leaf['node']=leaf.unique_id.astype(str)
    joint=expand(holdout,frozen['node_map']);joint=joint[~joint.node.isin(frozen['series'])] if not joint.empty else joint
    if not joint.empty:
        bj=[bounds(entries.get((str(r.node),int(r.horizon))),float(r.yhat)) for r in joint.itertuples()]
        joint=joint.assign(lo=[x[0] for x in bj],hi=[x[1] for x in bj]).dropna(subset=['lo','hi'])
        joint['covered']=(joint.y>=joint.lo)&(joint.y<=joint.hi)
    by_h=[{'horizon':int(step),**_measure(g,policy)} for step,g in leaf.groupby('horizon')]
    by_m=[{'method':str(m),**_measure(g,policy)} for m,g in leaf.groupby('method')]
    nodes=[{'node':str(node),'horizon':int(step),**_measure(g,policy)} for (node,step),g in pd.concat([leaf,joint],ignore_index=True).groupby(['node','horizon'])]
    status='passed held-out coverage' if len(by_h)==frozen['horizon'] and all(x['status']=='passed held-out coverage' for x in by_h) else 'not validated on every horizon'
    methods={}
    for e in frozen['radii']:
        if e.get('kind')=='leaf':methods.setdefault(e['node'],{})[str(e['horizon'])]=e['method']
    return {'status':status,'by_horizon':by_h,'by_method':by_m,'nodes':nodes,'policy':policy,'frozen_sha256':frozen['sha256'],
            'series_methods':methods,'fallback_series':sorted(s for s,m in methods.items() if any('fallback' in v for v in m.values())),
            'scope':'Coverage across leaf series, each with its own method (native interval, per-series split conformal, or a '
                    'labelled pooled/additive fallback); not a per-series guarantee. Aggregate nodes use their own joint '
                    'errors and need their own holdout evidence. No simultaneous-path or future guarantee.'}


# ---------------------------------------------------------------- policy v8 (P5c, 2026-11-13)
# Evidence and the pre-stated selection/qualification rules: docs/forecast/RANGE_CALIBRATION_2026-11-13.md.
# v7 over-covered on the German set (holdout 89.6-97.9 %) because the calibration block (2020-24) was 1.5-1.9x as
# volatile as the holdout, and its qualification test failed a perfectly calibrated range > 99 % of the time while
# its per-series scope could never be reached with two holdout points per series and horizon.

LEVELS_V8 = (50, 80, 90)
POLICY_V8 = {**{k: v for k, v in POLICY_V7.items() if k not in ('method', 'fallback', 'evidence')}, 'version': 8,
             'levels': list(LEVELS_V8),
             # selected by the pre-stated rule (RANGE_CALIBRATION_2026-11-13.md §2) on rq2_calibration_v8_de_manufacturing-
             # e5c9cf1e3f59 and rq2_calibration_v8_m4_monthly-747f6e6c7f1e: eligible on both sets, mean is_s_80 0.995 x v7
             'construction': 'recency_series',
             'scale': 'sigma(series, origin) = mean |y_t - y_(t-m)| over the series last m known periods at the origin '
                      '(m = season), at least m/2 differences, sigma > 0; otherwise the v7 per-series radius (labelled)',
             'recency_half_life': 12,
             'method': 'per leaf series and horizon: the model native interval when every calibration row has one '
                       '(80 % only); otherwise the construction named in "construction" at nested 50/80/90 levels from '
                       'one sorted score set (monotone); v7 fallbacks for series without enough scores',
             'fallback': 'split_conformal (v7 per-series radius) when sigma is undefined at the forecast origin; then '
                         'pooled_log_fallback and additive_fallback as v7 (80 % only)',
             'qualification': {'per_horizon': 'exact two-sided binomial test (minimum likelihood) of coverage = level on '
                                              'n_eff = n / deff points (deff from the calibration block), Holm across '
                                              'horizons, family alpha 0.05, n >= minimum_holdout_points',
                               'per_series': 'same exact test on the series holdout points over all horizons, Holm '
                                             'across series, alpha 0.05; a rejected series is flagged, its ranges are '
                                             'not qualified',
                               'family_alpha': 0.05,
                               'meaning': 'passed = consistent with the nominal level on this holdout (low power with '
                                          'few points), not a guarantee'},
             'evidence': 'docs/forecast/RANGE_CALIBRATION_2026-11-13.md'}
_CONSTRUCTION_METHOD = {'scaled_pooled': 'scaled_conformal', 'scaled_series': 'scaled_series_conformal',
                        'recency_series': 'recency_conformal', 'v7': 'split_conformal'}


def policy_record(version: int) -> dict:
    """The policy dict an evaluation freezes for interval policy `version` (9 default, 8, 7, else the v6 record)."""
    return POLICY_V9 if version >= 9 else POLICY_V8 if version >= 8 else POLICY_V7 if version >= 7 else POLICY


def needs_sigma(version: int, policy: dict | None = None) -> bool:
    """Whether forecast rows need the local scale column: only a v8 contract with a scaled construction."""
    return version >= 8 and str((policy or POLICY_V8).get('construction', '')).startswith('scaled')


def attach_sigma(frame: pd.DataFrame, panel: pd.DataFrame, cal, gap: int, available_by=None) -> pd.DataFrame:
    """Adds column sigma: local_scale of each row's series at that row's origin (NaN when undefined)."""
    out = frame.copy(); out['sigma'] = np.nan
    for o, idx in out.groupby('origin').groups.items():
        s = local_scale(panel, pd.Timestamp(o), cal, gap, available_by)
        out.loc[idx, 'sigma'] = out.loc[idx, 'unique_id'].astype(str).map(s).astype(float).to_numpy()
    return out


def binom_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value (minimum-likelihood method), log-space so large n cannot overflow."""
    if n <= 0:return 1.0
    k = min(max(int(k), 0), int(n))
    lg = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + (i * math.log(p) if i else 0.0) + ((n - i) * math.log1p(-p) if n - i else 0.0)
    logs = [lg(i) for i in range(n + 1)]
    obs = logs[k]
    return float(min(1.0, sum(math.exp(x) for x in logs if x <= obs + 1e-7)))


def holm(pvalues):
    """Holm step-down adjusted p-values, in input order."""
    m = len(pvalues); order = sorted(range(m), key=lambda i: pvalues[i]); adj = [1.0] * m; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvalues[i])); adj[i] = run
    return adj


def design_effect(groups) -> dict:
    """ANOVA intra-class correlation of 0/1 indicators within clusters, clipped to [0, 1]; deff = 1 + (n0 - 1) rho."""
    groups = [np.asarray(g, dtype=float) for g in groups if len(g)]
    k = len(groups); N = int(sum(len(g) for g in groups))
    if k < 2 or N <= k:return {'icc': 0.0, 'cluster_size': float(N / k) if k else 0.0, 'deff': 1.0, 'clusters': k}
    grand = float(np.concatenate(groups).mean())
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - sum(len(g) ** 2 for g in groups) / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    icc = float(min(1.0, max(0.0, (msb - msw) / den))) if den > 0 else 0.0
    return {'icc': round(icc, 6), 'cluster_size': round(float(n0), 4), 'deff': round(1 + (n0 - 1) * icc, 6), 'clusters': k}


def bounds_v8(entry, yhat, lo=None, hi=None, sigma=None):
    """{level: (lo, hi)} and the method actually used for one row."""
    out = {L: (None, None) for L in LEVELS_V8}
    if not entry:return out, 'range not available'
    form = entry.get('form'); method = entry.get('method', 'range not available')
    if form == 'native':
        out[80] = bounds(entry, yhat, lo, hi); return out, method
    levels = None
    if form == 'scaled':
        if sigma is not None and math.isfinite(sigma) and sigma > 0:
            levels = {L: entry['q_levels'].get(str(L)) for L in LEVELS_V8}
            levels = {L: (q * sigma if q is not None and math.isfinite(q) else None) for L, q in levels.items()}
        elif entry.get('fallback_radius_levels'):
            levels = {L: entry['fallback_radius_levels'].get(str(L)) for L in LEVELS_V8}; method = 'split_conformal_scale_fallback'
        else:
            return out, 'range not available'
    elif entry.get('radius_levels'):
        levels = {L: entry['radius_levels'].get(str(L)) for L in LEVELS_V8}
    else:
        out[80] = bounds(entry, yhat); return out, method
    for L, r in levels.items():
        if r is not None and math.isfinite(r):out[L] = (yhat - r, yhat + r)
    return out, method


def _row_bounds_v8(frame, entries, key='unique_id'):
    res = []
    for r in frame.itertuples():
        e = entries.get((str(getattr(r, key)), int(r.horizon)))
        lo = getattr(r, 'lo', None); hi = getattr(r, 'hi', None); sg = getattr(r, 'sigma', None)
        clean = lambda v: None if v is None or pd.isna(v) else float(v)
        res.append(bounds_v8(e, float(r.yhat), clean(lo), clean(hi), clean(sg)))
    return res


def _assign_levels(frame, res):
    out = frame.copy()
    for L in LEVELS_V8:
        lo = pd.Series([b[L][0] for b, _ in res], index=out.index, dtype=float); hi = pd.Series([b[L][1] for b, _ in res], index=out.index, dtype=float)
        if L == 80:out['lo'], out['hi'] = lo, hi
        else:out[f'lo_{L}'], out[f'hi_{L}'] = lo, hi
    out['range_method'] = [m for _, m in res]
    return out


def _fit_v8(calibration, data, model, frequency, h, gap, cutoff, all_ids, context, P=None):
    if (pd.to_datetime(calibration.ds) >= pd.Timestamp(cutoff).tz_localize(None)).any():raise SystemExit('calibration overlaps the untouched holdout')
    if 'available_at' in calibration and (pd.to_datetime(calibration.available_at, utc=True) > pd.Timestamp(cutoff)).any():raise SystemExit('unpublished actual in calibration')
    P = P or POLICY_V8; level = P['level']; minimum = P['minimum_series_scores']; construction = P['construction']
    ids = sorted(all_ids if all_ids is not None else calibration.unique_id.unique())
    mapping = node_map(data, ids); joint = expand(calibration, mapping)
    leaves = calibration[calibration.unique_id.isin(ids)].copy()
    if 'sigma' not in leaves:leaves['sigma'] = np.nan
    leaves['ae'] = (leaves.y - leaves.yhat).abs()
    leaves['sc'] = leaves.ae / leaves.sigma.where(leaves.sigma > 0)
    has_native = {'lo', 'hi'} <= set(leaves.columns)
    positive = sorted(s for s, g in leaves.groupby('unique_id') if len(g) and (g.y > 0).all() and (g.yhat > 0).all())
    pooled = len(positive) >= P['minimum_pool_series']; pool_q = {}
    if pooled:
        p = leaves[leaves.unique_id.isin(positive)]
        for step, g in p.groupby('horizon'):pool_q[int(step)] = (quantile(_log_scores(g), level), len(g))
    scaled_pool = {}
    for step, g in leaves.groupby('horizon'):
        s = g.sc.to_numpy(float); s = s[np.isfinite(s)]
        scaled_pool[int(step)] = (nested_q(s, LEVELS_V8) if len(s) >= minimum else None, int(len(s)))
    ages = {o: i for i, o in enumerate(sorted(leaves.origin.unique(), reverse=True))} if 'origin' in leaves else {}
    radii = []
    for (sid, step), g in leaves.groupby(['unique_id', 'horizon']):
        sid = str(sid); step = int(step); base = {'node': sid, 'horizon': step, 'kind': 'leaf', 'scores': len(g)}
        if has_native and len(g) and g.lo.notna().all() and g.hi.notna().all() and np.isfinite(g[['lo', 'hi']].to_numpy(float)).all():
            cover = float(((g.y >= g.lo) & (g.y <= g.hi)).mean())
            radii.append({**base, 'form': 'native', 'method': 'native', 'calibration_coverage': round(cover, 4)}); continue
        ae = g.ae.to_numpy(float); ok = np.isfinite(ae)
        v7q = nested_q(ae[ok], LEVELS_V8) if ok.sum() >= minimum else None
        entry = None
        if construction == 'scaled_pooled' and scaled_pool.get(step, (None, 0))[0] is not None:
            entry = {**base, 'form': 'scaled', 'q_levels': scaled_pool[step][0], 'pool_scores': scaled_pool[step][1],
                     'method': 'scaled_conformal', **({'fallback_radius_levels': v7q} if v7q else {})}
        elif construction == 'scaled_series':
            sc = g.sc.to_numpy(float); sc = sc[np.isfinite(sc)]
            if len(sc) >= minimum:
                entry = {**base, 'form': 'scaled', 'q_levels': nested_q(sc, LEVELS_V8), 'method': 'scaled_series_conformal',
                         **({'fallback_radius_levels': v7q} if v7q else {})}
        elif construction == 'recency_series' and v7q:
            w = 0.5 ** (g.origin.map(ages).to_numpy(float) / P['recency_half_life'])
            rl, prev = {}, -math.inf
            for L in LEVELS_V8:
                q = max(weighted_conformal_q(ae[ok], w[ok], L)[0], prev); rl[str(L)] = q; prev = q
            entry = {**base, 'form': 'additive', 'radius': rl['80'], 'radius_levels': rl, 'method': 'recency_conformal'}
        if entry is None and v7q:
            entry = {**base, 'form': 'additive', 'radius': v7q['80'], 'radius_levels': v7q, 'method': 'split_conformal'}
        if entry is None:
            scores = ae[ok]
            if pooled and sid in positive and pool_q.get(step, (None, 0))[0] is not None:
                q, n = pool_q[step]
                entry = {**base, 'form': 'log', 'log_q': q, 'scores': n, 'method': 'pooled_log_fallback', 'pool': 'positive leaves',
                         'fallback': f'only {len(scores)} own scores (fewer than {minimum})'}
            else:
                entry = {**base, 'form': 'additive', 'radius': quantile(scores, level), 'method': 'additive_fallback', 'fallback': True}
        radii.append(entry)
    for (node, step), g in joint.groupby(['node', 'horizon']) if not joint.empty else []:
        node = str(node); step = int(step)
        if node in ids:continue
        if (g.y > 0).all() and (g.yhat > 0).all():
            radii.append({'node': node, 'horizon': step, 'form': 'log', 'log_q': quantile(_log_scores(g), level), 'scores': len(g), 'kind': 'aggregate', 'method': 'aggregate_joint_log'})
        else:
            radii.append({'node': node, 'horizon': step, 'form': 'additive', 'radius': quantile((g.y - g.yhat).abs(), level), 'scores': len(g), 'kind': 'aggregate', 'method': 'aggregate_joint_additive'})
    # design effect of the holdout test: correlation of coverage indicators within one (origin, horizon) cross-section
    entries = {(x['node'], x['horizon']): x for x in radii}
    cb = _assign_levels(leaves, _row_bounds_v8(leaves, entries)).dropna(subset=['lo', 'hi'])
    cb['covered'] = (cb.y >= cb.lo) & (cb.y <= cb.hi)
    de = design_effect([g.covered.to_numpy() for _, g in cb.groupby(['origin', 'horizon'])]) if 'origin' in cb and len(cb) else design_effect([])
    de['calibration_coverage_80'] = round(float(cb.covered.mean()), 6) if len(cb) else None
    frozen = {'policy': P, 'model': model, 'frequency': frequency, 'horizon': h, 'gap': gap,
              'calibration_cutoff': cutoff, 'series': ids, 'node_map': mapping, 'radii': radii, 'context': context or {},
              'pool': {'series': positive, 'qualified': pooled}, 'design_effect': de,
              'hierarchy_sha256': hashlib.sha256((data / 'hierarchy.csv').read_bytes()).hexdigest() if (data / 'hierarchy.csv').exists() else None}
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    return {**frozen, 'sha256': digest}


def _apply_leaf_v8(frame, frozen):
    entries = {(x['node'], x['horizon']): x for x in frozen['radii']}
    return _assign_levels(frame, _row_bounds_v8(frame, entries))


def _exact_test(k, n, level, deff):
    n_eff = n / max(deff, 1.0); k_eff = round(k / n * n_eff) if n else 0
    return {'n_eff': round(n_eff, 3), 'k_eff': int(k_eff), 'p_value': round(binom_two_sided(k_eff, int(round(n_eff)), level / 100), 8)}


def _audit_v8(frozen, holdout):
    policy = frozen['policy']; L = policy['level']; alpha = policy['qualification']['family_alpha']
    if (pd.to_datetime(holdout.ds) < pd.Timestamp(frozen['calibration_cutoff']).tz_localize(None)).any():raise SystemExit('holdout overlaps calibration')
    entries = {(x['node'], x['horizon']): x for x in frozen['radii']}
    leaf = holdout[holdout.unique_id.isin(frozen['series'])].copy()
    base = {'policy': policy, 'frozen_sha256': frozen['sha256'], 'design_effect': frozen.get('design_effect')}
    if leaf.empty:return {'status': 'insufficient evidence', 'by_horizon': [], 'nodes': [], 'by_method': [], 'series_tests': [], 'series_flags': [], **base}
    leaf = _assign_levels(leaf, _row_bounds_v8(leaf, entries)).rename(columns={'range_method': 'method'})
    leaf = leaf.dropna(subset=['lo', 'hi']); leaf['covered'] = (leaf.y >= leaf.lo) & (leaf.y <= leaf.hi); leaf['node'] = leaf.unique_id.astype(str)
    for lv in (50, 90):
        ok = leaf[f'lo_{lv}'].notna() & leaf[f'hi_{lv}'].notna()
        leaf[f'covered_{lv}'] = np.where(ok, (leaf.y >= leaf[f'lo_{lv}']) & (leaf.y <= leaf[f'hi_{lv}']), np.nan)
    joint = expand(holdout, frozen['node_map']); joint = joint[~joint.node.isin(frozen['series'])] if not joint.empty else joint
    if not joint.empty:
        bj = [bounds(entries.get((str(r.node), int(r.horizon))), float(r.yhat)) for r in joint.itertuples()]
        joint = joint.assign(lo=[x[0] for x in bj], hi=[x[1] for x in bj]).dropna(subset=['lo', 'hi'])
        joint['covered'] = (joint.y >= joint.lo) & (joint.y <= joint.hi)
    deff = float((frozen.get('design_effect') or {}).get('deff') or 1.0)
    by_h = []
    for step, g in leaf.groupby('horizon'):
        m = _measure(g, policy); k = int(g.covered.sum())
        by_h.append({'horizon': int(step), **m, 'covered': k, **_exact_test(k, len(g), L, deff),
                     **{f'coverage_{lv}_pct': (round(float(np.nanmean(g[f'covered_{lv}'])) * 100, 3) if g[f'covered_{lv}'].notna().any() else None) for lv in (50, 90)}})
    adj = holm([x['p_value'] for x in by_h])
    for x, a in zip(by_h, adj):
        x['p_holm'] = round(a, 8)
        if x['n'] < policy['minimum_holdout_points']:x['status'] = 'insufficient evidence'
        elif a <= alpha:x['status'] = 'coverage outside policy'; x['direction'] = 'over-covers' if x['coverage_pct'] > L else 'under-covers'
        else:x['status'] = 'passed held-out coverage'
    tests = []
    for sid, g in leaf.groupby('node'):
        k = int(g.covered.sum()); n = len(g)
        tests.append({'series': str(sid), 'n': n, 'covered': k, 'coverage_pct': round(k / n * 100, 3), 'p_value': round(binom_two_sided(k, n, L / 100), 8)})
    for x, a in zip(tests, holm([t['p_value'] for t in tests])):
        x['p_holm'] = round(a, 8); x['flagged'] = bool(a <= alpha)
        if x['flagged']:x['direction'] = 'over-covers' if x['coverage_pct'] > L else 'under-covers'
    by_m = [{'method': str(m), **_measure(g, policy)} for m, g in leaf.groupby('method')]
    nodes = [{'node': str(node), 'horizon': int(step), **_measure(g, policy)} for (node, step), g in pd.concat([leaf, joint], ignore_index=True).groupby(['node', 'horizon'])]
    status = 'passed held-out coverage' if len(by_h) == frozen['horizon'] and all(x['status'] == 'passed held-out coverage' for x in by_h) else 'not validated on every horizon'
    methods = {}
    for e in frozen['radii']:
        if e.get('kind') == 'leaf':methods.setdefault(e['node'], {})[str(e['horizon'])] = e['method']
    by_level = [{'level': lv, 'coverage_pct': round(float(np.nanmean(leaf[c])) * 100, 3) if leaf[c].notna().any() else None,
                 'n': int(leaf[c].notna().sum())} for lv, c in ((50, 'covered_50'), (80, 'covered'), (90, 'covered_90'))]
    return {'status': status, 'by_horizon': by_h, 'by_method': by_m, 'by_level': by_level, 'nodes': nodes, **base,
            'series_methods': methods, 'series_tests': tests, 'series_flags': sorted(t['series'] for t in tests if t['flagged']),
            'fallback_series': sorted(s for s, m in methods.items() if any('fallback' in v for v in m.values())),
            'qualification': policy['qualification'],
            'scope': 'Per horizon: an exact binomial test of the pooled leaf coverage against the nominal level on the '
                     'design-effect sample, Holm across horizons (family alpha 0.05); per series: the same test, Holm '
                     'across series. Passed means consistent with the nominal level on this holdout, which with few '
                     'points has little power; it is not a per-series or future guarantee. Aggregate nodes use their '
                     'own joint errors and need their own holdout evidence.'}


def _issue_ranges_v8(fc, frozen, report, data):
    ids = set(fc.unique_id.unique())
    if ids != set(frozen['series']):raise SystemExit('uncertainty population changed; evaluate and approve the new series first')
    hierarchy = hashlib.sha256((data / 'hierarchy.csv').read_bytes()).hexdigest() if (data / 'hierarchy.csv').exists() else None
    if hierarchy != frozen['hierarchy_sha256']:raise SystemExit('hierarchy changed since calibration; evaluate and approve the new tree first')
    entries = {(x['node'], x['horizon']): x for x in frozen['radii']}
    node_evidence = {(x['node'], x['horizon']): x for x in report.get('nodes', [])}
    pooled = {x['horizon']: x for x in report.get('by_horizon', [])}
    flagged = set(report.get('series_flags', []))
    rows = []
    for row in fc[fc.horizon > 0].to_dict('records'):
        for node in frozen['node_map'][row['unique_id']]:rows.append({**row, 'node': node})
    val = lambda v: None if v is None or pd.isna(v) else float(v)
    result = []
    for (node, ds, step), g in pd.DataFrame(rows).groupby(['node', 'ds', 'horizon']):
        expected = sum(node in v for v in frozen['node_map'].values())
        if g.unique_id.nunique() != expected:continue
        point = float(g.yhat.sum()); entry = entries.get((node, int(step))); extra = {}
        if node in ids:
            r = g.iloc[0]; lo, hi = val(r.get('lo')), val(r.get('hi'))
            extra = {f'{s}_{lv}': val(r.get(f'{s}_{lv}')) for lv in (50, 90) for s in ('lo', 'hi')}
            method = r.get('range_method') or (entry or {}).get('method', 'range not available')
            scope = 'pooled leaf' if pooled.get(int(step), {}).get('status') == 'passed held-out coverage' and node not in flagged and lo is not None else 'not validated'
        else:
            lo, hi = bounds(entry, point); method = (entry or {}).get('method', 'range not available')
            extra = {f'{s}_{lv}': None for lv in (50, 90) for s in ('lo', 'hi')}
            scope = 'node' if node_evidence.get((node, int(step)), {}).get('status') == 'passed held-out coverage' else 'not validated'
        result.append({'node': node, 'period': str(pd.Timestamp(ds).date()), 'horizon': int(step), 'forecast': point,
                       'lo': lo, 'hi': hi, 'level': frozen['policy']['level'], 'validation_scope': scope,
                       'calibration_sha256': frozen['sha256'], 'method': method, **extra})
    return pd.DataFrame(result)


# ---------------------------------------------------------------- policy v9 (item 12, 2026-11-13)
# Evidence and the pre-stated rule: docs/forecast/RANGE_CALIBRATION_2026-11-13.md sections 8-10. v8 as issued sized the
# range on errors that end where the holdout begins (about 24 months stale on the German run). Selected on prequential
# development evidence (latest_recency: 80 % coverage 0.788 German / 0.829 M4, interval score 0.922 x v8-as-issued):
# the same recency-weighted per-series construction, refitted at issue time on the most recent errors whose targets
# are published, including those made over the holdout period. The range verdict shown to users is the PREQUENTIAL
# record (every scored point was forecast and ranged before its target was known), not the holdout the radius saw.

POLICY_V9 = {**{k: v for k, v in POLICY_V8.items() if k not in ('qualification', 'evidence')}, 'version': 9,
             'calibration_timing': 'issue time: per series and horizon, the recency-weighted radius (half-life 12 origins) '
                                   'is refitted on the 36 most recent origins whose target is published by the end of the '
                                   'evaluated data, including the errors made over the holdout period; the holdout test '
                                   'itself still uses the radius frozen before the holdout',
             'qualification': {'record': 'prequential',
                               'per_horizon': 'rolling out-of-sample record: at every evaluated origin the range is built '
                                              'only from errors whose targets were published by that origin, then scored '
                                              'on its target; exact two-sided binomial test of coverage = level on n_eff = '
                                              'n / deff points (deff from the record cross-sections), Holm across horizons, '
                                              'family alpha 0.05, n >= minimum_holdout_points',
                               'per_series': 'same exact test on the series record over all horizons, Holm across series, '
                                             'alpha 0.05; a rejected series is flagged, its ranges are not qualified',
                               'family_alpha': 0.05,
                               'meaning': 'passed = the observed record is consistent with the nominal level (low power when '
                                          'the effective sample is small); the record is shown with its size everywhere'},
             'evidence': 'docs/forecast/RANGE_CALIBRATION_2026-11-13.md'}
DEFAULT_POLICY = POLICY_V9


def _v9(frozen):return frozen.get('policy', {}).get('version', 4) >= 9


def _recency_levels(ae, ages, P):
    ae = np.asarray(ae, dtype=float); ok = np.isfinite(ae)
    if ok.sum() < P['minimum_series_scores']:return None
    w = 0.5 ** (np.asarray(ages, dtype=float) / P['recency_half_life'])
    out, prev = {}, -math.inf
    for L in LEVELS_V8:
        q = max(weighted_conformal_q(ae[ok], w[ok], L)[0], prev); out[str(L)] = q; prev = q
    return out


def _latest_pool(fm, window):
    keep = sorted(fm.origin.unique())[-window:]
    pool = fm[fm.origin.isin(keep)]
    ages = {o: i for i, o in enumerate(sorted(keep, reverse=True))}
    return pool.assign(age=pool.origin.map(ages))


def _rows(rows):
    r = rows[['unique_id', 'origin', 'horizon', 'ds', 'y', 'yhat', 'available_at']].copy()
    r['origin'] = pd.to_datetime(r.origin); r['ds'] = pd.to_datetime(r.ds); r['available_at'] = pd.to_datetime(r.available_at, utc=True)
    r['unique_id'] = r.unique_id.astype(str); r['horizon'] = r.horizon.astype(int)
    return r[r.y.notna() & r.yhat.notna()].assign(ae=lambda x: (x.y - x.yhat).abs())


def _window(P, frequency):
    w = P['calibration_windows']
    return int(w.get(frequency, max(w.values()))) if isinstance(w, dict) else int(w)


def prequential_v9(rows: pd.DataFrame, cutoff_of, policy: dict | None = None, frequency: str = 'monthly') -> pd.DataFrame:
    """Rolling out-of-sample ranges: for every (horizon, origin) the per-series recency-weighted radius is built from the
    rows with origin < o and target published by cutoff_of(o) (latest `calibration_windows` origins), then applied to
    that origin's rows. Rows whose series has fewer than minimum_series_scores usable errors get no range (not scored)."""
    P = policy or POLICY_V9
    window = _window(P, frequency)
    r = _rows(rows); out = []
    for step, fm in r.groupby('horizon'):
        for o in sorted(fm.origin.unique()):
            past = fm[(fm.origin < o) & (fm.available_at <= cutoff_of(o))]
            if past.empty:continue
            pool = {s: g for s, g in _latest_pool(past, window).groupby('unique_id')}
            cur = fm[fm.origin == o].copy()
            levels = [(_recency_levels(pool[s].ae, pool[s].age, P) if s in pool else None) for s in cur.unique_id]
            for L in LEVELS_V8:
                rad = np.array([np.nan if lv is None else lv[str(L)] for lv in levels], dtype=float)
                cur[f'lo_{L}'], cur[f'hi_{L}'] = cur.yhat - rad, cur.yhat + rad
            out.append(cur.dropna(subset=['lo_80', 'hi_80']))
    cols = ['unique_id', 'origin', 'horizon', 'ds', 'y', 'yhat'] + [f'{s}_{L}' for L in LEVELS_V8 for s in ('lo', 'hi')]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def record_v9(scored: pd.DataFrame, policy: dict, horizon: int) -> dict:
    """The prequential record as the range verdict: per horizon and per series exact tests (as v8's holdout test, on the
    record's own design effect), Holm-corrected. Statuses use the engine's existing words."""
    P = policy; L = P['level']; alpha = P['qualification']['family_alpha']
    if scored.empty:
        return {'record': 'prequential', 'status': 'insufficient evidence', 'by_horizon': [], 'by_level': [], 'series_tests': [],
                'series_flags': [], 'summary': {'n': 0, 'covered': 0, 'coverage_pct': None}}
    g0 = scored.assign(lo=scored.lo_80, hi=scored.hi_80)
    g0['covered'] = (g0.y >= g0.lo) & (g0.y <= g0.hi)
    for lv in (50, 90):g0[f'covered_{lv}'] = (g0.y >= g0[f'lo_{lv}']) & (g0.y <= g0[f'hi_{lv}'])
    de = design_effect([g.covered.to_numpy() for _, g in g0.groupby(['origin', 'horizon'])])
    deff = float(de.get('deff') or 1.0)
    by_h = []
    for step, g in g0.groupby('horizon'):
        m = _measure(g, P); k = int(g.covered.sum())
        by_h.append({'horizon': int(step), **m, 'covered': k, **_exact_test(k, len(g), L, deff),
                     **{f'coverage_{lv}_pct': round(float(g[f'covered_{lv}'].mean()) * 100, 3) for lv in (50, 90)},
                     'origins': int(g.origin.nunique()), 'from_target': str(g.ds.min().date()), 'to_target': str(g.ds.max().date())})
    for x, a in zip(by_h, holm([x['p_value'] for x in by_h])):
        x['p_holm'] = round(a, 8)
        if x['n'] < P['minimum_holdout_points']:x['status'] = 'insufficient evidence'
        elif a <= alpha:x['status'] = 'coverage outside policy'; x['direction'] = 'over-covers' if x['coverage_pct'] > L else 'under-covers'
        else:x['status'] = 'passed held-out coverage'
    tests = []
    for sid, g in g0.groupby('unique_id'):
        k = int(g.covered.sum()); n = len(g)
        tests.append({'series': str(sid), 'n': n, 'covered': k, 'coverage_pct': round(k / n * 100, 3), **_exact_test(k, n, L, deff)})
    for x, a in zip(tests, holm([t['p_value'] for t in tests])):
        x['p_holm'] = round(a, 8); x['flagged'] = bool(a <= alpha)
        if x['flagged']:x['direction'] = 'over-covers' if x['coverage_pct'] > L else 'under-covers'
    status = 'passed held-out coverage' if len(by_h) == horizon and all(x['status'] == 'passed held-out coverage' for x in by_h) else 'not validated on every horizon'
    n, k = len(g0), int(g0.covered.sum())
    by_level = [{'level': lv, 'coverage_pct': round(float(g0[c].mean()) * 100, 3), 'n': n} for lv, c in ((50, 'covered_50'), (80, 'covered'), (90, 'covered_90'))]
    return {'record': 'prequential', 'status': status, 'by_horizon': by_h, 'by_level': by_level, 'design_effect': de,
            'series_tests': tests, 'series_flags': sorted(t['series'] for t in tests if t['flagged']),
            'summary': {'n': n, 'covered': k, 'coverage_pct': round(k / n * 100, 3), 'level': L,
                        'n_eff': round(n / max(deff, 1.0), 3), 'origins': int(g0.origin.nunique()),
                        'from_target': str(g0.ds.min().date()), 'to_target': str(g0.ds.max().date()),
                        'mean_width': round(float((g0.hi - g0.lo).mean()), 6),
                        'text': f"held {k / n * 100:.1f}% of {n} past targets, nominal {L}%"}}


def issue_calibration_v9(rows: pd.DataFrame, frozen: dict, issue_cutoff) -> dict:
    """Issue-time radii: per leaf series and horizon, the recency-weighted radius on the latest origins whose targets are
    published by `issue_cutoff` (every error observed by then, holdout period included). A series without enough
    errors keeps its entry frozen before the holdout (labelled). Aggregate entries are kept as frozen."""
    P = frozen['policy']; window = _window(P, frozen['frequency'])
    r = _rows(rows); r = r[r.available_at <= pd.Timestamp(issue_cutoff)]
    frozen_entries = {(x['node'], x['horizon']): x for x in frozen['radii']}
    radii, through, used = [], {}, {}
    for step, fm in r.groupby('horizon'):
        pool = _latest_pool(fm, window); through[str(int(step))] = str(pool.ds.max().date())
        used[str(int(step))] = [str(pd.Timestamp(o).date()) for o in sorted(pool.origin.unique())]
        for sid, g in pool.groupby('unique_id'):
            if sid not in frozen['series']:continue
            lv = _recency_levels(g.ae, g.age, P)
            if lv is not None:
                radii.append({'node': sid, 'horizon': int(step), 'kind': 'leaf', 'form': 'additive', 'radius': lv['80'],
                              'radius_levels': lv, 'method': 'recency_conformal', 'scores': int(len(g)),
                              'calibrated_through': str(g.ds.max().date())})
    have = {(x['node'], x['horizon']) for x in radii}
    for key, e in sorted(frozen_entries.items()):
        if key not in have:
            radii.append({**e, **({'issue_fallback': 'radius frozen before the holdout (too few later errors)'} if e.get('kind') == 'leaf' else {})})
    radii = sorted(radii, key=lambda x: (x['node'], x['horizon']))
    body = {'frozen_sha256': frozen['sha256'], 'issue_cutoff': str(pd.Timestamp(issue_cutoff)), 'radii': radii,
            'calibrated_through': through, 'origins': used}
    return {**body, 'sha256': hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def issue_contract_v9(frozen: dict, issue: dict) -> dict:
    """The contract the issue applies: the frozen contract with the issue-time radii (hash-checked)."""
    body = {k: v for k, v in issue.items() if k != 'sha256'}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != issue['sha256'] or issue['frozen_sha256'] != frozen['sha256']:
        raise SystemExit('issue-time calibration differs from the approved evaluation')
    return {**frozen, 'radii': issue['radii'], 'issue_sha256': issue['sha256']}


def _issue_ranges_v9(fc, contract, report, data):
    out = _issue_ranges_v8(fc, contract, report, data)
    if out.empty:return out
    rec = {x['horizon']: x for x in report.get('by_horizon', [])}
    out['calibration_sha256'] = contract.get('issue_sha256', contract['sha256'])
    out['range_record'] = report.get('record', 'holdout')
    out['record_coverage_pct'] = [rec.get(int(h), {}).get('coverage_pct') for h in out.horizon]
    out['record_n'] = [rec.get(int(h), {}).get('n') for h in out.horizon]
    return out

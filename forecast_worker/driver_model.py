"""Direct, point-in-time driver regression competing with the frozen simple forecast.

At every origin, feature selection and scaling use published training records only.
Each horizon has its own ridge fit. No realised future indicator values are consumed.
Unsupported series/horizons keep the declared base forecast and are recorded as such.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from functools import lru_cache
from scipy.stats import pearsonr
from .drivers import _fdr

POLICY={'version':1,'name':'driver_direct','ridge_alpha':1.0,'minimum_training_pairs':30,
        'max_lag':6,'max_features':3,'q_max':.05,'minimum_uplift':.05,'minimum_active_holdout_points':30,
        'features':'published monthly indicator differences known at the origin; no future predictor values',
        'control':'half-window shifted training features; same point-in-time prediction features',
        'causal':False}


class Features:
    def __init__(self,frame,allowed=None):
        self.cache={};self.groups={}
        need={'indicator_id','period','available_at','value','source','license'}
        if frame.empty or not need<=set(frame):return
        frame=frame.copy();frame['period']=pd.to_datetime(frame.period).dt.to_period('M')
        frame['available_at']=pd.to_datetime(frame.available_at,utc=True,format='ISO8601')
        frame['value']=pd.to_numeric(frame.value)
        if not np.isfinite(frame.value).all() or frame[['source','license']].isna().any().any():raise SystemExit('driver observations need finite values, source and licence')
        if frame.duplicated(['indicator_id','period','available_at']).any():raise SystemExit('duplicate driver vintage')
        for name,g in frame.groupby('indicator_id'):
            if allowed is None or name in allowed:self.groups[str(name)]=g.sort_values('available_at')
        self.names=[f'{name}::{lag}' for name in sorted(self.groups) for lag in range(1,POLICY['max_lag']+1)]

    def at(self,cutoff):
        key=str(cutoff)
        if key in self.cache:return self.cache[key]
        month=pd.Timestamp(cutoff).tz_localize(None).to_period('M');values={}
        for name,g in self.groups.items():
            known=g[g.available_at<=cutoff].drop_duplicates('period',keep='last').set_index('period').value
            for lag in range(1,POLICY['max_lag']+1):
                a,b=month-lag,month-lag-1
                values[f'{name}::{lag}']=float(known[a]-known[b]) if a in known and b in known else np.nan
        self.cache[key]=values
        return values


def ridge(x,y,xnew):
    mean=x.mean(axis=0);scale=x.std(axis=0);scale=np.where(scale>1e-9,scale,1.0)
    z=(x-mean)/scale;center=float(y.mean())
    coef=np.linalg.solve(z.T@z+POLICY['ridge_alpha']*np.eye(z.shape[1]),z.T@(y-center))
    return center+((xnew-mean)/scale)@coef


def augment(base,panel,indicators,cal,gap,available_by=None,allowed=None,control=False):
    """Absolute direct target = last known y + fitted change; no residual built from future baseline fits."""
    if cal.name!='monthly' or indicators.empty:return base.copy(),[]
    features=Features(indicators,allowed)
    if not features.groups:return base.copy(),[]
    output=base.reset_index(drop=True).copy();output['model']='driver_placebo' if control else 'driver_direct';evidence=[]
    for (sid,origin),points in output.groupby(['unique_id','origin']):
        cutoff=pd.Timestamp(available_by) if available_by is not None else pd.Timestamp(origin+cal.periods(gap+1),tz='UTC')
        history=panel[(panel.unique_id==sid)&(~panel.imputed)&(~panel.stockout)&panel.available_at.notna()]
        known=history[(history.available_at<=cutoff)&(history.ds<=origin)].sort_values('ds')
        if len(known)<POLICY['minimum_training_pairs']+12:continue
        history_by_date=history.set_index('ds')
        @lru_cache(maxsize=256)
        def target_features(at):
            latest=at.tz_localize(None)-cal.periods(gap+1)
            past=history[(history.available_at<=at)&(history.ds<=latest)].sort_values('ds')
            if len(past)<13:return None
            last=float(past.y.iloc[-1]);trend=last-float(past.y.iloc[-2])
            return last,trend,past
        for index,point in points.iterrows():
            h=int(point.horizon)
            if h<=0:continue
            current=target_features(cutoff)
            if current is None:continue
            last,trend,past=current
            target=pd.Timestamp(point.ds)
            same=past[past.ds.dt.month==target.month]
            season=float(same.y.iloc[-1])-last if len(same) else 0.0
            now=features.at(cutoff);training=[]
            # Bounded recent origins. Targets must already have arrived at the current fitting cutoff.
            for historical_origin in known.ds.iloc[-160:]:
                at=pd.Timestamp(historical_origin+cal.periods(gap+1),tz='UTC')
                future=historical_origin+cal.periods(gap+h)
                if future not in history_by_date.index:continue
                actual=history_by_date.loc[future]
                if actual.available_at>cutoff or future>=cutoff.tz_localize(None):continue
                data=target_features(at)
                if data is None:continue
                old,change,oldpast=data;seasonal=oldpast[oldpast.ds.dt.month==future.month]
                seasonal=float(seasonal.y.iloc[-1])-old if len(seasonal) else 0.0
                training.append((float(actual.y)-old,[change,seasonal],features.at(at)))
            if len(training)<POLICY['minimum_training_pairs']:continue
            base_x=np.array([r[1] for r in training]);y=np.array([r[0] for r in training])
            residual=y-ridge(base_x,y,base_x)
            eligible=[]
            for name in features.names:
                x=np.array([r[2].get(name,np.nan) for r in training])
                valid=np.isfinite(x)
                if valid.sum()<POLICY['minimum_training_pairs'] or not np.isfinite(now.get(name,np.nan)) or np.std(x[valid])<1e-9 or np.std(residual[valid])<1e-9:continue
                correlation,pvalue=pearsonr(x[valid],residual[valid]);eligible.append((name,float(pvalue),float(correlation)))
            if not eligible:continue
            q=_fdr([x[1] for x in eligible]);chosen=sorted([(x[0],qv,x[2]) for x,qv in zip(eligible,q) if qv<=POLICY['q_max']],key=lambda x:x[1])[:POLICY['max_features']]
            if not chosen:continue
            names=[x[0] for x in chosen];external=np.array([[r[2].get(n,np.nan) for n in names] for r in training]);valid=np.isfinite(external).all(axis=1)
            if valid.sum()<POLICY['minimum_training_pairs']:continue
            if control:external=np.roll(external,max(1,len(external)//2),axis=0);valid=np.isfinite(external).all(axis=1)
            x=np.column_stack([base_x,external]);xnew=np.array([trend,season,*[now[n] for n in names]])
            predicted=float(last+ridge(x[valid],y[valid],xnew))
            if not np.isfinite(predicted):continue
            output.loc[index,'yhat']=predicted
            # Native base intervals do not describe this model; a separate chronological calibration supplies them.
            output.loc[index,['lo','hi']]=np.nan
            evidence.append({'series_id':str(sid),'origin':str(pd.Timestamp(origin).date()),'horizon':h,'pairs':int(valid.sum()),
                             'features':[{'name':n,'q_value':float(qv),'correlation':corr} for n,qv,corr in chosen],
                             'known_by':cutoff.isoformat(),'causal':False})
    return output,evidence


def evidence(candidate,base,control,active):
    keys=['unique_id','origin','ds','horizon']
    joined=candidate[keys+['yhat','y']].merge(base[keys+['yhat']],on=keys,suffixes=('','_base')).merge(control[keys+['yhat']],on=keys).rename(columns={'yhat_y':'yhat_control','yhat_x':'yhat'})
    if joined.empty:return {'eligible':False,'reason':'No comparable held-out driver forecasts.'}
    error=float((joined.y-joined.yhat).abs().mean());simple=float((joined.y-joined.yhat_base).abs().mean());placebo=float((joined.y-joined.yhat_control).abs().mean())
    uplift=(1-error/simple) if simple else 0
    active_keys={(str(r['series_id']),r['origin'],r['horizon']) for r in active}
    active_count=sum((str(r.unique_id),str(pd.Timestamp(r.origin).date()),int(r.horizon)) in active_keys for r in joined.itertuples())
    passed=active_count>=POLICY['minimum_active_holdout_points'] and uplift>=POLICY['minimum_uplift'] and error<placebo*(1-POLICY['minimum_uplift'])
    return {'eligible':passed,'points':len(joined),'active_points':active_count,'mae':error,'base_mae':simple,'control_mae':placebo,'uplift_pct':100*uplift,
            'reason':'Held-out uplift and shifted control passed.' if passed else 'Driver model failed minimum active evidence, uplift or shifted-control gate.',
            'policy':POLICY,'causal':False}

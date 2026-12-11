"""Score immutable issued versions only when an actual has arrived. Never fill a future actual."""
from pathlib import Path
import pandas as pd


def measures(frame):
    if frame.empty:
        return {'n':0,'mae':None,'bias':None,'wape_pct':None,'coverage_pct':None}
    err=frame['forecast']-frame['actual']
    denominator=frame['actual'].abs().sum()
    ranged=frame.dropna(subset=['lo','hi'])
    return {'n':len(frame),'mae':round(float(err.abs().mean()),4),'bias':round(float(err.mean()),4),
            'wape_pct':round(float(err.abs().sum()/denominator*100),4) if denominator else None,
            'coverage_pct':round(float(((ranged.actual>=ranged.lo)&(ranged.actual<=ranged.hi)).mean()*100),4) if len(ranged) else None}


def drift_signal(frame):
    rates=[]
    for period,g in frame.groupby('period'):
        denominator=g.actual.abs().sum()
        if denominator:
            rates.append((str(period),float((g.forecast-g.actual).abs().sum()/denominator*100)))
    rates.sort()
    if len(rates)<6:return {'status':'waiting for 6 actual periods','periods':len(rates),'previous_wape_pct':None,'recent_wape_pct':None}
    previous=sum(v for _,v in rates[-6:-3])/3;recent=sum(v for _,v in rates[-3:])/3
    flag=recent>=previous*1.5 and recent-previous>=1
    return {'status':'review rising error' if flag else 'no rising-error flag','periods':len(rates),
            'previous_wape_pct':round(previous,4),'recent_wape_pct':round(recent,4),
            'rule':'Latest 3 actual periods versus previous 3. Flag >=50% and >=1 percentage point higher WAPE. Diagnostic only; no automatic retraining.'}


def monitor(history, data:Path, now=None):
    cutoff=pd.Timestamp(now or pd.Timestamp.now(tz='UTC'))
    actual=history.copy()
    if 'available_at' in actual:
        actual=actual[pd.to_datetime(actual['available_at'],utc=True,format='ISO8601',errors='raise')<=cutoff]
    actual=actual[['series_id','period','actual']]
    versions=[];frames=[]
    for p in sorted([*data.glob('archived_forecast_*.csv'),*data.glob('issued_forecast.csv')]):
        f=pd.read_csv(p,dtype={'series_id':str}).rename(columns={'target_week':'period','yhat':'forecast'})
        f=f[f.horizon>0].copy(); f['period']=pd.to_datetime(f.period).dt.strftime('%Y-%m-%d')
        if f.duplicated(['series_id','period']).any():raise SystemExit('duplicate targets in an issued version')
        matched=f.merge(actual,on=['series_id','period'],how='inner',validate='one_to_one')
        versions.append({'file':p.name,'issued_at':str(f.issued_at.iloc[0]),'model':str(f.model.iloc[0]),
                         'horizon':int(f.horizon.max()),'pending':len(f)-len(matched),**measures(matched),
                         'drift':drift_signal(matched),'by_horizon':[{'horizon':int(h),**measures(g)} for h,g in matched.groupby('horizon')]})
        frames.append((str(f.issued_at.iloc[0]),f))
    versions.sort(key=lambda x:x['issued_at'],reverse=True);frames.sort(key=lambda x:x[0])
    revisions=[]
    for (old_at,old),(new_at,new) in zip(frames,frames[1:]):
        common=old.merge(new,on=['series_id','period'],suffixes=('_old','_new'),validate='one_to_one')
        revisions.append({'previous':old_at,'current':new_at,'common_targets':len(common),
                          'previous_total':round(float(common.forecast_old.sum()),4) if len(common) else None,
                          'current_total':round(float(common.forecast_new.sum()),4) if len(common) else None,
                          'delta':round(float((common.forecast_new-common.forecast_old).sum()),4) if len(common) else None})
    return {'as_of':cutoff.isoformat(),'versions':versions,'revisions':revisions,
            'actual_policy':'Latest uploaded actual version, restricted to available_at <= analysis time. Future targets remain pending.',
            'interval_status':'Observed coverage only; intervals remain unvalidated. No claim of calibrated future coverage.'}


def interval_evidence(data:Path, selected:str|None):
    path=data/'evaluation_forecasts.csv'
    if not path.exists() or not selected:return []
    frame=pd.read_csv(path)
    frame=frame[(frame['split']=='holdout')&(frame['model']==selected)].rename(columns={'y':'actual','yhat':'forecast'})
    return [{'horizon':int(h),**measures(g),'status':'unvalidated; small sample' if len(g)<30 else 'observed only; unvalidated'} for h,g in frame.groupby('horizon')]

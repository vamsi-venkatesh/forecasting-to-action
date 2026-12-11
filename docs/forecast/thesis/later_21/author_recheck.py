# Author's own recompute for P16 (separate code): error and capacity cost from forecasts.parquet
import pandas as pd, numpy as np, sys
R=sys.argv[1]; s0,s1=pd.Timestamp(sys.argv[2]),pd.Timestamp(sys.argv[3])
f=pd.read_parquet(R+'/forecasts.parquet'); print(f.columns.tolist(), len(f), f.method.unique().tolist()[:20])
f['ds']=pd.to_datetime(f.ds); f['day']=f.ds.dt.normalize() if 'd' not in f else f.ds.dt.normalize()
# hour column: 'hour' 1..24 ; a day's hour 24 may carry the next date in ds -> use the run's day index if present
if 'd' in f: f['dayi']=f.d
else: f['dayi']=(f.day-f.day.min()).dt.days
f['ok']=np.isfinite(f.y)&(f.y>0)
day0=f.groupby('dayi').ds.min().dt.normalize(); f['date']=f.dayi.map(day0)
sc=f[(f.date>=s0)&(f.date<=s1)&f.ok]
mape=sc.assign(ape=(sc.y-sc.yhat).abs()/sc.y).groupby(['method','zone']).ape.mean().unstack()*100
mae=sc.assign(ae=(sc.y-sc.yhat).abs()).groupby(['method','zone']).ae.mean().unstack()
print(mape.round(2).to_string())
H=mae.loc['lgbm:H']
zs=[z for z in mae.columns]
def pct(a,zones): return 100*(mae.loc[a,zones]/1).mean()
# scaled error needs the in-sample scale; compare ratio of zone-mean scaled errors using the run's per-zone scale from errors file
E=pd.read_csv(R+'/errors_zone_day.csv'); print(E.columns.tolist())
# cost, ratio 3: own implementation
out={}
for (z,m),g in f.groupby(['zone','method']):
    if m not in ('lgbm:H','lgbm:H+T','lgbm:H+Tlag','lgbm:H+Tsim4','lgbm:H+T~perm'): continue
    g=g.sort_values(['dayi','hour']); days=np.sort(g.dayi.unique())
    F=g.yhat.values.reshape(-1,24); Y=g.y.values.reshape(-1,24); ok=g.ok.values.reshape(-1,24); dates=g.date.values.reshape(-1,24)[:,0]
    rel=np.where(ok&(F>0), Y/np.where(F>0,F,np.nan)-1, np.nan)
    tot={1.0:0.0,3.0:0.0,10.0:0.0}; cov={1.0:[],3.0:[],10.0:[]}
    for k in range(len(days)):
        if not (s0<=pd.Timestamp(dates[k])<=s1): continue
        for b in range(4):
            pool=rel[:k, b*6:(b+1)*6]; pool=pool[np.isfinite(pool)]
            for r in tot:
                q=np.quantile(pool, r/(1+r)); cap=np.maximum(F[k,b*6:(b+1)*6],0)*(1+q); y=Y[k,b*6:(b+1)*6]; v=ok[k,b*6:(b+1)*6]
                tot[r]+=float((np.maximum(cap-y,0)+r*np.maximum(y-cap,0))[v].sum()); cov[r]+=list((y<=cap)[v])
    out[(z,m)]={**{f'cost{r:g}':tot[r] for r in tot}, **{f'cov{r:g}':np.mean(cov[r]) for r in cov}}
C=pd.DataFrame(out).T; C.index.names=['zone','method']; C.to_parquet('mycost.parquet')
tc=C.groupby('method').sum()
for r in ('1','3','10'):
    print('ratio',r,{m:round(100*(tc.loc[m,'cost'+r]/tc.loc['lgbm:H','cost'+r]-1),1) for m in tc.index}, 'coverage',{m:round(C.xs(m,level='method')['cov'+r].mean(),3) for m in tc.index})

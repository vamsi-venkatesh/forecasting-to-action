import pandas as pd, numpy as np, sys
R=sys.argv[1]
pd.set_option('display.width',250); pd.set_option('display.max_rows',400)
m=pd.read_csv(R+'/metrics.csv'); pb=pd.read_csv(R+'/pinball.csv')
S=['H','H+D','H+P','ets']; m=m[m.source.isin(S)]
cats=['pooled','che','sna','sdr','bjc','ana','fre']
for r,t in ((10,'10/11'),(20,'20/21')):
    d=m[(m.ratio==r)&(m.target==t)]
    for col,nm in (('coverage','coverage (target %.3f)'%d.tau.iloc[0]),('mean_holding_cost','holding'),('mean_shortage_cost','shortage'),('mean_total_cost','total')):
        print('\nratio',r,nm); print(d.pivot(index='cat',columns='source',values=col).loc[cats,S].round(3 if col=='coverage' else 1).to_string())
    p=pb[(pb.target==t)&pb.source.isin(S)]
    if len(p): print('\npinball at',t); print(p.pivot(index='cat',columns='source',values='pinball').reindex(cats)[S].round(3).to_string())
d=m[(m.ratio==10)]
print('\nratio 10: total cost by target'); 
for c in cats:
    x=d[d.cat==c].pivot(index='target',columns='source',values='mean_total_cost')[S].round(1); print(c); print(x.to_string())
best=d.loc[d.groupby(['cat','source']).mean_total_cost.idxmin()]
b=best.pivot(index='cat',columns='source',values='mean_total_cost').loc[cats,S]; bt=best.pivot(index='cat',columns='source',values='target').loc[cats,S]
o=d[d.target=='10/11'].pivot(index='cat',columns='source',values='mean_total_cost').loc[cats,S]
print('\nbest target per source'); print(bt.to_string())
print('\nH+D vs ets, pct: at 10/11'); print((100*(o['H+D']/o['ets']-1)).round(1).to_string()); print('at each one\'s best target'); print((100*(b['H+D']/b['ets']-1)).round(1).to_string())
print('H+D vs H at best'); print((100*(b['H+D']/b['H']-1)).round(1).to_string())
# 4: share of cost from top 5% demand item-weeks
import pyarrow.parquet as pq, pyarrow.dataset as ds
t=ds.dataset(R+'/item_weekly.parquet').to_table(filter=(ds.field('ratio')==10.0)&(ds.field('target')=='10/11')&ds.field('source').isin(S),columns=['item','category','week','source','demand','holding','shortage','total','order_level','sales_valid']).to_pandas()
print(len(t), t.sales_valid.mean())
t['category']=t.category.astype(str)
thr=t[t.source=='H'].groupby('category').demand.quantile(0.95)
t['top']=t.demand>t.category.map(thr)
g=t.groupby(['category','source']).apply(lambda x: pd.Series({'share_cost_top5':x.total[x.top].sum()/x.total.sum(),'short_top':x.shortage[x.top].mean(),'short_rest':x.shortage[~x.top].mean(),'hold_rest':x.holding[~x.top].mean(),'cov_top':(x.demand[x.top]<=x.order_level[x.top]).mean()}))
print(g.round(3).to_string())

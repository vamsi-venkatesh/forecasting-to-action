"""A capacity comparison, not an optimisation or forecast edit. Units must match demand."""
import pandas as pd


def compare(forecast, capacities, unit, target_kind, change=0, volume=0):
    if capacities.empty:return {'status':'not supplied','rows':[],'method':'Demand in the target unit versus explicitly supplied capacity; no resource conversion inferred.'}
    if target_kind!='demand':raise SystemExit('capacity comparisons require a demand target; revenue cannot be compared with units of capacity')
    if not {'series_id','period','capacity','unit'}<=set(capacities):raise SystemExit('capacity.csv needs series_id,period,capacity,unit')
    if capacities.duplicated(['series_id','period']).any():raise SystemExit('capacity has duplicate series-period keys')
    if set(capacities.unit.astype(str).str.lower())!={unit.lower()}:raise SystemExit('capacity and demand units differ')
    capacities=capacities.copy();capacities['capacity']=pd.to_numeric(capacities.capacity,errors='raise')
    if not capacities.capacity.map(lambda x:pd.notna(x) and 0<=x<1e18).all():raise SystemExit('capacity must be finite and nonnegative')
    capacities['period']=pd.to_datetime(capacities.period).dt.strftime('%Y-%m-%d')
    if forecast.empty:return {'status':'needs issued demand','rows':[]}
    if set(capacities.series_id)-set(forecast.series_id):raise SystemExit('capacity refers to unknown forecast series')
    rows=forecast[['series_id','period','forecast']].merge(capacities,on=['series_id','period'],how='left',validate='one_to_one')
    result=[]
    for r in rows.to_dict('records'):
        cap=None if pd.isna(r['capacity']) else float(r['capacity'])*(1+change/100)
        result.append({'series_id':r['series_id'],'period':r['period'],'demand':float(r['forecast'])*(1+volume/100),'capacity':cap,
                       'shortfall':max(0,float(r['forecast'])*(1+volume/100)-cap) if cap is not None else None,'unit':unit})
    return {'status':'calculated','rows':result,'capacity_change_pct':change,'method':'Point demand versus supplied period capacity × explicit capacity assumption. No allocation, overtime, resource conversion or service-level optimisation.'}

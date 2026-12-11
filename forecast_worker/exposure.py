"""Explicit currency exposure stress assumptions; no trades or forecast changes."""
import math,re
import pandas as pd


def compare(frame,target_currency,target_kind,shock_pct=0):
    if frame.empty:return {'status':'not supplied','rows':[],'forecast_changed':False,'trade_executed':False}
    if target_kind=='demand':raise SystemExit('Currency exposure requires a financial target and explicit reporting currency.')
    if not {'currency','period','receivables','payables','rate_to_target','source'}<=set(frame):raise SystemExit('exposure.csv needs currency,period,receivables,payables,rate_to_target,source')
    if frame.duplicated(['currency','period']).any():raise SystemExit('duplicate currency/period exposure')
    rows=[]
    for r in frame.fillna('').to_dict('records'):
        currency=str(r['currency'])
        try:period=pd.Timestamp(r['period'])
        except (ValueError,TypeError):raise SystemExit('Exposure period must be a valid date.') from None
        try:receivables,payables,rate=[float(r[k]) for k in ('receivables','payables','rate_to_target')]
        except (ValueError,TypeError):raise SystemExit('exposure values must be finite numbers') from None
        if not re.fullmatch('[A-Z]{3}',currency) or currency==target_currency or pd.isna(period) or not str(r['source']).strip():raise SystemExit('Choose a foreign currency, valid period and explicit exposure/rate source.')
        if not all(math.isfinite(v) for v in (receivables,payables,rate)) or min(receivables,payables)<0 or rate<=0:raise SystemExit('Receivables/payables must be nonnegative; the target-currency rate must be positive and finite.')
        if isinstance(shock_pct,bool) or not math.isfinite(shock_pct) or not -90<=shock_pct<=90:raise SystemExit('FX shock must be a finite assumption from -90 to 90 percent.')
        net=receivables-payables;base=net*rate;delta=base*shock_pct/100
        if not all(math.isfinite(v) for v in (base,delta,base+delta)):raise SystemExit('Exposure stress overflowed its numeric limits.')
        rows.append({'currency':currency,'period':str(period.date()),'receivables':receivables,'payables':payables,'net_foreign':net,'rate_to_target':rate,
                     'target_currency':target_currency,'base_value':base,'shock_pct':shock_pct,'stress_delta':delta,'stress_value':base+delta,'source':str(r['source'])})
    return {'status':'calculated','rows':rows,'stress_delta_total':sum(r['stress_delta'] for r in rows),'forecast_changed':False,'trade_executed':False,
            'limits':'Net receivables minus payables and explicit FX stress only. Rates are supplied assumptions, not predictions. No hedge instrument, suitability, accounting treatment or execution is inferred; treasury policy needs human review.'}

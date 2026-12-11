"""Bounded native FRED/ALFRED observations API; credentials never enter job JSON.

Only fixed monthly series. Real-time validity dates come from ALFRED, rather than
being inferred from observation dates or a latest-value graph download.
"""
from __future__ import annotations
import json, math, os, re, ssl, stat
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit
import urllib.request

ENDPOINT='https://api.stlouisfed.org/fred/series/observations'
SERIES={'fred-unemployment':'UNRATE','fred-industrial-production':'INDPRO','fred-cpi':'CPIAUCSL'}
LICENSE='FRED/ALFRED source-specific rights and API terms apply; https://fred.stlouisfed.org/legal/'


def key():
    path=os.getenv('FORECAST_FRED_API_KEY_FILE','')
    try:
        p=Path(path)
        if not path or p.is_symlink() or not p.is_file() or stat.S_IMODE(p.stat().st_mode)&0o077:
            raise ValueError()
        value=p.read_text().strip()
        if not re.fullmatch(r'[a-z0-9]{32}',value):raise ValueError()
        return value
    except (OSError,ValueError):
        raise SystemExit('FRED/ALFRED needs a server-side API key file with private permissions. No request was sent.') from None


def normalize(identifier,raw,retrieved_at):
    doc=json.loads(raw)
    if doc.get('output_type')!=1 or doc.get('units')!='lin' or doc.get('offset')!=0:
        raise ValueError('Unexpected ALFRED output semantics.')
    records=doc.get('observations',[])
    if not isinstance(records,list) or int(doc.get('count',-1))!=len(records) or len(records)>10000:
        raise ValueError('Incomplete or oversized vintage response; narrow the operator source definition.')
    # A clipped real-time start would impersonate an original publication date.
    if doc.get('realtime_start')!='1776-07-04':raise ValueError('The API clipped historical real-time validity dates.')
    today=datetime.fromisoformat(retrieved_at).date();rows=[];seen=set()
    for r in records:
        if r.get('value')=='.':continue
        period=date.fromisoformat(r['date']);start=date.fromisoformat(r['realtime_start']);end=date.fromisoformat(r['realtime_end'])
        value=float(r['value'])
        if period.day!=1 or start>end or start>today or not math.isfinite(value) or start==date(1776,7,4):
            raise ValueError('Invalid monthly vintage or missing original publication date.')
        pair=(period,start)
        if pair in seen:raise ValueError('Duplicate indicator vintage.')
        seen.add(pair)
        # ALFRED gives a US calendar date, not a timestamp. Two UTC days later
        # is deliberately conservative across US time zones and daylight saving.
        available=(start+timedelta(days=2)).isoformat()+'T00:00:00Z'
        rows.append({'indicator_id':identifier,'period':period.isoformat(),'value':value,'available_at':available,
                     'source':ENDPOINT+'?series_id='+SERIES[identifier],'license':LICENSE,
                     'realtime_start':start.isoformat(),'realtime_end':end.isoformat(),'retrieved_at':retrieved_at})
    if not rows:raise ValueError('No usable monthly vintages were returned.')
    return rows


def fetch(identifier):
    secret=key();today=datetime.now(timezone.utc).date().isoformat()
    params={'series_id':SERIES[identifier],'api_key':secret,'file_type':'json','output_type':1,'units':'lin',
            'realtime_start':'1776-07-04','realtime_end':today,'observation_start':'1990-01-01','limit':10000,'offset':0}
    import certifi
    try:
        request=urllib.request.Request(ENDPOINT+'?'+urlencode(params),headers={'User-Agent':'Forecasting-to-Action/1.0'})
        with urllib.request.urlopen(request,timeout=30,context=ssl.create_default_context(cafile=certifi.where())) as response:
            if urlsplit(response.url).hostname!='api.stlouisfed.org':raise ValueError()
            raw=response.read(4*1024*1024+1)
        if len(raw)>4*1024*1024:raise ValueError()
        stamp=datetime.now(timezone.utc).isoformat()
        return normalize(identifier,raw,stamp),raw,stamp
    except Exception:
        # HTTP errors include the query URL, which contains the private API key.
        raise SystemExit('FRED/ALFRED request failed or returned incomplete/invalid vintages. No partial data was accepted; check the operator connection.') from None


def get(path, **params):
    """One FRED API call; the key is added here and never appears in an error, a log or a stored URL."""
    import certifi
    secret = key()
    url = 'https://api.stlouisfed.org/fred/' + path + '?' + urlencode({**params, 'api_key': secret, 'file_type': 'json'})
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'Forecasting-to-Action/1.0'})
        with urllib.request.urlopen(request, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response:
            if urlsplit(response.url).hostname != 'api.stlouisfed.org':
                raise ValueError()
            raw = response.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError()
        return json.loads(raw)
    except Exception:
        raise SystemExit(f'FRED request for {path} failed (the key is never shown).') from None


def _paged(path: str, page: int, max_pages: int = 50, getter=None, **params) -> dict:
    """Every page of a FRED list endpoint (offset paging): the observations of all pages, refused unless the number
    received equals the API's `count`. `getter` is the transport (tests pass a fake; default: `get`)."""
    getter = getter or get
    recs, offset, first = [], 0, None
    for _ in range(max_pages):
        doc = getter(path, **params, limit=page, offset=offset)
        first = first or doc
        part = doc.get('observations') or []
        recs += part
        count = int(doc.get('count', -1))
        offset += len(part)
        if not part or offset >= count:
            break
    else:
        raise SystemExit(f'FRED {path}: more than {max_pages} pages; refused')
    if int(first.get('count', -1)) != len(recs):
        raise SystemExit(f'FRED {path}: {len(recs)} rows received but the API reports {first.get("count")}; refused (incomplete paging)')
    return {**first, 'observations': recs}


def series_rows(identifier: str, series_id: str, lag_days: int = 14, *, allow_assumed_lag: bool = False,
                min_vintage_periods: int = 96, getter=None):
    """Rows for any FRED series: every ALFRED vintage with its release date (point in time), all pages.

    When the series has no usable vintage history (the request fails, the API clips real-time dates, or fewer than
    `min_vintage_periods` periods have a release date), this REFUSES unless `allow_assumed_lag=True` is passed: then
    the latest values are returned, each assumed known `lag_days` after its month ends, every row labelled
    `vintage: 'assumed_lag'` with `fallback_reason` (P5a; it used to fall back silently). Returns (rows, stamp,
    historical_vintages)."""
    stamp = datetime.now(timezone.utc).isoformat()
    reason = None
    try:
        doc = _paged('series/observations', 10000, getter=getter, series_id=series_id, output_type=1, units='lin',
                     realtime_start='1776-07-04', realtime_end=datetime.now(timezone.utc).date().isoformat(),
                     observation_start='2000-01-01')
        recs = doc.get('observations') or []
        if doc.get('realtime_start') != '1776-07-04':
            reason = 'the API clipped historical real-time validity dates'
        else:
            rows, seen = [], set()
            for r in recs:
                if r.get('value') in ('.', None):
                    continue
                start = r['realtime_start']
                if start == '1776-07-04' or (r['date'], start) in seen:
                    continue
                seen.add((r['date'], start))
                rows.append({'indicator_id': identifier, 'period': r['date'], 'value': float(r['value']),
                             'available_at': (date.fromisoformat(start) + timedelta(days=2)).isoformat() + 'T00:00:00Z',
                             'source': 'https://fred.stlouisfed.org/series/' + series_id, 'license': LICENSE, 'vintage': 'release'})
            periods = len({r['period'] for r in rows})
            if periods >= min_vintage_periods:
                return rows, stamp, True
            reason = f'only {periods} periods have a release date (fewer than {min_vintage_periods})'
    except SystemExit as exc:
        reason = f'the vintage request failed: {exc}'
    if not allow_assumed_lag:
        raise SystemExit(f'FRED {series_id}: no usable release-dated history ({reason}). Refused; pass '
                         f'allow_assumed_lag=True to use latest values with an assumed {lag_days}-day lag (labelled).')
    from .catalog import available
    doc = _paged('series/observations', 100000, getter=getter, series_id=series_id, observation_start='2000-01-01')
    rows = [{'indicator_id': identifier, 'period': r['date'], 'value': float(r['value']),
             'available_at': min(available(r['date'][:7], lag_days), stamp), 'source': 'https://fred.stlouisfed.org/series/' + series_id,
             'license': LICENSE, 'vintage': 'assumed_lag', 'assumed_lag_days': lag_days, 'fallback_reason': reason}
            for r in doc.get('observations') or [] if r.get('value') not in ('.', None)]
    return rows, stamp, False

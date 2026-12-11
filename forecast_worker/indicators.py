"""Read-only, bounded official indicator adapters. Latest snapshots are NOT historical vintages."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
import ssl
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

CATALOG = {
    'ecb-eurusd-monthly': {'title': 'EUR/USD monthly average', 'provider': 'European Central Bank',
        'url': 'https://data-api.ecb.europa.eu/service/data/EXR/M.USD.EUR.SP00.A?startPeriod=2016-01&format=csvdata',
        'license': 'ECB statistical data reuse with attribution; https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html', 'format': 'ecb-csv', 'unit': 'USD per EUR', 'lag_days': 2, 'group': 'fx'},
    'eurostat-industrial-de': {'title': 'Germany industrial production', 'provider': 'Eurostat',
        'url': 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sts_inpr_m?geo=DE&unit=I21&s_adj=SCA&nace_r2=B-D&indic_bt=PRD&lang=en',
        'license': 'Eurostat reuse with attribution; https://ec.europa.eu/eurostat/help/copyright-notice', 'format': 'json-stat', 'unit': 'index 2021=100; seasonally/calendar adjusted'},
}
from .fred import SERIES as FRED_SERIES
CATALOG.update({identifier:{'title':title,'provider':'FRED / ALFRED','url':'https://api.stlouisfed.org/fred/series/observations?series_id='+series,
    'license':'Source-specific FRED rights; https://fred.stlouisfed.org/legal/','format':'fred-vintages','unit':'source units; untransformed'}
    for identifier,series,title in [(k,v,{'UNRATE':'US unemployment rate','INDPRO':'US industrial production','CPIAUCSL':'US consumer price index'}[v]) for k,v in FRED_SERIES.items()]})
from .bbkrt import SERIES as BBK_SERIES, LICENSE as BBK_LICENSE, url as bbk_url
CATALOG['gdelt-news-share']={'title':'News coverage share for a reviewed phrase','provider':'GDELT Project (DOC 2.0)','url':'https://api.gdeltproject.org/api/v2/doc/doc',
    'license':'GDELT Project: free for unrestricted use with citation; https://www.gdeltproject.org/about.html#termsofuse','format':'gdelt-volume','unit':'matching articles per million monitored, monthly'}
CATALOG.update({identifier:{'title':title,'provider':'Deutsche Bundesbank real-time database','url':bbk_url(identifier),
    'license':BBK_LICENSE,'format':'bbkrt-vintages','unit':unit,'group':'orders and output (vintages)'} for identifier,(_,title,unit) in BBK_SERIES.items()})
from .catalog import EXTRA, PACKS, available as _available, pairs as _pairs
CATALOG.update(EXTRA)
for _k, _v in PACKS.items():
    CATALOG[_k] = {'title': _v['title'], 'provider': 'several official sources', 'url': '', 'license': 'per series', 'format': 'pack', 'unit': 'per series', 'ids': _v['ids']}
import re as _re
# SECURITY F14: no '..' anywhere and no segment that is a lone '.', so an id cannot move within the API's paths
DBNOMICS = _re.compile(r'^(?!.*\.\.)(?!.*/\.(?:/|$))dbn:([A-Za-z0-9_-]{2,30})/([A-Za-z0-9_.-]{1,60})/([A-Za-z0-9_.@-]{1,120})$')


def dbnomics_meta(identifier: str) -> dict:
    """Any series of DBnomics (open-source aggregator of 90+ official providers) by its id. Latest values only; a
    monthly value is treated as known 45 days after its month ends unless the catalogue says otherwise."""
    m = DBNOMICS.match(identifier or '')
    if not m:
        raise SystemExit('a DBnomics id looks like dbn:Provider/dataset/series')
    prov, ds, series = m.groups()
    return {'title': f'{prov} {ds} {series}', 'provider': f'DBnomics ({prov})', 'format': 'dbnomics', 'lag_days': 45,
            'url': f'https://api.db.nomics.world/v22/series/{prov}/{ds}/{series}?observations=1&format=json', 'group': 'any series',
            'license': f'{prov} terms via DBnomics (https://db.nomics.world); attribution to {prov}', 'unit': 'source units'}


def normalize(identifier: str, raw: bytes, retrieved_at: str, meta: dict | None = None):
    meta = meta or CATALOG[identifier]
    pairs = []
    if meta['format'] in ('oecd-csv', 'pink-sheet'):
        pairs = _pairs(meta, raw)
    elif meta['format'] == 'dbnomics':
        doc = json.loads(raw)['series']['docs']
        if len(doc) != 1:
            raise SystemExit('DBnomics returned no single series for this id')
        pairs = [(p + '-01', float(v)) for p, v in zip(doc[0]['period'], doc[0]['value']) if isinstance(v, (int, float)) and len(p) == 7]
    elif meta['format'] == 'ecb-csv':
        for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
            if r.get('OBS_VALUE') and len(r.get('TIME_PERIOD', '')) == 7:
                pairs.append((r['TIME_PERIOD']+'-01', float(r['OBS_VALUE'])))
    else:
        doc = json.loads(raw)
        if doc.get('id', [])[-1:] != ['time'] or any(s != 1 for s in doc['size'][:-1]):
            raise SystemExit('the indicator response contains multiple series; refine its fixed catalogue definition')
        indexes = doc['dimension']['time']['category']['index']
        periods = {index: period for period, index in indexes.items()}
        values = doc.get('value', {})
        iterable = values.items() if isinstance(values, dict) else enumerate(values)
        for index, value in iterable:
            period = periods[int(index)]
            if value is not None and len(period) == 7:
                pairs.append((period+'-01', float(value)))
    if not pairs:
        raise SystemExit('official source returned no monthly observations')
    return _rows(identifier, meta, pairs, retrieved_at)


def _rows(identifier, meta, pairs, retrieved_at):
    """Latest values carry no publication date. Without a stated lag every value is known only at retrieval (never
    backdated); with one, a period's value is known `lag_days` after the period ends, labelled an assumption."""
    lag = meta.get('lag_days')
    return [{'indicator_id': identifier, 'period': period, 'value': value,
             'available_at': min(_available(period, lag), retrieved_at) if lag is not None else retrieved_at,
             'source': meta['url'], 'license': meta['license'], 'vintage': 'assumed_lag' if lag is not None else 'retrieval'}
            for period, value in sorted(pairs)]


FETCHED: dict[str, str] = {}               # url -> when its bytes were really downloaded (cache hits keep that time)


def _cache_path(url: str):
    root = os.environ.get('FORECAST_SIGNAL_CACHE')
    return Path(root) / hashlib.sha256(url.encode()).hexdigest() if root else None


def _fetch(meta: dict) -> bytes:
    """Public series only. A shared cache (FORECAST_SIGNAL_CACHE, 12 hours) means each source is read at most twice a
    day however many runs need it; a cached read keeps the time it was really downloaded."""
    url = meta['url']
    path = _cache_path(url)
    hours = float(os.environ.get('FORECAST_SIGNAL_CACHE_HOURS', '12'))
    if path and path.exists() and (datetime.now(timezone.utc).timestamp() - path.stat().st_mtime) < hours * 3600:
        info = json.loads(path.with_suffix('.json').read_text())
        FETCHED[url] = info['fetched_at']
        return path.read_bytes()
    raw = _download(meta)
    FETCHED[url] = datetime.now(timezone.utc).isoformat()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp'); tmp.write_bytes(raw); os.replace(tmp, path)
        path.with_suffix('.json').write_text(json.dumps({'url': url, 'fetched_at': FETCHED[url]}))
    return raw


def _download(meta: dict) -> bytes:
    request = urllib.request.Request(meta['url'], headers={'User-Agent': 'Forecasting-to-Action/1.0', 'Accept': meta.get('_accept') or 'text/csv,application/json,*/*'})
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    limit = meta.get('_limit') or (8*1024*1024 if meta['format'] in ('pink-sheet', 'page') else 2*1024*1024)
    with urllib.request.urlopen(request, timeout=900 if meta.get('_limit') else 45, context=context) as response:
        if response.url.split('/')[2] != meta['url'].split('/')[2]:
            if response.url.split('/')[2].startswith('sorry.'):
                raise Throttled('the source is throttling requests')
            raise SystemExit('official source redirected to another host; refused')
        raw = response.read(limit+1)
    if len(raw) > limit:
        raise SystemExit('indicator response exceeds its size limit')
    return raw


class Throttled(Exception):
    pass


def _eurostat(meta: dict) -> tuple[bytes, dict]:
    """Eurostat throttles bursts (it answers with its "sorry" page). Wait and retry twice; then read the same series
    from the DBnomics mirror of Eurostat, labelled as such with how far the mirror reaches."""
    import time
    for wait in (0, 5):
        time.sleep(wait or .4)
        try:
            return _fetch(meta), {}
        except Throttled:
            continue
    from urllib.parse import urlsplit, parse_qsl, urlencode
    u = urlsplit(meta['url'])
    dims = {k: [v] for k, v in parse_qsl(u.query) if k != 'lang'}
    dataset = u.path.rsplit('/', 1)[-1]
    mirror = {**meta, 'url': f'https://api.db.nomics.world/v22/series/Eurostat/{dataset}?' + urlencode({'dimensions': json.dumps(dims), 'observations': 1})}
    raw = _fetch(mirror)
    doc = json.loads(raw)['series']['docs']
    if len(doc) != 1:
        raise SystemExit('Eurostat is throttling and its DBnomics mirror has no single matching series')
    return raw, {'via': 'DBnomics mirror of Eurostat (Eurostat throttled the request)', 'mirror_last_period': doc[0]['period'][-1]}


def _one(identifier: str, meta: dict, cache: dict) -> tuple[list[dict], dict]:
    """Rows for one indicator, and what to record about how they were read."""
    if meta['format'] == 'bbkrt-vintages':
        from .bbkrt import fetch as bbk_fetch
        rows, raw, stamp, info = bbk_fetch(identifier)
        for r in rows:
            r.setdefault('vintage', 'release')
        return rows, {'raw_sha256': hashlib.sha256(raw).hexdigest(), 'historical_vintages': True, **info}
    key = meta['url']
    via = {}
    if meta['provider'] == 'Eurostat' and key not in cache:
        cache[key], via = _eurostat(meta)
        if via:
            meta = {**meta, 'format': 'dbnomics'}
    if key not in cache:                      # the Pink Sheet is one workbook for every commodity
        if meta['format'] == 'pink-sheet':
            from .catalog import pink_link
            cache[key] = _fetch({**meta, 'url': pink_link(_fetch({**meta, 'format': 'page'}))})
        else:
            cache[key] = _fetch(meta)
    raw = cache[key]
    stamp = FETCHED.get(meta['url']) or FETCHED.get(key) or datetime.now(timezone.utc).isoformat()
    rows = normalize(identifier, raw, stamp, meta)
    return rows, {'raw_sha256': hashlib.sha256(raw).hexdigest(), 'historical_vintages': False, **via,
                  'availability': f"latest values; each assumed known {meta['lag_days']} days after its period ends (revision risk)" if meta.get('lag_days') is not None
                  else 'retrieval-time snapshot only'}


def run_auto(out: Path, series: list[str]) -> dict:
    """The Scout's default: the general German-industry pack for every series, plus the deterministic Indicator
    agent's sector-matched series from the large catalogue (the same NACE division's production and prices in Germany
    and its partners), each tested only against the series it was chosen for."""
    from . import signal_catalog as big
    from .progress import report
    general = run_pack(out, 'pack-de-industry')
    rows = list(csv.DictReader((out/'indicators.csv').open()))
    for r in rows:
        r['for_series'] = ''
    src = json.loads((out/'indicator_source.json').read_text())
    pairing = big.related(series)
    chosen: dict[str, list[str]] = {}
    for sid, ids in pairing.items():
        for i in ids:
            chosen.setdefault(i, []).append(sid)
    more, read, failed = big.fetch(sorted(chosen), report=report)
    for r in more:
        r['for_series'] = '|'.join(chosen[r['indicator_id']])
    rows += more
    fields = ['indicator_id', 'period', 'value', 'available_at', 'source', 'license', 'vintage', 'for_series']
    with (out/'indicators.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    stats = big.load()['stats']
    src.update({'indicator_id': 'auto', 'title': 'German-industry pack + sector-matched signals from the catalogue',
                'read': src['read'] + read, 'failed': src['failed'] + failed, 'observations': len(rows),
                'catalogue': {'total': stats['total'], 'built_at': stats['built_at'], 'rule': stats['rule']},
                'pairing': {k: v for k, v in pairing.items()}})
    (out/'indicator_source.json').write_text(json.dumps(src, indent=2)+'\n')
    providers = sorted({r['provider'].split(' real-time')[0] for r in src['read']})
    return {'outputs': ['indicators.csv', 'indicator_source.json'], 'summary': {**general['summary'], 'indicator_id': 'auto',
            'observations': len(rows), 'indicators': len(src['read']), 'failed': len(src['failed']), 'providers': providers,
            'matched': len(read), 'catalogue': stats['total']}}


def run_pack(out: Path, identifier: str, ids: list[str] | None = None) -> dict:
    """The Scout's pack: many official series in one step, each with its own source, licence and availability rule.
    A source that fails is recorded and skipped; the step fails only if none can be read."""
    from .progress import report
    ids = ids or CATALOG[identifier]['ids']
    rows, read, failed, cache = [], [], [], {}
    for k, ident in enumerate(ids):
        meta = CATALOG[ident]
        report('reading', k, len(ids), f"{meta['provider'].split(' real-time')[0]}: {meta['title']}")
        try:
            got, info = _one(ident, meta, cache)
            rows += got
            read.append({'indicator_id': ident, 'title': meta['title'], 'provider': meta['provider'], 'group': meta.get('group'),
                         'observations': len(got), 'license': meta['license'], **info})
        except (SystemExit, Exception) as exc:      # one unreachable source never hides the others
            failed.append({'indicator_id': ident, 'provider': meta['provider'], 'why': str(exc)[:200]})
    if not rows:
        raise SystemExit('no source of the pack could be read: ' + '; '.join(f['why'] for f in failed[:3]))
    fields = ['indicator_id', 'period', 'value', 'available_at', 'source', 'license', 'vintage']
    with (out/'indicators.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    stamp = datetime.now(timezone.utc).isoformat()
    (out/'indicator_source.json').write_text(json.dumps({'indicator_id': identifier, 'title': CATALOG[identifier]['title'] if identifier in CATALOG else 'chosen signals', 'retrieved_at': stamp,
        'read': read, 'failed': failed, 'observations': len(rows)}, indent=2)+'\n')
    providers = sorted({r['provider'].split(' real-time')[0] for r in read})
    return {'outputs': ['indicators.csv', 'indicator_source.json'], 'summary': {'indicator_id': identifier, 'observations': len(rows),
            'indicators': len(read), 'failed': len(failed), 'providers': providers, 'retrieved_at': stamp,
            'historical_vintages': any(r['historical_vintages'] for r in read)}}


def run(out: Path, params: dict):
    identifier = params.get('indicator_id')
    if identifier == 'auto':
        return run_auto(out, [str(x) for x in params.get('series') or []][:300])
    if identifier == 'chosen':                # a set of catalogue ids chosen by a person (or proposed by the AI scout)
        from . import signal_catalog as big
        wanted = [str(i) for i in params.get('indicator_ids') or []][:30]
        small = [i for i in wanted if i in CATALOG and CATALOG[i]['format'] not in ('pack', 'gdelt-volume', 'fred-vintages')]
        large = [i for i in wanted if i not in CATALOG and i in big.load()['by_id']]
        if not small and not large:
            raise SystemExit('choose at least one catalogue signal')
        if small:
            result = run_pack(out, 'chosen', small)
            rows = list(csv.DictReader((out/'indicators.csv').open()))
            src = json.loads((out/'indicator_source.json').read_text())
        else:
            rows, src = [], {'indicator_id': 'chosen', 'title': 'chosen signals', 'read': [], 'failed': []}
        if large:
            from .progress import report
            more, read, failed = big.fetch(large, report=report)
            rows += more; src['read'] += read; src['failed'] += failed
        if not rows:
            raise SystemExit('none of the chosen signals could be read: ' + '; '.join(f['why'] for f in src['failed'][:3]))
        fields = ['indicator_id', 'period', 'value', 'available_at', 'source', 'license', 'vintage']
        with (out/'indicators.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
        stamp = datetime.now(timezone.utc).isoformat()
        src.update({'observations': len(rows), 'retrieved_at': stamp})
        (out/'indicator_source.json').write_text(json.dumps(src, indent=2)+'\n')
        return {'outputs': ['indicators.csv', 'indicator_source.json'], 'summary': {'indicator_id': 'chosen', 'observations': len(rows),
                'indicators': len(src['read']), 'failed': len(src['failed']), 'providers': sorted({r['provider'].split(' real-time')[0] for r in src['read']}),
                'retrieved_at': stamp, 'historical_vintages': any(r.get('historical_vintages') for r in src['read'])}}
    if isinstance(identifier, str) and identifier.startswith('dbn:'):
        meta = dbnomics_meta(identifier)
    elif identifier not in CATALOG:
        raise SystemExit('choose an indicator from the fixed official catalogue')
    else:
        meta = CATALOG[identifier]
    if meta['format'] == 'pack':
        return run_pack(out, identifier)
    if meta['format'] in ('oecd-csv', 'pink-sheet', 'dbnomics') or meta.get('lag_days') is not None:
        rows, info = _one(identifier, meta, {})
        with (out/'indicators.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        stamp = datetime.now(timezone.utc).isoformat()
        (out/'indicator_source.json').write_text(json.dumps({'indicator_id': identifier, **meta, 'retrieved_at': stamp, 'observations': len(rows), **info}, indent=2)+'\n')
        return {'outputs': ['indicators.csv', 'indicator_source.json'], 'summary': {'indicator_id': identifier, 'observations': len(rows), 'retrieved_at': stamp, 'historical_vintages': False}}
    if meta['format']=='gdelt-volume':
        from . import gdelt
        stamp=datetime.now(timezone.utc).isoformat();raw,rows=gdelt.volume(identifier,params.get('query'),params.get('language','any'),stamp)
        with (out/'indicators.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (out/'indicator_source.json').write_text(json.dumps({'indicator_id':identifier,**meta,'query':params.get('query'),'language':params.get('language','any'),'retrieved_at':stamp,
            'raw_sha256':hashlib.sha256(raw).hexdigest(),'observations':len(rows),'historical_vintages':False,
            'availability':'complete months only, available the day after month end; computed from GDELT first-seen dates at retrieval, not an archived publication; predictive value unknown'},indent=2)+'\n')
        return {'outputs':['indicators.csv','indicator_source.json'],'summary':{'indicator_id':identifier,'observations':len(rows),'retrieved_at':stamp,'historical_vintages':False,'query':params.get('query')}}
    if meta['format']=='bbkrt-vintages':
        from .bbkrt import fetch as bbk_fetch
        rows,raw,stamp,info=bbk_fetch(identifier)
        with (out/'indicators.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (out/'indicator_source.json').write_text(json.dumps({'indicator_id':identifier,**meta,'retrieved_at':stamp,
            'raw_sha256':hashlib.sha256(raw).hexdigest(),'observations':len(rows),'historical_vintages':True,**info,
            'availability':'exact Bundesbank release date from the series key; available from 00:00 UTC the next day; every revision retained'},indent=2)+'\n')
        return {'outputs':['indicators.csv','indicator_source.json'],'summary':{'indicator_id':identifier,'observations':len(rows),'retrieved_at':stamp,'historical_vintages':True,**info}}
    if meta['format']=='fred-vintages':
        from .fred import fetch
        rows,raw,stamp=fetch(identifier)
        with (out/'indicators.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (out/'indicator_source.json').write_text(json.dumps({'indicator_id':identifier,**meta,'retrieved_at':stamp,
            'raw_sha256':hashlib.sha256(raw).hexdigest(),'observations':len(rows),'historical_vintages':True,
            'availability':'ALFRED real-time validity date plus two UTC days; conservative date-only publication boundary; source revisions retained'},indent=2)+'\n')
        return {'outputs':['indicators.csv','indicator_source.json'],'summary':{'indicator_id':identifier,'observations':len(rows),'retrieved_at':stamp,'historical_vintages':True}}
    request = urllib.request.Request(meta['url'], headers={'User-Agent': 'Forecasting-to-Action/1.0', 'Accept': 'text/csv,application/json'})
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=30, context=context) as response:
        if response.url.split('/')[2] != meta['url'].split('/')[2]:
            raise SystemExit('official source redirected to another host; refused')
        raw = response.read(2*1024*1024+1)
    if len(raw) > 2*1024*1024:
        raise SystemExit('indicator response exceeds the 2 MB limit')
    stamp = datetime.now(timezone.utc).isoformat()
    rows = normalize(identifier, raw, stamp)
    with (out/'indicators.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/'indicator_source.json').write_text(json.dumps({'indicator_id': identifier, **meta, 'retrieved_at': stamp,
        'raw_sha256': hashlib.sha256(raw).hexdigest(), 'observations': len(rows),
        'availability': 'retrieval-time snapshot only; historical publication vintages are not supplied by this adapter'}, indent=2)+'\n')
    return {'outputs': ['indicators.csv', 'indicator_source.json'], 'summary': {'indicator_id': identifier, 'observations': len(rows), 'retrieved_at': stamp, 'historical_vintages': False}}

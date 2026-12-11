"""Deutsche Bundesbank real-time database (BBKRT): fixed German monthly series with exact release dates.

Every vintage's series key carries its release year/month/day, so availability is the publication
date itself (made available from 00:00 UTC the next day), not a retrieval time. No API key is needed.
Partial, clipped, mixed-variant or future-dated responses are refused as a whole.
"""
from __future__ import annotations
import csv, io, math, ssl
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlsplit
import urllib.request

ENDPOINT = 'https://api.statistiken.bundesbank.de/rest/data/BBKRT/'
LICENSE = 'Deutsche Bundesbank statistics: free use with source citation; https://www.bundesbank.de/en/homepage/terms-of-use'
START = '2000-01'
LIMIT = 40 * 1024 * 1024
# identifier: (fixed key without the three release dimensions, title, unit)
SERIES = {
    'bbk-orders-industry': ('M.DE.Y.I.IO1.ACM01.C.I', 'Germany orders received, industry', 'index; calendar and seasonally adjusted'),
    'bbk-orders-domestic': ('M.DE.Y.I.IO2.ACM01.C.I', 'Germany domestic orders received, industry', 'index; calendar and seasonally adjusted'),
    'bbk-orders-foreign': ('M.DE.Y.I.IO3.ACM01.C.I', 'Germany foreign orders received, industry', 'index; calendar and seasonally adjusted'),
    'bbk-production': ('M.DE.Y.I.IP1.AA020.C.I', 'Germany production excl. construction', 'index; calendar and seasonally adjusted'),
    'bbk-construction': ('M.DE.Y.I.IP1.AA030.C.I', 'Germany construction output', 'index; calendar and seasonally adjusted'),
    'bbk-retail': ('M.DE.Y.I.IT1.AGA01.C.I', 'Germany retail turnover', 'index; calendar and seasonally adjusted'),
    'bbk-cpi': ('M.DE.N.P.PC1.PC100.R.I', 'Germany consumer price index', 'index; not seasonally adjusted'),
}
COLUMNS = ['BBK_STD_FREQ', 'BBK_STD_AREA', 'BBK_STD_ADJUSTMENT', 'BBK_RTD_ACCOUNTSYS', 'BBK_RTD_IND_CATEG', 'BBK_RTD_IND_IDENT',
           'BBK_PRICEUNIT', 'BBK_RTD_CALCBASIS']


def url(identifier):
    return ENDPOINT + SERIES[identifier][0] + '...?startPeriod=' + START


def normalize(identifier, raw: bytes, retrieved_at: str):
    key = SERIES[identifier][0].split('.')
    today = datetime.fromisoformat(retrieved_at).date()
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), delimiter=';')
    if not reader.fieldnames or not {'TIME_PERIOD', 'OBS_VALUE', 'BBK_RTD_REL_YEAR', 'BBK_RTD_REL_MONTH', 'BBK_RTD_REL_DAY', *COLUMNS} <= set(reader.fieldnames):
        raise ValueError('Unexpected Bundesbank real-time columns.')
    rows, seen, releases = [], set(), set()
    for r in reader:
        if None in r.values() or None in r:
            raise ValueError('Truncated Bundesbank row; the response is incomplete.')
        if [r[c] for c in COLUMNS] != key:
            raise ValueError('The response mixes series variants; the fixed key was not honoured.')
        if not r['OBS_VALUE']:
            continue
        released = date(int(r['BBK_RTD_REL_YEAR']), int(r['BBK_RTD_REL_MONTH']), int(r['BBK_RTD_REL_DAY']))
        period = date.fromisoformat(r['TIME_PERIOD'] + '-01')
        value = float(r['OBS_VALUE'].replace(',', '.'))
        if released > today or not math.isfinite(value) or period > released:
            raise ValueError('Future-dated vintage or invalid value.')
        if (period, released) in seen:
            raise ValueError('Duplicate indicator vintage.')
        seen.add((period, released)); releases.add(released)
        rows.append({'indicator_id': identifier, 'period': period.isoformat(), 'value': value,
                     'available_at': (released + timedelta(days=1)).isoformat() + 'T00:00:00Z',
                     'source': url(identifier), 'license': LICENSE, 'released_on': released.isoformat(), 'retrieved_at': retrieved_at})
    if len(releases) < 12:
        raise ValueError('Too few vintages; the response looks clipped.')
    return rows, {'vintages': len(releases), 'first_release': min(releases).isoformat(), 'last_release': max(releases).isoformat()}


def fetch(identifier):
    import certifi
    try:
        request = urllib.request.Request(url(identifier), headers={'User-Agent': 'Forecasting-to-Action/1.0', 'Accept': 'text/csv'})
        with urllib.request.urlopen(request, timeout=120, context=ssl.create_default_context(cafile=certifi.where())) as response:
            if urlsplit(response.url).hostname != 'api.statistiken.bundesbank.de':
                raise ValueError('redirected')
            expected = response.headers.get('Content-Length')
            raw = response.read(LIMIT + 1)
        if len(raw) > LIMIT or (expected and int(expected) != len(raw)):
            raise ValueError('size')
        stamp = datetime.now(timezone.utc).isoformat()
        rows, meta = normalize(identifier, raw, stamp)
        return rows, raw, stamp, meta
    except Exception:
        raise SystemExit('Bundesbank real-time request failed, was oversized or incomplete. No partial data was accepted.') from None

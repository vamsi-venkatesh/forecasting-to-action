"""GDELT DOC 2.0: dated news references and a monthly news-share series for a reviewed search phrase.

Free and keyless, with a strict rate limit (one request per 5 seconds per address), enforced here.
Articles keep title, link, domain, language and GDELT's first-seen time; no article body is copied.
The monthly series is coverage share (matching articles per million monitored), counted only for
complete months and made available the day after the month ends. A throttled, malformed or empty
response is refused as a whole. Predictive value is unknown until a holdout shows it.
"""
from __future__ import annotations
import hashlib, json, os, re, ssl, tempfile, time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit
import urllib.error, urllib.request

ENDPOINT = 'https://api.gdeltproject.org/api/v2/doc/doc'
LICENSE = 'GDELT Project: free for unrestricted use with citation; https://www.gdeltproject.org/about.html#termsofuse'
LANGUAGES = {'german': 'german', 'english': 'english', 'any': None}
INTERVAL = 6.0
LIMIT = 8 * 1024 * 1024
_STAMP = Path(tempfile.gettempdir()) / 'forecast-gdelt-last-request'


def phrase(query, language='any'):
    """A reviewed phrase of 3-100 letters, digits, spaces, hyphens, ampersands or quotes; no operators."""
    if not isinstance(query, str) or language not in LANGUAGES:
        raise SystemExit('Write a search phrase of 3–100 characters and choose german, english or any.')
    q = ' '.join(query.split())
    if not 3 <= len(q) <= 100 or not re.fullmatch(r'[\w \-&"\'.]+', q) or re.search(r'(?i)\b(sourcelang|domain|theme|tone|near\d*|repeat\d*):', q):
        raise SystemExit('Write a search phrase of 3–100 characters: letters, digits, spaces, hyphens, & or quotes; no search operators.')
    if ' ' in q and '"' not in q:
        q = f'"{q}"'   # several words mean one phrase; otherwise GDELT matches each word anywhere in an article
    return q + (f' sourcelang:{LANGUAGES[language]}' if LANGUAGES[language] else '')


BACKOFF = (15, 30)   # seconds before the 2nd and 3rd attempt when GDELT throttles; fits the 90 s job limit


def _get(params):
    for wait in (0, *BACKOFF):
        if wait:
            time.sleep(wait)
        try:
            return _get_once(params)
        except _Throttled:
            continue
    raise SystemExit('GDELT is rate-limiting this server (three attempts). Nothing was saved; try again later.')


class _Throttled(Exception):
    pass


def _get_once(params):
    import certifi
    wait = INTERVAL - (time.time() - (_STAMP.stat().st_mtime if _STAMP.exists() else 0))
    if wait > 0:
        time.sleep(wait)
    _STAMP.touch()
    request = urllib.request.Request(ENDPOINT + '?' + urlencode(params), headers={'User-Agent': 'Forecasting-to-Action/1.0', 'Accept': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as r:
            if urlsplit(r.url).hostname != 'api.gdeltproject.org':
                raise SystemExit('GDELT redirected to another host; refused.')
            raw = r.read(LIMIT + 1)
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise _Throttled() from None
        raise SystemExit(f'GDELT returned HTTP {e.code}. Nothing was saved.') from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:      # socket timeout, DNS, refused, reset (P5a)
        why = getattr(e, 'reason', None) or e
        raise SystemExit(f'GDELT could not be reached ({type(why).__name__}: {str(why)[:120]}). Nothing was saved.') from None
    if len(raw) > LIMIT:
        raise SystemExit('GDELT response exceeds 8 MB; refused.')
    try:
        return raw, json.loads(raw)
    except ValueError:
        if b'limit requests' in raw[:300]:
            raise _Throttled() from None
        raise SystemExit('GDELT returned a non-JSON response. Nothing was saved.') from None


def _seen(stamp):
    return datetime.strptime(stamp, '%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)


def articles(query, language, retrieved_at):
    raw, doc = _get({'query': phrase(query, language), 'mode': 'artlist', 'maxrecords': 75, 'format': 'json', 'timespan': '3months', 'sort': 'datedesc'})
    now = datetime.fromisoformat(retrieved_at); rows = []; seen = set()
    for a in doc.get('articles', []):
        url = (a.get('url') or '').strip(); title = ' '.join((a.get('title') or '').split())[:500]
        if not title or urlsplit(url).scheme != 'https' or url in seen:
            continue
        try:
            first = _seen(a.get('seendate', ''))
        except ValueError:
            continue
        if first > now:
            continue
        seen.add(url)
        rows.append({'news_id': hashlib.sha256(url.encode()).hexdigest()[:24], 'title': title, 'url': url,
                     'published_at': first.isoformat(), 'available_at': retrieved_at, 'source': 'GDELT · ' + (a.get('domain') or urlsplit(url).hostname),
                     'license': LICENSE, 'interpretation': 'unreviewed; effect unknown', 'language': a.get('language', ''), 'query': query})
    if not rows:
        raise SystemExit('GDELT found no dated articles for this phrase in the last three months.')
    return raw, rows


def volume(identifier, query, language, retrieved_at, start=date(2017, 1, 1)):
    today = datetime.fromisoformat(retrieved_at).date()
    end = today.replace(day=1)  # complete months only
    raw, doc = _get({'query': phrase(query, language), 'mode': 'timelinevolraw', 'format': 'json',
                     'startdatetime': start.strftime('%Y%m%d000000'), 'enddatetime': end.strftime('%Y%m%d000000')})
    series = (doc.get('timeline') or [{}])[0].get('data') or []
    months = {}
    for point in series:
        day = _seen(point['date']).date() if 'T' in point.get('date', '') else datetime.strptime(point['date'], '%Y%m%d').date()
        if day >= end:
            continue
        m = months.setdefault(day.replace(day=1), [0.0, 0.0])
        m[0] += float(point.get('value', 0)); m[1] += float(point.get('norm', 0))
    rows = []
    for month, (hits, total) in sorted(months.items()):
        if total <= 0:
            continue
        nxt = (month + timedelta(days=32)).replace(day=1)
        rows.append({'indicator_id': identifier, 'period': month.isoformat(), 'value': 1e6 * hits / total,
                     'available_at': (nxt + timedelta(days=1)).isoformat() + 'T00:00:00Z', 'source': ENDPOINT + ' (timelinevolraw: ' + query + ')',
                     'license': LICENSE, 'query': query, 'retrieved_at': retrieved_at})
    if len(rows) < 24:
        raise SystemExit('GDELT returned fewer than 24 complete months for this phrase; nothing was saved.')
    return raw, rows

"""RQ1 external data for the thesis (package P2): download once (network), then load from the cache only.

Three sources, each cached under THESIS_DATA_DIR/<name>/ with a manifest (source URL WITHOUT any key, retrieval time,
sha256 of every raw file, licence). Experiment runs never touch the network: `load_*` reads the cached raw files,
checks their sha256 against the constants below (git holds the checksums, never the data) and returns a canonical
vintage table:

    indicator_id  str
    period        Timestamp (month start)
    value         float
    available_at  Timestamp UTC (when this value for this period could first be known)

A period has several rows when it was revised; the value valid at an information cutoff c is the row with the
largest available_at <= c (`as_of`). The "final" value of a period is its last row (`latest`).

ALFRED (api.stlouisfed.org): paged fully (offset/limit until `count` rows are in hand); a response whose
real-time window was clipped, whose count does not match, or a series with no recorded release dates is REFUSED
(no silent fallback to an assumed publication lag, unlike `fred.series_rows`). The key is read by `fred.key()` and
never printed, logged or stored; every raw page is checked not to contain it before it is written.

Bundesbank real-time database (BBKRT): `bbkrt.fetch` (release date in the series key = availability, next day).
GDELT DOC 2.0: monthly volume share and average tone of fixed phrases, available the day after the month ends.
"""
from __future__ import annotations

import hashlib
import json
import ssl
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import numpy as np
import pandas as pd

from . import datasets as D

ALFRED_URL = "https://api.stlouisfed.org/fred/series/observations"
ALFRED_LICENCE = ("FRED/ALFRED: series-specific rights of the original source; St. Louis Fed API terms of use "
                  "(https://fred.stlouisfed.org/legal/ , https://fred.stlouisfed.org/docs/api/terms_of_use.html). "
                  "UMCSENT is copyright University of Michigan (Surveys of Consumers), reproduced by FRED with permission.")
PAGE = 20000


# ----------------------------------------------------------------------------------------------- canonical
def as_of(vint: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Each (indicator, period) value as it was known at `cutoff`: rows published by then, the latest per period."""
    c = pd.Timestamp(cutoff)
    c = c.tz_localize("UTC") if c.tzinfo is None else c
    v = vint[vint["available_at"] <= c]
    return v.sort_values(["indicator_id", "period", "available_at"]).drop_duplicates(["indicator_id", "period"], keep="last")


def latest(vint: pd.DataFrame) -> pd.DataFrame:
    """The final (latest) published value of every period: the leaky-oracle view."""
    return vint.sort_values(["indicator_id", "period", "available_at"]).drop_duplicates(["indicator_id", "period"], keep="last")


def first_release(vint: pd.DataFrame) -> pd.DataFrame:
    return vint.sort_values(["indicator_id", "period", "available_at"]).drop_duplicates(["indicator_id", "period"], keep="first")


def _canonical(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["indicator_id", "period", "value", "available_at"])
    df["period"] = pd.to_datetime(df["period"])
    df["available_at"] = pd.to_datetime(df["available_at"], utc=True)
    df["value"] = df["value"].astype(float)
    if df.duplicated(["indicator_id", "period", "available_at"]).any():
        raise SystemExit("duplicate (indicator, period, available_at) rows: refused")
    return df.sort_values(["indicator_id", "period", "available_at"], ignore_index=True)


# ------------------------------------------------------------------------------------------------- ALFRED
def _alfred_get(path: str, secret: str, **params) -> bytes:
    import certifi
    url = "https://api.stlouisfed.org/fred/" + path + "?" + urlencode({**params, "api_key": secret, "file_type": "json"})
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "thesis-research-client/1.0"})
        with urllib.request.urlopen(req, timeout=120, context=ssl.create_default_context(cafile=certifi.where())) as r:
            if urlsplit(r.url).hostname != "api.stlouisfed.org":
                raise ValueError()
            raw = r.read(64 * 1024 * 1024 + 1)
    except Exception:
        raise SystemExit(f"ALFRED request {path} for {params.get('series_id')} failed (the key is never shown).") from None
    if len(raw) > 64 * 1024 * 1024:
        raise SystemExit("ALFRED response over 64 MB: refused")
    if secret.encode() in raw:
        raise SystemExit("ALFRED response echoes the key: refused, nothing written")
    return raw


def alfred_pages_rows(series_id: str, pages: list[bytes]) -> list[dict]:
    """Parse every page of one series; refuse clipped / incomplete / dateless responses (no assumed-lag fallback)."""
    rows, seen, count = [], set(), None
    for raw in pages:
        doc = json.loads(raw)
        if doc.get("output_type") != 1 or doc.get("units") != "lin":
            raise SystemExit(f"{series_id}: unexpected ALFRED output semantics")
        if doc.get("realtime_start") != "1776-07-04":
            raise SystemExit(f"{series_id}: ALFRED clipped the real-time window; refused")
        c = int(doc.get("count", -1))
        if count is not None and c != count:
            raise SystemExit(f"{series_id}: the row count changed between pages; refused")
        count = c
        for r in doc.get("observations", []):
            if r.get("value") in (".", None, ""):
                continue
            start = r["realtime_start"]
            if start == "1776-07-04":
                raise SystemExit(f"{series_id}: a value without a recorded release date; refused (no assumed lag)")
            if (r["date"], start) in seen:
                raise SystemExit(f"{series_id}: duplicate vintage row")
            seen.add((r["date"], start))
            rows.append({"indicator_id": series_id, "period": r["date"], "value": float(r["value"]),
                         # ALFRED gives a US calendar date; +2 UTC days as fred.normalize (conservative across time zones)
                         "available_at": (date.fromisoformat(start) + pd.Timedelta(days=2)).isoformat() + "T00:00:00Z"})
    n_obs = sum(len(json.loads(p).get("observations", [])) for p in pages)
    if count is None or n_obs != count:
        raise SystemExit(f"{series_id}: {n_obs} rows received but ALFRED reports {count}; refused (incomplete paging)")
    if not rows:
        raise SystemExit(f"{series_id}: no usable vintages")
    return rows


def fetch_alfred(series_ids: list[str], name: str, purpose: dict, sleep: float = 1.0) -> Path:
    """Network. Pages every series fully, writes raw pages + manifest under THESIS_DATA_DIR/<name>/."""
    from .. import fred
    secret = fred.key()
    out = D.data_dir() / name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    man = {"source": ALFRED_URL + " (output_type=1, realtime_start=1776-07-04, realtime_end=9999-12-31, units=lin; key omitted)",
           "licence": ALFRED_LICENCE, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "purpose": purpose, "files": {}, "series": {}}
    for sid in series_ids:
        meta = json.loads(_alfred_get("series", secret, series_id=sid, realtime_start="1776-07-04", realtime_end="9999-12-31"))
        time.sleep(sleep)
        vd = json.loads(_alfred_get("series/vintagedates", secret, series_id=sid, realtime_start="1776-07-04",
                                    realtime_end="9999-12-31", limit=10000))
        time.sleep(sleep)
        pages, offset = [], 0
        while True:
            raw = _alfred_get("series/observations", secret, series_id=sid, output_type=1, units="lin",
                              realtime_start="1776-07-04", realtime_end="9999-12-31", limit=PAGE, offset=offset)
            pages.append(raw)
            time.sleep(sleep)
            doc = json.loads(raw)
            offset += len(doc.get("observations", []))
            if offset >= int(doc["count"]) or not doc.get("observations"):
                break
        rows = alfred_pages_rows(sid, pages)
        for i, raw in enumerate(pages):
            p = out / "raw" / f"{sid}.p{i:02d}.json"
            p.write_bytes(raw)
            man["files"][f"raw/{p.name}"] = hashlib.sha256(raw).hexdigest()
        sers = meta.get("seriess") or [{}]
        last = sers[-1]
        man["series"][sid] = {"title": last.get("title"), "seasonal_adjustment": last.get("seasonal_adjustment_short"),
                              "units": last.get("units_short"), "frequency": last.get("frequency_short"),
                              "vintage_dates": int(vd.get("count", len(vd.get("vintage_dates", [])))),
                              "first_vintage": (vd.get("vintage_dates") or [None])[0], "last_vintage": (vd.get("vintage_dates") or [None])[-1],
                              "pages": len(pages), "rows": len(rows),
                              "periods": len({r["period"] for r in rows}),
                              "first_period": min(r["period"] for r in rows), "last_period": max(r["period"] for r in rows)}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return out


def load_alfred(name: str, files: dict[str, str], series: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    root = D.data_dir() / name
    inputs, by = {}, {}
    for rel, digest in sorted(files.items()):
        inputs[str(root / rel)] = D.checked(root / rel, digest)
        sid = Path(rel).name.split(".p")[0]
        by.setdefault(sid, []).append((root / rel).read_bytes())
    rows = []
    for sid in sorted(by):
        if series is None or sid in series:
            rows += alfred_pages_rows(sid, by[sid])
    return _canonical(rows), inputs


# ------------------------------------------------------------------------------------------------- BBKRT
def fetch_bbkrt(identifiers: list[str], name: str, purpose: dict, sleep: float = 3.0) -> Path:
    from .. import bbkrt
    out = D.data_dir() / name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    man = {"source": bbkrt.ENDPOINT + "<key>...?startPeriod=" + bbkrt.START, "licence": bbkrt.LICENSE,
           "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "purpose": purpose, "files": {}, "series": {}}
    for ident in identifiers:
        rows, raw, stamp, meta = bbkrt.fetch(ident)
        p = out / "raw" / f"{ident}.csv"
        p.write_bytes(raw)
        man["files"][f"raw/{p.name}"] = hashlib.sha256(raw).hexdigest()
        man["series"][ident] = {"key": bbkrt.SERIES[ident][0], "title": bbkrt.SERIES[ident][1], "unit": bbkrt.SERIES[ident][2],
                                "url": bbkrt.url(ident), "retrieved_at": stamp, "rows": len(rows),
                                "periods": len({r["period"] for r in rows}), **meta,
                                "first_period": min(r["period"] for r in rows), "last_period": max(r["period"] for r in rows)}
        time.sleep(sleep)
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return out


def load_bbkrt(name: str, files: dict[str, str], retrieved_at: str) -> tuple[pd.DataFrame, dict]:
    from .. import bbkrt
    root = D.data_dir() / name
    inputs, rows = {}, []
    for rel, digest in sorted(files.items()):
        inputs[str(root / rel)] = D.checked(root / rel, digest)
        ident = Path(rel).stem
        got, _ = bbkrt.normalize(ident, (root / rel).read_bytes(), retrieved_at)
        rows += [{k: r[k] for k in ("indicator_id", "period", "value", "available_at")} for r in got]
    return _canonical(rows), inputs


# ------------------------------------------------------------------------------------------------- GDELT
def _gdelt_months(doc: dict, kind: str, end: date) -> dict:
    series = (doc.get("timeline") or [{}])[0].get("data") or []
    months: dict = {}
    for point in series:
        d = point.get("date", "")
        day = datetime.strptime(d[:8], "%Y%m%d").date()
        if day >= end:
            continue
        m = months.setdefault(day.replace(day=1), [0.0, 0.0, 0])
        if kind == "vol":
            m[0] += float(point.get("value", 0))
            m[1] += float(point.get("norm", 0))
        else:
            m[0] += float(point.get("value", 0))
            m[2] += 1
    return months


def gdelt_rows(theme: str, vol_raw: bytes | None, tone_raw: bytes | None, end: date) -> list[dict]:
    """Monthly volume share (matches per million monitored articles) and mean daily tone; available the day after
    the month ends (00:00 UTC on the 2nd of the next month, as gdelt.volume). Months at or after `end` (incomplete)
    are dropped. Either part may be missing (a failed download): then only the other part is returned."""
    avail = lambda m: (pd.Timestamp(m) + pd.offsets.MonthBegin(1) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    rows = []
    if vol_raw is not None:
        for month, (hits, total, _) in sorted(_gdelt_months(json.loads(vol_raw), "vol", end).items()):
            if total > 0:
                rows.append({"indicator_id": f"{theme}:vol", "period": month.isoformat(), "value": 1e6 * hits / total, "available_at": avail(month)})
    if tone_raw is not None:
        for month, (s, _, n) in sorted(_gdelt_months(json.loads(tone_raw), "tone", end).items()):
            if n:
                rows.append({"indicator_id": f"{theme}:tone", "period": month.isoformat(), "value": s / n, "available_at": avail(month)})
    return rows


def fetch_gdelt(themes: dict[str, dict], name: str, purpose: dict, start: date = date(2017, 1, 1), pause: float = 0.0) -> Path:
    """themes: {id: {"query": phrase, "language": german|english|any}}. Uses gdelt._get (rate limit enforced there).
    Resumable: a theme/mode whose non-empty raw file is already cached (same end month) is not requested again; every
    attempt is appended to the manifest's `attempts` log. An empty response ({} or no timeline) counts as a failure."""
    from .. import gdelt
    out = D.data_dir() / name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    end = datetime.now(timezone.utc).date().replace(day=1)
    old = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    if old and old.get("end_exclusive") != end.isoformat():
        old = {}
    man = {"source": gdelt.ENDPOINT, "licence": gdelt.LICENSE, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "end_exclusive": end.isoformat(), "start": start.isoformat(), "purpose": purpose, "files": dict(old.get("files", {})),
           "themes": {}, "failures": {}, "attempts": list(old.get("attempts", []))}
    for tid, t in themes.items():
        got = {}
        for mode, kind in (("timelinevolraw", "vol"), ("timelinetone", "tone")):
            p = out / "raw" / f"{tid}.{kind}.json"
            rel = f"raw/{p.name}"
            if rel in man["files"] and p.is_file() and (json.loads(p.read_bytes()).get("timeline") or []):
                got[kind] = p.read_bytes()
                continue
            man["files"].pop(rel, None)
            params = {"query": gdelt.phrase(t["query"], t.get("language", "any")), "mode": mode, "format": "json",
                      "startdatetime": start.strftime("%Y%m%d000000"), "enddatetime": end.strftime("%Y%m%d000000")}
            time.sleep(pause)
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                raw, doc = gdelt._get(params)
            except (SystemExit, OSError) as e:                 # throttled, HTTP error, or a network timeout
                man["failures"][f"{tid}:{kind}"] = str(e)
                man["attempts"].append({"at": stamp, "item": f"{tid}:{kind}", "result": str(e)})
                continue
            if not (doc.get("timeline") or []):
                man["failures"][f"{tid}:{kind}"] = "empty response (no timeline)"
                man["attempts"].append({"at": stamp, "item": f"{tid}:{kind}", "result": "empty response (no timeline)"})
                continue
            man["attempts"].append({"at": stamp, "item": f"{tid}:{kind}", "result": "ok"})
            p.write_bytes(raw)
            man["files"][f"raw/{p.name}"] = hashlib.sha256(raw).hexdigest()
            got[kind] = raw
            (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")   # survive an interruption
        if got:
            rows = gdelt_rows(tid, got.get("vol"), got.get("tone"), end)
            months = sorted({r["period"] for r in rows})
            man["themes"][tid] = {**t, "parts": sorted(got), "query_sent": gdelt.phrase(t["query"], t.get("language", "any")), "rows": len(rows),
                                  "months": len(months), "first": months[0] if months else None, "last": months[-1] if months else None}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return out


def load_gdelt(name: str, files: dict[str, str], end: str) -> tuple[pd.DataFrame, dict]:
    root = D.data_dir() / name
    inputs, raws = {}, {}
    for rel, digest in sorted(files.items()):
        inputs[str(root / rel)] = D.checked(root / rel, digest)
        tid, kind, _ = Path(rel).name.rsplit(".", 2)
        raws.setdefault(tid, {})[kind] = (root / rel).read_bytes()
    rows = []
    for tid in sorted(raws):
        rows += gdelt_rows(tid, raws[tid].get("vol"), raws[tid].get("tone"), date.fromisoformat(end))
    return _canonical(rows), inputs

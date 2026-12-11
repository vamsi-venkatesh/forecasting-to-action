"""P10 early-signal data (PROTOCOL.md section 15.1): download once (network), then load from the cache only.

Everything lives under THESIS_DATA_DIR/early_signals_20261119/ (raw files + one top-level manifest.json with the URL
without any key, retrieval time, sha256 and licence of every raw file). Runs never touch the network: `load_signal`
re-hashes every raw file against the checksums in EARLY_SOURCES (git holds the checksums, never the data) and returns
the canonical vintage table of rq1_data (indicator_id, period, value, available_at).

Signals
  A   GASREGW  weekly US regular gasoline price, ALFRED vintages (rq1_data.fetch_alfred); available = realtime_start + 2 days
  B1  TOTALNSA total vehicle sales, units, NSA, ALFRED vintages; available = realtime_start + 2 days
  B2  Google Trends, United States, categories "Trucks & SUVs" (610) and "Auto Insurance" (467), 2004-01 to the
      retrieval month, keyless explore -> widgetdata/multiline endpoints. A range this long comes back MONTHLY, each
      category scaled 0-100 to its own maximum over the range; one request per category, no stitching. A month's value
      is the aggregate of its weeks: available = month end + 3 days (the "week end + 3 days" rule applied to the
      month's last week). One snapshot, no vintages. The incomplete retrieval month is dropped.
  C   Lkw-Maut-Fahrleistungsindex, Germany, monthly, X13 JDemetra+ calendar and seasonally adjusted (GENESIS table
      42191-0001, value WERT03=X13JDKSB), from the public GENESIS-Online frontend JSON endpoint (no login). GENESIS
      gives no release date per month: available = month end + 15 days, ASSUMED. One snapshot, no vintages.
"""
from __future__ import annotations

import hashlib
import http.cookiejar
import json
import ssl
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from . import datasets as D
from . import rq1_data as RD

ROOT = "early_signals_20261119"

TRENDS_CATEGORIES = {"gt_trucks_suvs": 610, "gt_auto_insurance": 467}
TRENDS_URL = "https://trends.google.com/trends/api/"
TRENDS_LICENCE = ("Google Trends data: Google Terms of Service; Google permits use of Trends data with attribution "
                  "(https://support.google.com/trends/answer/4365538). Not verified for redistribution.")
GENESIS_URL = "https://genesis.destatis.de/genesis/api/rest/tables/42191-0001/data"
GENESIS_LICENCE = ("Statistisches Bundesamt (Destatis), GENESIS-Online, table 42191-0001, source BALM and Destatis; "
                   "Destatis states Datenlizenz Deutschland - Namensnennung - Version 2.0 for GENESIS-Online data "
                   "(https://www.govdata.de/dl-de/by-2-0); licence page not re-read on 2026-11-19.")
TOLL_SERIES = "X13JDKSB"
TOLL_ID = "de_truck_toll_ksb"

# sha256 of every cached raw file (relative to THESIS_DATA_DIR/early_signals_20261119/). Filled from the 2026-11-19
# downloads; a changed file is refused.
EARLY_SOURCES = {
    "GASREGW": {"kind": "alfred", "dir": "alfred_GASREGW", "files": {
        "raw/GASREGW.p00.json": "0598a0760c0ef59bb92c88705284ef1c8b1dea2aee3e30b9b9ad2e3a6e3933b0"}},
    "TOTALNSA": {"kind": "alfred", "dir": "alfred_TOTALNSA", "files": {
        "raw/TOTALNSA.p00.json": "71d5aee7840f1cfbc7290985d8c2622b854f9906c9143e4a5bfeb2d9528fa6a0"}},
    # retrieved 2026-11-19 17:13-17:14 UTC, range "2004-01-01 2026-11-19", resolution MONTH; 2026-11 (partial) dropped
    "TRENDS": {"kind": "trends", "dir": "google_trends", "end_exclusive": "2026-11-01", "files": {
        "raw/gt_auto_insurance.json": "d63d94993b4a6b493012d5b5cf7ebd6add64f4ed56982ea7c2d43b039a47662f",
        "raw/gt_trucks_suvs.json": "b456189260809935a680978b04305f6f7360e837008fdaa1d2b10dc7ca616dbb"}},
    # retrieved 2026-11-19 17:12:58 UTC; table last changed 2026-11-09T07:04:12Z (structure.json)
    "TOLL": {"kind": "genesis", "dir": "destatis_toll", "files": {
        "raw/42191-0001.data.json": "72177268f9fa21875d03e10d219cbaf99b764e9dd228f91edfcddb3424778d7f",
        "raw/42191-0001.information.json": "9d963bd5ae2def327f9059d41860b16abf0a3551fb7e65f528a4a8c7323e0b17",
        "raw/42191-0001.structure.json": "254affd52013dbe85091cd1e92eea55e72b75f8c7d335c18ebe9dd395102595b"}},
}


def root() -> Path:
    return D.data_dir() / ROOT


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _month_end(p) -> pd.Timestamp:
    return pd.Timestamp(p) + pd.offsets.MonthEnd(0)


# ------------------------------------------------------------------------------------------- Google Trends
def _opener():
    import certifi
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj),
                                     urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=certifi.where())))
    op.addheaders = [("User-Agent", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                                    "Chrome/120 Safari/537.36"), ("Accept-Language", "en-US")]
    return op


def _strip(raw: bytes) -> dict:
    txt = raw.decode("utf-8")
    return json.loads(txt[txt.index("{"):])


def trends_rows(cat_id: str, raw: bytes, end_exclusive: date) -> list[dict]:
    doc = _strip(raw)
    pts = doc["default"]["timelineData"]
    rows = []
    for p in pts:
        day = datetime.fromtimestamp(int(p["time"]), tz=timezone.utc).date()
        month = day.replace(day=1)
        if month >= end_exclusive:
            continue
        if not p.get("hasData", [True])[0]:
            continue
        v = float(p["value"][0])
        rows.append({"indicator_id": cat_id, "period": month.isoformat(), "value": v,
                     "available_at": (_month_end(month) + pd.Timedelta(days=3)).strftime("%Y-%m-%dT00:00:00Z")})
    return rows


def fetch_trends(tries: int = 3, pause: float = 20.0) -> dict:
    """Network. One explore + one multiline request per category; up to `tries` polite attempts. Returns a report."""
    out = root() / EARLY_SOURCES["TRENDS"]["dir"]
    (out / "raw").mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date()
    span = f"2004-01-01 {today.isoformat()}"
    report = {"time": span, "end_exclusive": today.replace(day=1).isoformat(), "attempts": [], "files": {}, "categories": {}}
    op = _opener()
    try:
        op.open("https://trends.google.com/trends/?geo=US", timeout=30).read()
    except Exception as e:
        report["attempts"].append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "item": "home", "result": repr(e)})
    for cid, cat in TRENDS_CATEGORIES.items():
        for attempt in range(tries):
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                req = {"comparisonItem": [{"keyword": "", "geo": "US", "time": span}], "category": cat, "property": ""}
                ex = _strip(op.open(TRENDS_URL + "explore?" + urllib.parse.urlencode({"hl": "en-US", "tz": "0", "req": json.dumps(req)}),
                                    timeout=60).read())
                w = [x for x in ex["widgets"] if x.get("id") == "TIMESERIES"][0]
                url = TRENDS_URL + "widgetdata/multiline?" + urllib.parse.urlencode(
                    {"hl": "en-US", "tz": "0", "req": json.dumps(w["request"]), "token": w["token"]})
                raw = op.open(url, timeout=60).read()
                rows = trends_rows(cid, raw, today.replace(day=1))
                p = out / "raw" / f"{cid}.json"
                p.write_bytes(raw)
                report["files"][f"raw/{p.name}"] = _sha(raw)
                report["categories"][cid] = {"category": cat, "resolution": w["request"].get("resolution"), "rows": len(rows),
                                             "first": rows[0]["period"], "last": rows[-1]["period"],
                                             "url": TRENDS_URL + "widgetdata/multiline (token from explore; req in raw file name)"}
                report["attempts"].append({"at": stamp, "item": cid, "result": "ok"})
                break
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if hasattr(e, "code"):
                    msg = f"HTTP {e.code}: {e}"
                report["attempts"].append({"at": stamp, "item": cid, "result": msg})
                time.sleep(pause)
        time.sleep(5)
    return report


# ------------------------------------------------------------------------------------------- GENESIS toll index
def toll_rows(raw: bytes, series: str = TOLL_SERIES) -> list[dict]:
    """JSON-stat-like cube: ids [statistic, DINSG, content, WERT03, MONAT, JAHR], row-major, last id fastest.
    Values whose status is '...' (not yet available) are dropped. Availability: month end + 15 days (ASSUMED)."""
    x = json.loads(raw)["data"][0]
    ids, size = x["id"], x["size"]
    if ids != ["statistic", "DINSG", "content", "WERT03", "MONAT", "JAHR"]:
        raise SystemExit(f"unexpected GENESIS cube layout {ids}")
    dim = x["dimension"]
    inv = lambda k: {v: c for c, v in dim[k]["category"]["index"].items()}
    w_of, m_of, y_of = inv("WERT03"), inv("MONAT"), inv("JAHR")
    nw, nm, ny = size[3], size[4], size[5]
    if len(x["value"]) != nw * nm * ny or len(x["status"]) != len(x["value"]):
        raise SystemExit("GENESIS cube size does not match its values: refused")
    rows = []
    for w in range(nw):
        if w_of[w] != series:
            continue
        for m in range(nm):
            for y in range(ny):
                i = (w * nm + m) * ny + y
                if x["status"][i] == "..." or x["value"][i] is None:
                    continue
                period = date(int(y_of[y]), int(m_of[m].replace("MONAT", "")), 1)
                rows.append({"indicator_id": TOLL_ID, "period": period.isoformat(), "value": float(x["value"][i]),
                             "available_at": (_month_end(period) + pd.Timedelta(days=15)).strftime("%Y-%m-%dT00:00:00Z")})
    return sorted(rows, key=lambda r: r["period"])


def fetch_toll() -> dict:
    import certifi
    out = root() / EARLY_SOURCES["TOLL"]["dir"]
    (out / "raw").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    req = urllib.request.Request(GENESIS_URL, headers={"User-Agent": "thesis-research-client/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=120, context=ssl.create_default_context(cafile=certifi.where())) as r:
        raw = r.read(16 * 1024 * 1024)
    rows = toll_rows(raw)
    for extra in ("structure", "information"):        # table metadata (last change, licence) kept beside the data
        rq = urllib.request.Request(GENESIS_URL.replace("/data", "/" + extra), headers={"User-Agent": "thesis-research-client/1.0"})
        with urllib.request.urlopen(rq, timeout=120, context=ssl.create_default_context(cafile=certifi.where())) as r:
            (out / "raw" / f"42191-0001.{extra}.json").write_bytes(r.read(4 * 1024 * 1024))
    p = out / "raw" / "42191-0001.data.json"
    p.write_bytes(raw)
    files = {f"raw/{q.name}": _sha(q.read_bytes()) for q in sorted((out / "raw").iterdir())}
    return {"retrieved_utc": stamp, "url": GENESIS_URL, "files": files, "series": TOLL_SERIES, "rows": len(rows),
            "first": rows[0]["period"], "last": rows[-1]["period"]}


# ------------------------------------------------------------------------------------------------ load
def load_signal(name: str) -> tuple[pd.DataFrame, dict]:
    s = EARLY_SOURCES[name]
    if not s["files"]:
        raise SystemExit(f"signal {name}: not obtained (no recorded files)")
    base = root() / s["dir"]
    inputs = {str(base / rel): D.checked(base / rel, dig) for rel, dig in sorted(s["files"].items())}
    if s["kind"] == "alfred":
        return RD.load_alfred(f"{ROOT}/{s['dir']}", s["files"])
    if s["kind"] == "trends":
        end = date.fromisoformat(s["end_exclusive"])
        rows = []
        for rel in sorted(s["files"]):
            rows += trends_rows(Path(rel).stem, (base / rel).read_bytes(), end)
        return RD._canonical(rows), inputs
    if s["kind"] == "genesis":
        return RD._canonical(toll_rows((base / "raw/42191-0001.data.json").read_bytes())), inputs
    raise SystemExit(f"unknown kind {s['kind']}")

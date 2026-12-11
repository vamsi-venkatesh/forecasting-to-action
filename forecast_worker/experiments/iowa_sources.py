"""Fixed external factors for the Iowa case study (package C1): cached raw files (outside git) and their sha256 (in git).

Rules (docs/forecast/thesis/PROTOCOL_IOWA.md, section 4): the list below is FIXED before any model is fitted; at most 25
series (F1 calendar columns do not count). Nothing here fits a model or relates a factor to a target.

Where each factor comes from
  * F2-F4 from ALFRED, already cached by rq1_sources (CPIAUCNS, UMCSENT, UNRATE, RSAFSNA, RSDBSN, RSFSDPN): the same
    files and checksums are reused, nothing is downloaded again;
  * F2/F3 from the product's signal catalogue (`signal_catalog.fetch`): alcohol CPI (US city average, Midwest), average
    hourly earnings, gasoline. Rows are cached as returned and checksummed (`fetch_catalogue`);
  * F5 Iowa economy from ALFRED (`rq1_data.fetch_alfred`, full vintages) into `iowa_f5_alfred`;
  * F6 weather from NOAA NCEI nClimDiv statewide monthly files (public domain), state code 013 (Iowa);
  * F7 the GDELT phrase counts already cached by rq1_sources.
A run re-reads the cached files, refuses a changed checksum and never touches the network (the `fetch_*` functions are
the only network code and are only called by the one-off download step).

Availability (`available_at` of a month's value):
  * vintage sources: the first ALFRED release of that month + 2 days (the fred.py rule). Months whose first row is the
    series' first stored vintage were back-filled when ALFRED storage began: there the recorded delay of the series is
    applied instead (basis "backfill_delay"); revisions are then not covered for those months;
  * catalogue series without vintages: month end + the catalogue's recorded lag (basis "delay");
  * weather: month end + 10 days (basis "delay"); GDELT: the day after the month ends, as in rq1;
  * calendar: always known (computed; `calendar_table`).
"""
from __future__ import annotations

import hashlib
import json
import re
import ssl
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from . import datasets as D
from . import rq1_data as RD
from .rq1_sources import SOURCES as RQ1_SOURCES

NOAA_LISTING = "https://www.ncei.noaa.gov/pub/data/cirs/climdiv/"
NOAA_HOSTS = ("www.ncei.noaa.gov", "ncei.noaa.gov")
NOAA_LICENCE = ("NOAA NCEI nClimDiv statewide monthly files: US government work, public domain "
                "(https://www.ncei.noaa.gov/pub/data/cirs/climdiv/state-readme.txt)")
IOWA_STATE_CODE = "013"                     # nClimDiv state code of Iowa (alphabetical: ... IL 011, IN 012, IA 013)
WEATHER_DELAY_DAYS = 10                     # protocol section 4: month end + 10 days
CLIENT = "thesis-research-client/1.0"       # generic client identification; no personal data in any request

F5_SERIES = ["IAUR", "IANA", "PMAIZMTUSDM", "PSOYBUSDM"]
CATALOGUE_IDS = ["fred.cusr0000saf116", "fred.cuur0200saf116", "fred.ces0500000003", "bls.apu00007471a"]
NOAA_FILES = {"tmpcst": "mean temperature (deg F), element 02", "pcpnst": "precipitation (inches), element 01"}

# ---- recorded checksums of the files downloaded for the Iowa study (filled in by the one-off download, 2026-11-15)
SOURCES: dict[str, dict] = {
    "iowa_f5_alfred": {"source": "alfred", "retrieved": "2026-11-15T12:19:19+00:00", "files": {
        "raw/IANA.p00.json": "c30a0d0fa245d9af55a8fdb07af6920206cc710e248686e92156ed27d496ab20",
        "raw/IAUR.p00.json": "a9d39d19af9a2c673bf698a937fec6b01d413d205ed19c2eac32d8730411f86a",
        "raw/PMAIZMTUSDM.p00.json": "51707fd4bdc6611ea6928e4dc1867e3570d721557ac7953251ee2dc596659e4e",
        "raw/PSOYBUSDM.p00.json": "f00db64d930c41390e80975ae6738d23bf8f5d47846f6942f7d6d4a523e60caf"}},
    "iowa_catalogue": {"source": "catalogue", "retrieved": "2026-11-15T12:19:39+00:00", "files": {
        "raw/bls.apu00007471a.json": "72d561e704d4d639ac2866387e22c4ee79285ed2d372d0abcb33e01ed9cf90ea",
        "raw/fred.ces0500000003.json": "ff70150a426c66182ab382eea954ba5944095985d7b6d45c621f318ae1c7709e",
        "raw/fred.cusr0000saf116.json": "ef97123992c8cb63ffdfb5dcca6d8c1d3c1e8d3fe6bb856d726524e42391c0cf",
        "raw/fred.cuur0200saf116.json": "cc0e3a027f15c03646aa32d5fd3a30c1018b6ac35a48587f6ce8e7dcf3a1a39b"}},
    "iowa_noaa": {"source": "noaa", "retrieved": "2026-11-15T12:19:41+00:00", "files": {
        "raw/climdiv-pcpnst-v1.0.0-20261105": "8564f830b67f7ebae9791d824fda5fa8f6f952ae8ff8b68d2b3829f596499af6",
        "raw/climdiv-tmpcst-v1.0.0-20261105": "9a5c6adaccbf2e66e6255658e065775b22c2205902b3b392a6df643b1fa7b065",
        "raw/state-readme.txt": "b77187cdddfa6ef87c5a5c8eeee2321cbda85e03c0aa6318e547c05236428416"}},
}

GDELT_US = {"us_consumer_spending": "consumer spending", "us_layoffs": "layoffs", "us_retail_sales": "retail sales"}


def _alfred_subset(source: str, series: list[str]) -> dict[str, str]:
    files = RQ1_SOURCES[source]["files"]
    out = {rel: d for rel, d in files.items() if Path(rel).name.split(".p")[0] in series}
    missing = set(series) - {Path(r).name.split(".p")[0] for r in out}
    if missing:
        raise SystemExit(f"{source}: no cached file for {sorted(missing)}")
    return out


# ------------------------------------------------------------------------------------------------ the factor list
# id, group, source ("rq1:<name>" cached ALFRED, "iowa_f5_alfred", "catalogue", "noaa", "gdelt"), title, unit,
# delay_days = days after the month ends: for vintage series the median measured on genuine releases
# (`measured_delays`, 2026-11-15; used only for back-filled months), for the others the catalogue's / protocol's recorded delay.
FACTORS: list[dict] = [
    {"id": "CPIAUCNS", "group": "F2", "src": "us_indicators_alfred", "kind": "alfred", "title": "CPI all items, all urban consumers, US city average", "adj": "NSA", "delay_days": 24},
    {"id": "fred.cusr0000saf116", "group": "F2", "src": "iowa_catalogue", "kind": "catalogue", "title": "CPI alcoholic beverages, US city average (catalogue; the NSA US index is not in the catalogue)", "adj": "SA", "delay_days": 15},
    {"id": "fred.cuur0200saf116", "group": "F2", "src": "iowa_catalogue", "kind": "catalogue", "title": "CPI alcoholic beverages, Midwest region", "adj": "NSA", "delay_days": 15},
    {"id": "UMCSENT", "group": "F3", "src": "us_indicators_alfred", "kind": "alfred", "title": "University of Michigan consumer sentiment", "adj": "NSA", "delay_days": 0},
    {"id": "UNRATE", "group": "F3", "src": "us_indicators_alfred", "kind": "alfred", "title": "US civilian unemployment rate", "adj": "SA", "delay_days": 7},
    {"id": "fred.ces0500000003", "group": "F3", "src": "iowa_catalogue", "kind": "catalogue", "title": "Average hourly earnings, all employees, total private", "adj": "SA", "delay_days": 7},
    {"id": "bls.apu00007471a", "group": "F3", "src": "iowa_catalogue", "kind": "catalogue", "title": "Gasoline, all types, per gallon, US city average", "adj": "NSA", "delay_days": 20},
    {"id": "RSAFSNA", "group": "F4", "src": "us_retail_alfred", "kind": "alfred", "title": "Advance retail sales: retail trade and food services", "adj": "NSA", "delay_days": 17},
    {"id": "RSDBSN", "group": "F4", "src": "us_retail_alfred", "kind": "alfred", "title": "Advance retail sales: food and beverage stores", "adj": "NSA", "delay_days": 45},
    {"id": "RSFSDPN", "group": "F4", "src": "us_retail_alfred", "kind": "alfred", "title": "Advance retail sales: food services and drinking places", "adj": "NSA", "delay_days": 45},
    {"id": "IAUR", "group": "F5", "src": "iowa_f5_alfred", "kind": "alfred", "title": "Unemployment rate in Iowa", "adj": "SA", "delay_days": 20},
    {"id": "IANA", "group": "F5", "src": "iowa_f5_alfred", "kind": "alfred", "title": "All employees, total nonfarm, Iowa", "adj": "SA", "delay_days": 20},
    {"id": "PMAIZMTUSDM", "group": "F5", "src": "iowa_f5_alfred", "kind": "alfred", "title": "Global price of corn (US dollars per metric ton)", "adj": "NSA", "delay_days": 40},
    {"id": "PSOYBUSDM", "group": "F5", "src": "iowa_f5_alfred", "kind": "alfred", "title": "Global price of soybeans (US dollars per metric ton)", "adj": "NSA", "delay_days": 40},
    {"id": "noaa.ia.tmean_f", "group": "F6", "src": "iowa_noaa", "kind": "noaa", "title": "Iowa statewide mean temperature (deg F), nClimDiv", "adj": "NSA", "delay_days": WEATHER_DELAY_DAYS},
    {"id": "noaa.ia.precip_in", "group": "F6", "src": "iowa_noaa", "kind": "noaa", "title": "Iowa statewide precipitation (inches), nClimDiv", "adj": "NSA", "delay_days": WEATHER_DELAY_DAYS},
] + [{"id": f"{t}:{k}", "group": "F7", "src": "gdelt_themes", "kind": "gdelt", "adj": "NSA", "delay_days": 1,
      "title": f"GDELT English-language news: {'volume share of' if k == 'vol' else 'average tone of'} the phrase \"{q}\" (monthly)"}
     for t, q in GDELT_US.items() for k in ("vol", "tone")]
MAX_FACTORS = 25
assert len(FACTORS) <= MAX_FACTORS and len({f["id"] for f in FACTORS}) == len(FACTORS)
SNOWFALL = "not available: nClimDiv and Climate-at-a-Glance publish no statewide monthly snowfall series"


def factor_ids() -> list[str]:
    return [f["id"] for f in FACTORS]


# ------------------------------------------------------------------------------------------- network (one-off only)
def _http(url: str, *, limit: int = 64 * 1024 * 1024, hosts: tuple[str, ...] = NOAA_HOSTS) -> tuple[bytes, str]:
    import certifi
    try:
        req = urllib.request.Request(url, headers={"User-Agent": CLIENT})
        with urllib.request.urlopen(req, timeout=120, context=ssl.create_default_context(cafile=certifi.where())) as r:
            if urlsplit(r.url).hostname not in hosts:
                raise ValueError()
            raw = r.read(limit + 1)
            final = r.url
    except Exception:
        raise SystemExit(f"request to {urlsplit(url).hostname} failed: {url}") from None
    if len(raw) > limit:
        raise SystemExit(f"{url}: response over {limit} bytes, refused")
    return raw, final


def _write_manifest(out: Path, man: dict) -> None:
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


def fetch_f5(name: str = "iowa_f5_alfred") -> Path:
    """Network, once. ALFRED vintages of the four F5 series (key read by fred.key(), never printed or stored)."""
    return RD.fetch_alfred(F5_SERIES, name, {"package": "C1 Iowa case study", "group": "F5 Iowa economy"})


def fetch_catalogue(name: str = "iowa_catalogue") -> Path:
    """Network, once. Reads the catalogue series through the product's own `signal_catalog.fetch` and caches the rows
    exactly as returned (one JSON file per series), with a manifest."""
    from .. import signal_catalog as SC
    out = D.data_dir() / name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    rows, read, failed = SC.fetch(CATALOGUE_IDS)
    if failed:
        raise SystemExit(f"catalogue fetch failed for {failed}")
    man = {"source": "forecast_worker.signal_catalog.fetch (FRED/ALFRED and BLS public API; keys not recorded)",
           "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": {}, "series": {}}
    for sid in CATALOGUE_IDS:
        mine = sorted((r for r in rows if r["indicator_id"] == sid), key=lambda r: (r["period"], r["available_at"]))
        if not mine:
            raise SystemExit(f"no rows for {sid}")
        meta = next(r for r in read if r["indicator_id"] == sid)
        body = (json.dumps({"id": sid, "meta": meta, "rows": mine}, sort_keys=True, separators=(",", ":")) + "\n").encode()
        p = out / "raw" / f"{sid}.json"
        p.write_bytes(body)
        man["files"][f"raw/{p.name}"] = hashlib.sha256(body).hexdigest()
        man["series"][sid] = {"title": meta["title"], "historical_vintages": meta["historical_vintages"], "rows": len(mine),
                              "periods": len({r["period"] for r in mine}), "first_period": min(r["period"] for r in mine),
                              "last_period": max(r["period"] for r in mine), "availability": meta["availability"]}
    _write_manifest(out, man)
    return out


def fetch_noaa(name: str = "iowa_noaa") -> Path:
    """Network, once. NOAA NCEI nClimDiv statewide monthly files (current release) and the readme describing them."""
    out = D.data_dir() / name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    listing, _ = _http(NOAA_LISTING)
    man = {"licence": NOAA_LICENCE, "state_code": IOWA_STATE_CODE, "snowfall": SNOWFALL, "files": {}, "downloads": {},
           "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    wanted = {}
    for stem in NOAA_FILES:
        hits = sorted(set(re.findall(rf'href="(climdiv-{stem}-v[0-9.]+-\d{{8}})"', listing.decode("latin-1"))))
        if not hits:
            raise SystemExit(f"NOAA listing has no climdiv-{stem} file")
        wanted[stem] = hits[-1]
    wanted["readme"] = "state-readme.txt"
    for key, fname in wanted.items():
        raw, final = _http(NOAA_LISTING + fname)
        p = out / "raw" / fname
        p.write_bytes(raw)
        man["files"][f"raw/{fname}"] = hashlib.sha256(raw).hexdigest()
        man["downloads"][fname] = {"url": NOAA_LISTING + fname, "final_url": final, "bytes": len(raw),
                                   "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                   "content": NOAA_FILES.get(key, "format description")}
        time.sleep(1)
    _write_manifest(out, man)
    return out


# ------------------------------------------------------------------------------------------------------ loading
def _month_end(period: pd.Series) -> pd.Series:
    return pd.to_datetime(period) + pd.offsets.MonthEnd(0)


def noaa_rows(tmp_raw: bytes, pcp_raw: bytes, delay_days: int = WEATHER_DELAY_DAYS) -> pd.DataFrame:
    """Iowa statewide monthly mean temperature and precipitation from the two nClimDiv files. Row id:
    state(3) + division(1, 0) + element(2: 01 precipitation, 02 temperature) + year(4), then 12 values; -99.9 / -9.99
    mean missing. A month is available at its end + `delay_days`."""
    rows = []
    for raw, element, ident in ((tmp_raw, "02", "noaa.ia.tmean_f"), (pcp_raw, "01", "noaa.ia.precip_in")):
        for line in raw.decode("ascii").splitlines():
            if len(line) < 10 or line[:3] != IOWA_STATE_CODE or line[3] != "0" or line[4:6] != element:
                continue
            year, vals = int(line[6:10]), line[10:].split()
            for m, v in enumerate(vals[:12], start=1):
                x = float(v)
                if x == (-99.9 if element == "02" else -9.99):     # nClimDiv missing-value codes
                    continue
                rows.append({"indicator_id": ident, "period": pd.Timestamp(year=year, month=m, day=1), "value": x})
    df = pd.DataFrame(rows)
    df["available_at"] = (pd.to_datetime(df["period"]) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=delay_days)).dt.tz_localize("UTC")
    return df.sort_values(["indicator_id", "period"], ignore_index=True)


def _load_noaa() -> tuple[pd.DataFrame, dict]:
    root = D.data_dir() / "iowa_noaa"
    files = SOURCES["iowa_noaa"]["files"]
    if not files:
        raise SystemExit("iowa_noaa has no recorded checksums: run the one-off download first")
    inputs = {str(root / rel): D.checked(root / rel, d) for rel, d in sorted(files.items())}
    pick = lambda stem: next((root / rel).read_bytes() for rel in files if f"climdiv-{stem}-" in rel)
    return noaa_rows(pick("tmpcst"), pick("pcpnst")), inputs


def _load_catalogue() -> tuple[pd.DataFrame, dict]:
    root = D.data_dir() / "iowa_catalogue"
    files = SOURCES["iowa_catalogue"]["files"]
    if not files:
        raise SystemExit("iowa_catalogue has no recorded checksums: run the one-off download first")
    inputs, rows = {}, []
    for rel, d in sorted(files.items()):
        inputs[str(root / rel)] = D.checked(root / rel, d)
        doc = json.loads((root / rel).read_bytes())
        for r in doc["rows"]:
            rows.append({"indicator_id": r["indicator_id"], "period": r["period"], "value": r["value"],
                         "available_at": r["available_at"], "vintage": r.get("vintage", "")})
    df = pd.DataFrame(rows)
    df["period"] = pd.to_datetime(df["period"])
    df["available_at"] = pd.to_datetime(df["available_at"], utc=True, format="ISO8601")
    return df.sort_values(["indicator_id", "period", "available_at"], ignore_index=True), inputs


def measured_delays(vint: pd.DataFrame) -> dict[str, int]:
    """Median days from a month's end to its first genuine release, per indicator (rows of the first stored vintage are
    back-filled history and are skipped). Used only to record the delay; computed from the vintages themselves."""
    out = {}
    for sid, g in vint.groupby("indicator_id"):
        first = g.sort_values("available_at").groupby("period", as_index=False).first()
        floor = g["available_at"].min()
        real = first[first["available_at"] > floor]
        lag = (real["available_at"] - (_month_end(real["period"]).dt.tz_localize("UTC"))).dt.days
        out[sid] = int(lag.median()) if len(lag) else -1
    return out


def backfill_delay(vint: pd.DataFrame, delays: dict[str, int]) -> pd.DataFrame:
    """Rows published only because ALFRED storage began (the first stored vintage, long after the month): their
    availability is the series' recorded delay after the month ends (basis "backfill_delay"); all other rows keep their
    release date (basis "vintage")."""
    v = vint.copy()
    v["basis"] = "vintage"
    first = v.groupby("indicator_id")["available_at"].transform("min")
    end = _month_end(v["period"]).dt.tz_localize("UTC")
    dly = v["indicator_id"].map(delays).astype(float)
    stale = (v["available_at"] == first) & (end + pd.to_timedelta(dly.fillna(0), unit="D") + pd.Timedelta(days=60) < first)
    v.loc[stale, "available_at"] = (end + pd.to_timedelta(dly.fillna(0), unit="D"))[stale]
    v.loc[stale, "basis"] = "backfill_delay"
    return v


def load_vintages() -> tuple[pd.DataFrame, dict]:
    """Every factor series as (indicator_id, period, value, available_at, basis); all revisions where they exist.
    Reads cached files only (checksums verified); never touches the network."""
    delays = {f["id"]: int(f["delay_days"]) for f in FACTORS}
    parts, inputs = [], {}
    for src in ("us_indicators_alfred", "us_retail_alfred"):
        ids = [f["id"] for f in FACTORS if f["src"] == src]
        v, i = RD.load_alfred(src, _alfred_subset(src, ids), ids)
        parts.append(backfill_delay(v, delays))
        inputs.update(i)
    ids = [f["id"] for f in FACTORS if f["src"] == "iowa_f5_alfred"]
    files = SOURCES["iowa_f5_alfred"]["files"]
    if not files:
        raise SystemExit("iowa_f5_alfred has no recorded checksums: run the one-off download first")
    v, i = RD.load_alfred("iowa_f5_alfred", files, ids)
    parts.append(backfill_delay(v, delays))
    inputs.update(i)
    cat, i = _load_catalogue()
    cat["basis"] = cat["vintage"].map({"release": "vintage"}).fillna("delay")
    parts.append(backfill_delay(cat[cat["basis"] == "vintage"].drop(columns="vintage"), delays))
    parts.append(cat[cat["basis"] == "delay"].drop(columns="vintage"))
    inputs.update(i)
    noaa, i = _load_noaa()
    parts.append(noaa.assign(basis="delay"))
    inputs.update(i)
    g_ids = list(GDELT_US)
    gfiles = {rel: d for rel, d in RQ1_SOURCES["gdelt_themes"]["files"].items() if Path(rel).name.split(".")[0] in g_ids}
    gd, i = RD.load_gdelt("gdelt_themes", gfiles, RQ1_SOURCES["gdelt_themes"]["end"])
    parts.append(gd.assign(basis="delay"))
    inputs.update(i)
    out = pd.concat(parts, ignore_index=True)
    out = out[out["indicator_id"].isin(factor_ids())]
    miss = set(factor_ids()) - set(out["indicator_id"])
    if miss:
        raise SystemExit(f"factors without data: {sorted(miss)}")
    return out.sort_values(["indicator_id", "period", "available_at"], ignore_index=True), inputs


def first_known(vint: pd.DataFrame) -> pd.DataFrame:
    """The value of each month as first known (earliest row): the series used in the factor panel."""
    return vint.sort_values(["indicator_id", "period", "available_at"]).drop_duplicates(["indicator_id", "period"], keep="first").reset_index(drop=True)


def factor_summary(vint: pd.DataFrame) -> pd.DataFrame:
    """One row per factor for the protocol table: first/last month, observations, vintages, delay."""
    fk = first_known(vint)
    rows = []
    meta = {f["id"]: f for f in FACTORS}
    delays = measured_delays(vint[vint["basis"].isin(["vintage", "backfill_delay"])])
    for sid, g in fk.groupby("indicator_id"):
        revs = vint[vint["indicator_id"] == sid].groupby("period").size()
        rows.append({"id": sid, "group": meta[sid]["group"], "title": meta[sid]["title"], "first": g["period"].min().strftime("%Y-%m"),
                     "last": g["period"].max().strftime("%Y-%m"), "months": int(len(g)),
                     "vintages": bool((revs > 1).any()), "recorded_delay_days": meta[sid]["delay_days"],
                     "measured_delay_days": delays.get(sid), "basis": ",".join(sorted(set(vint[vint["indicator_id"] == sid]["basis"])))})
    order = {f["id"]: i for i, f in enumerate(FACTORS)}
    return pd.DataFrame(rows).sort_values("id", key=lambda s: s.map(order), ignore_index=True)


# ------------------------------------------------------------------------------------------------ F1 calendar
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    last = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.weekday() - weekday) % 7)


def federal_holidays(year: int) -> dict[str, pd.Timestamp]:
    """US federal holidays (5 U.S.C. 6103) on their legal date; a holiday on a weekend is kept on that date (the
    observed weekday is not used). Juneteenth exists from 2021."""
    h = {"new_year": pd.Timestamp(year=year, month=1, day=1), "mlk_day": _nth_weekday(year, 1, 0, 3),
         "presidents_day": _nth_weekday(year, 2, 0, 3), "memorial_day": _last_weekday(year, 5, 0),
         "independence_day": pd.Timestamp(year=year, month=7, day=4), "labor_day": _nth_weekday(year, 9, 0, 1),
         "columbus_day": _nth_weekday(year, 10, 0, 2), "veterans_day": pd.Timestamp(year=year, month=11, day=11),
         "thanksgiving": _nth_weekday(year, 11, 3, 4), "christmas": pd.Timestamp(year=year, month=12, day=25)}
    if year >= 2021:
        h["juneteenth"] = pd.Timestamp(year=year, month=6, day=19)
    return h


NAMED_HOLIDAYS = {"thanksgiving": "thanksgiving", "christmas": "christmas", "new_year": "new_year",
                  "independence_day": "independence_day", "labor_day": "labor_day", "memorial_day": "memorial_day"}
LOCKDOWN = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-05-01"))


def calendar_table(start: str = "2012-01-01", end: str = "2026-10-01") -> pd.DataFrame:
    """F1: computed, always known. holidays = number of US federal holidays falling in the month (weekend dates
    included); named 0/1 columns; weekdays = Monday to Friday days; month_of_year; lockdown 2020-03..2021-05."""
    months = pd.date_range(start, end, freq="MS")
    rows = []
    for ds in months:
        hol = federal_holidays(ds.year)
        in_month = {k: v for k, v in hol.items() if v.month == ds.month}
        days = pd.date_range(ds, ds + pd.offsets.MonthEnd(0))
        row = {"ds": ds, "holidays": len(in_month), "weekdays": int((days.weekday < 5).sum()), "month_of_year": ds.month,
               "lockdown": int(LOCKDOWN[0] <= ds <= LOCKDOWN[1])}
        for col, key in NAMED_HOLIDAYS.items():
            row[col] = int(key in in_month)
        rows.append(row)
    cols = ["ds", "holidays", *NAMED_HOLIDAYS, "weekdays", "month_of_year", "lockdown"]
    return pd.DataFrame(rows)[cols]


# ------------------------------------------------------------------------------------------- loader hook (as rq1)
def load(spec: dict):
    """spec = {"name": "iowa_factors"} -> (vintage table, {path: sha256}) of every F2-F7 factor, all revisions;
    {"name": "iowa_calendar"} -> (F1 table, {}). Cached files only; a changed checksum is refused; never the network."""
    name = spec.get("name", "iowa_factors")
    if name == "iowa_factors":
        return load_vintages()
    if name == "iowa_calendar":
        return calendar_table(spec.get("start", "2012-01-01"), spec.get("end", "2026-10-01")), {}
    raise SystemExit(f"unknown Iowa factor source {name!r}")


def available_at_origin(vint: pd.DataFrame, origin) -> pd.DataFrame:
    """Each factor month as known at `origin` (rows published by then, the latest per month): the factor view a model
    may use at a forecast date."""
    return RD.as_of(vint, origin)

"""The large outside-signal catalogue: thousands of monthly series from official public APIs, each one CHECKED when
the catalogue is built (readable now, at least 96 monthly observations, updated within the last 6 months), with its
source, licence, area and publication lag. Built by `python -m forecast_worker.signal_catalog build`, stored in
forecast_worker/data/signals.json.gz. A series is never invented: every entry is something the builder read.

Sources (all free, no key): Eurostat (short-term business statistics, surveys, prices, labour, energy) for Germany,
the euro area, the EU and its member states; ECB exchange rates; OECD composite leading indicators and key economic
indicators for ~40 economies; BIS policy rates and effective exchange rates; World Bank commodity prices.
De-duplicated: per concept, one unit and one seasonal adjustment (the longest; growth rates excluded).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).with_name('data') / 'signals.json.gz'
AREAS = {'growth': 'Economy & growth', 'rates': 'Monetary policy & interest rates', 'prices': 'Inflation & prices',
         'industry': 'Industry & business climate', 'trade': 'Foreign trade & supply chains', 'energy': 'Energy & commodities',
         'demand': 'Consumption & demand', 'labour': 'Labour market', 'news': 'Media & news'}
# all of Europe that Eurostat covers: the EU27 and its aggregates, EFTA and candidate countries
GEOS = ['DE', 'EA21', 'EU27_2020', 'FR', 'IT', 'ES', 'NL', 'BE', 'AT', 'PL', 'CZ', 'SE', 'DK', 'HU', 'PT', 'IE', 'FI', 'SK', 'SI', 'RO', 'BG',
        'HR', 'GR', 'LT', 'LV', 'EE', 'LU', 'CY', 'MT', 'NO', 'CH', 'IS', 'TR', 'RS', 'MK', 'ME', 'AL', 'BA']
# dataset -> (area, publication lag in days after the period ends)
EUROSTAT = {
    'sts_inpr_m': ('industry', 45), 'sts_inppd_m': ('prices', 40), 'sts_inppnd_m': ('prices', 40), 'sts_inpi_m': ('trade', 45),
    'sts_trtu_m': ('demand', 40), 'sts_setu_m': ('demand', 65), 'sts_copr_m': ('industry', 55), 'sts_cobp_m': ('industry', 75),
    'ei_bssi_m_r2': ('industry', 2), 'ei_bsin_m_r2': ('industry', 2), 'ei_bsco_m': ('demand', 2), 'ei_bsrt_m_r2': ('demand', 2),
    'ei_bsbu_m_r2': ('industry', 2), 'ei_bsse_m_r2': ('demand', 2), 'prc_hicp_minr': ('prices', 20), 'une_rt_m': ('labour', 35),
    'nrg_cb_gasm': ('energy', 70), 'nrg_cb_oilm': ('energy', 70), 'nrg_cb_em': ('energy', 70), 'irt_lt_mcby_m': ('rates', 10),
}
ES_URL = 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{ds}?geo={geo}&lang=en'
LIC = {'BLS': 'U.S. Bureau of Labor Statistics, public domain; https://www.bls.gov/opub/copyright-information.htm',
       'FRED': 'FRED/ALFRED (Federal Reserve Bank of St. Louis); source-specific rights apply; https://fred.stlouisfed.org/legal/',
       'ONS': 'UK Office for National Statistics, Open Government Licence v3.0 (read via DBnomics)',
       'IMF': 'IMF data, free reuse with attribution (CC BY 4.0); https://www.imf.org/en/About/copyright-and-terms',
       'Eurostat': 'Eurostat reuse with attribution; https://ec.europa.eu/eurostat/help/copyright-notice',
       'ECB': 'ECB statistical data reuse with attribution; https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html',
       'OECD': 'OECD data, CC BY 4.0; https://www.oecd.org/en/about/terms-conditions.html',
       'BIS': 'BIS statistics, free reuse with attribution; https://www.bis.org/terms_conditions.htm',
       'World Bank': 'World Bank Commodity Price Data (Pink Sheet), CC BY 4.0'}
BULK = {  # fixed bulk files: every series of the catalogue entry is a row-match inside one of these
    'ecb-exr': ('ECB', 'https://data-api.ecb.europa.eu/service/data/EXR/M..EUR.SP00.A?format=csvdata', 'trade', 2),
    'oecd-cli': ('OECD', 'https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/.M.LI+BCICP+CCICP...AA...H?format=csvfilewithlabels', 'growth', 45),
    'oecd-kei': ('OECD', 'https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/.M.....?startPeriod=2000-01&format=csvfilewithlabels', 'growth', 45),
    'bis-pol': ('BIS', 'https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/M.?format=csv', 'rates', 2),
    'bis-eer': ('BIS', 'https://stats.bis.org/api/v2/data/dataflow/BIS/WS_EER/1.0/M..B.?format=csv', 'trade', 20),
}
KEI_AREA = {'PRVM': 'industry', 'PR': 'industry', 'CPI': 'prices', 'PP': 'prices', 'UNEMP': 'labour', 'UR': 'labour', 'IR3TIB': 'rates',
            'IRLT': 'rates', 'SHARE': 'growth', 'SP': 'growth', 'XTEXVA01': 'trade', 'EX': 'trade', 'IM': 'trade', 'RS': 'demand',
            'TOVM': 'demand', 'BCICP': 'industry', 'CCICP': 'demand', 'LI': 'growth', 'EMP': 'labour'}
ADJ = {'SCA': 0, 'CA': 1, 'SA': 2, 'Y': 1, 'S': 2, 'NSA': 3, 'N': 3, '_Z': 3}
UNIT = {'I21': 0, 'I15': 1, 'I25': 2, 'I10': 3, 'BAL': 0, 'PC_ACT': 0, 'IX': 0}


def _get(url: str, limit: int = 400 * 1024 * 1024) -> bytes:
    from .indicators import _fetch
    return _fetch({'url': url, 'format': 'bulk', 'provider': 'catalogue'} | {'_limit': limit})


def _month(p: str) -> str | None:
    p = str(p)
    if len(p) == 8 and p[4:6] == '-M' and p[6:].isdigit():          # IMF: 2001-M01
        return f'{p[:4]}-{p[6:]}'
    return p[:7] if len(p) >= 7 and p[4] == '-' and p[5:7].isdigit() else (f'{p[:4]}-{p[5:7]}' if len(p) == 7 and p[4] == 'M' else None)


def _ok(periods: list[str], cutoff: str) -> bool:
    return len(periods) >= 96 and max(periods) >= cutoff


def _pick(variants: list[tuple[dict, list[str]]], unit_dim: str | None, adj_dim: str | None):
    """One variant per concept: no growth rates; the longest; then preferred adjustment and unit."""
    keep = [v for v in variants if not (unit_dim and str(v[0].get(unit_dim, '')).startswith(('PCH', 'RCH', 'PC_PRE', 'GR')))]
    if not keep:
        return None
    return min(keep, key=lambda v: (-len(v[1]), ADJ.get(v[0].get(adj_dim, ''), 4) if adj_dim else 0,
                                     UNIT.get(v[0].get(unit_dim, ''), 5) if unit_dim else 0))


# ------------------------------------------------------------------ Eurostat: one cube per dataset and country

def eurostat_series(raw: bytes) -> tuple[dict, list[tuple[dict, list[tuple[str, float]]]]]:
    d = json.loads(raw)
    dims, size = d['id'], d['size']
    cats = {k: d['dimension'][k]['category'] for k in dims}
    index = {k: {v: c for c, v in cats[k]['index'].items()} for k in dims}
    times = index['time']
    vals = d.get('value') or {}
    items = vals.items() if isinstance(vals, dict) else enumerate(vals)
    nt = size[-1]
    strides = [math.prod(size[i + 1:]) for i in range(len(size))]
    series: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for k, v in items:
        if v is None:
            continue
        k = int(k)
        m = _month(times[k % nt])
        if m:
            series[k // nt].append((m, float(v)))
    out = []
    for s, obs in series.items():
        pos, key = s * nt, {}
        for i, dim in enumerate(dims[:-1]):
            key[dim] = index[dim][(pos // strides[i]) % size[i]]
        out.append((key, sorted(obs)))
    labels = {k: cats[k].get('label', {}) for k in dims}
    return {'label': d.get('label', ''), 'labels': labels}, out


# one code per economy, whichever source names it (IMF/OECD use ISO3, Eurostat/BIS ISO2; Eurostat writes Greece EL)
ISO2 = {'USA': 'US', 'CHN': 'CN', 'JPN': 'JP', 'IND': 'IN', 'GBR': 'GB', 'UK': 'GB', 'BRA': 'BR', 'CAN': 'CA', 'KOR': 'KR', 'MEX': 'MX', 'DEU': 'DE', 'FRA': 'FR',
        'ITA': 'IT', 'ESP': 'ES', 'TUR': 'TR', 'POL': 'PL', 'CHE': 'CH', 'AUS': 'AU', 'ZAF': 'ZA', 'IDN': 'ID', 'SAU': 'SA', 'NLD': 'NL', 'BEL': 'BE', 'AUT': 'AT',
        'CZE': 'CZ', 'SWE': 'SE', 'DNK': 'DK', 'HUN': 'HU', 'NOR': 'NO', 'RUS': 'RU', 'ARG': 'AR', 'CHL': 'CL', 'COL': 'CO', 'ISR': 'IL', 'NZL': 'NZ', 'SGP': 'SG',
        'THA': 'TH', 'MYS': 'MY', 'PHL': 'PH', 'VNM': 'VN', 'EGY': 'EG', 'NGA': 'NG', 'PRT': 'PT', 'IRL': 'IE', 'FIN': 'FI', 'GRC': 'GR', 'EL': 'GR', 'ROU': 'RO',
        'SVK': 'SK', 'SVN': 'SI', 'BGR': 'BG', 'HRV': 'HR', 'LTU': 'LT', 'LVA': 'LV', 'EST': 'EE', 'LUX': 'LU', 'ISL': 'IS', 'PER': 'PE', 'HKG': 'HK', 'TWN': 'TW'}
GEO_NAMES = {'PT': 'Portugal', 'IE': 'Ireland', 'FI': 'Finland', 'SK': 'Slovakia', 'SI': 'Slovenia', 'RO': 'Romania', 'BG': 'Bulgaria', 'HR': 'Croatia',
             'GR': 'Greece', 'EL': 'Greece', 'LT': 'Lithuania', 'LV': 'Latvia', 'EE': 'Estonia', 'LU': 'Luxembourg', 'CY': 'Cyprus', 'MT': 'Malta', 'NO': 'Norway',
             'CH': 'Switzerland', 'IS': 'Iceland', 'TR': 'Türkiye', 'RS': 'Serbia', 'MK': 'North Macedonia', 'ME': 'Montenegro', 'AL': 'Albania', 'BA': 'Bosnia and Herzegovina',
             'DE': 'Germany', 'EA21': 'Euro area', 'EU27_2020': 'EU27', 'FR': 'France', 'IT': 'Italy', 'ES': 'Spain', 'NL': 'Netherlands',
             'BE': 'Belgium', 'AT': 'Austria', 'PL': 'Poland', 'CZ': 'Czechia', 'SE': 'Sweden', 'DK': 'Denmark', 'HU': 'Hungary'}
ES_TSV = 'https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/{ds}?format=TSV&compressed=true'
ES_LABELS = 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{ds}?geo=DE&sinceTimePeriod=2026-01&lang=en'
ES_SERIES = 'https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/{ds}/{key}?format=SDMX-CSV'


def _tsv_series(raw: bytes, geos: set[str]):
    """Eurostat's whole-dataset TSV (gzip): one line per series, '<codes>\\TIME' then one column per period."""
    import gzip as gz
    text = io.TextIOWrapper(gz.GzipFile(fileobj=io.BytesIO(raw)), encoding='utf-8')
    head = next(text).rstrip('\n').split('\t')
    dims = head[0].split('\\')[0].split(',')
    periods = [_month(p.strip()) for p in head[1:]]
    gi = dims.index('geo') if 'geo' in dims else None
    for line in text:
        cells = line.rstrip('\n').split('\t')
        codes = cells[0].split(',')
        if gi is not None and codes[gi] not in geos:
            continue
        obs = []
        for p, c in zip(periods, cells[1:]):
            v = c.strip().split(' ')[0]
            if p and v not in (':', ''):
                try:
                    obs.append((p, float(v)))
                except ValueError:
                    pass
        yield dict(zip(dims, codes)), dims, obs


def build_eurostat(cutoff: str, log) -> list[dict]:
    entries = []
    geos = set(GEOS)
    for ds, (area, lag) in EUROSTAT.items():
        try:
            labels = eurostat_series(_get(ES_LABELS.format(ds=ds)))[0]
        except (Exception, SystemExit):
            labels = {'label': ds, 'labels': {}}
        try:
            raw = _get(ES_TSV.format(ds=ds))
        except (Exception, SystemExit) as exc:
            log(f'  {ds}: skipped ({str(exc)[:80]})')
            continue
        concept, order, n_series = defaultdict(list), None, 0
        for key, dims, obs in _tsv_series(raw, geos):
            order = order or dims
            n_series += 1
            if key.get('freq', 'M') != 'M' or not obs:
                continue
            unit_dim = 'unit' if 'unit' in key else None
            adj_dim = 's_adj' if 's_adj' in key else None
            c = tuple((k, v) for k, v in key.items() if k not in ('freq', unit_dim, adj_dim))
            concept[c].append((key, [p for p, _ in obs]))
        del raw
        unit_dim = 'unit' if order and 'unit' in order else None
        adj_dim = 's_adj' if order and 's_adj' in order else None
        geo_names = {**{g: g for g in GEOS}, **labels['labels'].get('geo', {}), **GEO_NAMES}
        kept = 0
        for c, variants in concept.items():
            best = _pick(variants, unit_dim, adj_dim)
            if not best or not _ok(best[1], cutoff):
                continue
            key, periods = best
            geo = key.get('geo', 'EU')
            parts = [labels['labels'].get(k, {}).get(v, v) for k, v in key.items() if k not in ('freq', 'geo', unit_dim, adj_dim)]
            code = '.'.join(str(v) for k, v in key.items() if k not in ('freq', 'geo'))
            entries.append({'id': f'es.{ds}.{geo}.{code}'.lower(), 'provider': 'Eurostat', 'area': area, 'geo': geo,
                            'title': f"{geo_names.get(geo, geo)}: {' · '.join(parts)}"[:180], 'dataset': labels['label'][:90] or ds,
                            'unit': key.get(unit_dim) if unit_dim else None, 'adj': key.get(adj_dim) if adj_dim else None,
                            'first': min(periods), 'last': max(periods), 'n': len(periods), 'lag_days': lag,
                            'fetch': {'p': 'es', 'ds': ds, 'dims': [d for d in order], 'key': key}})
            kept += 1
        log(f'  {ds}: {n_series} series in {len(geos)} areas, {len(concept)} concepts, {kept} kept')
        time.sleep(2)
    return entries


# ------------------------------------------------------------------ bulk CSV sources

def _csv(raw: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


KEI_DIMS = ['REF_AREA', 'FREQ', 'MEASURE', 'UNIT_MEASURE', 'ACTIVITY', 'ADJUSTMENT', 'TRANSFORMATION']


def _fetch_spec(name: str, url: str, match: dict) -> dict:
    """How a run reads this one series later: small bulk files are shared; the large OECD KEI file is not
    re-read for a run, each of its series is asked for by its own key."""
    if name == 'oecd-kei':
        key = '.'.join(match.get(d, '') for d in KEI_DIMS)
        return {'p': 'csv', 'url': f'https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/{key}?format=csvfile', 'match': match}
    return {'p': 'csv', 'url': url, 'match': match}


def build_bulk(cutoff: str, log) -> list[dict]:
    entries = []
    for name, (prov, url, area, lag) in BULK.items():
        try:
            rows = _csv(_get(url))
        except (Exception, SystemExit) as exc:
            log(f'  {name}: skipped ({str(exc)[:80]})')
            continue
        tcol = 'TIME_PERIOD' if 'TIME_PERIOD' in rows[0] else next(c for c in rows[0] if c.upper().startswith('TIME_PERIOD'))
        skip = {tcol, 'OBS_VALUE', 'OBS_STATUS', 'OBS_CONF', 'OBS_PRE_BREAK', 'OBS_COM', 'DECIMALS', 'UNIT_MULT', 'TIME_FORMAT',
                'BREAKS', 'COLLECTION', 'COMPILING_ORG', 'DATAFLOW', 'BASE_PER', 'TITLE', 'TITLE_TS', 'TITLE_COMPL', 'SOURCE_REF',
                'SUPP_INFO_BREAKS', 'COMPILATION', 'DOM_SER_IDS', 'UNIT_INDEX_BASE', 'PUBL_ECB', 'PUBL_MU', 'PUBL_PUBLIC',
                'SOURCE_AGENCY', 'TIME_HORIZ', 'METHODOLOGY', 'KEY', 'STRUCTURE', 'STRUCTURE_ID', 'STRUCTURE_NAME', 'ACTION', 'Time period', 'Observation value', 'Observation status',
                'Unit multiplier', 'Decimals', 'Base period', 'Time horizon', 'Methodology', 'Dataflow', 'Observation confidentiality'}
        codes = [c for c in rows[0] if c not in skip and not c.startswith(('Obs', 'OBS_')) and c.lower() not in ('structure', 'structure id', 'structure name', 'action', 'dataflow')]
        groups = defaultdict(list)
        title = {}
        for r in rows:
            m = _month(r.get(tcol, ''))
            if not m or r.get('OBS_VALUE') in ('', None, 'NaN'):
                continue
            # levels only: growth-rate copies of a series add nothing (growth is computed when it is tested)
            if str(r.get('TRANSFORMATION', '')).startswith('G') or r.get('UNIT_MEASURE') in ('GR', 'PA_GR'):
                continue
            key = tuple((c, r[c]) for c in codes)
            groups[key].append(m)
            title.setdefault(key, r.get('TITLE') or r.get('TITLE_TS') or '')
        kept = 0
        for key, periods in groups.items():
            k = dict(key)
            if not _ok(periods, cutoff):
                continue
            ident = list(dict.fromkeys(v for c, v in key if c.isupper() and c not in ('FREQ',) and v))
            labels = [v for c, v in key if not c.isupper() and v and c not in ('Frequency of observation',)]
            area_k = area
            if name in ('oecd-kei', 'oecd-cli'):
                area_k = KEI_AREA.get(k.get('MEASURE', ''), area)
            t = title[key] or ' · '.join(dict.fromkeys(labels))
            entries.append({'id': f"{name}.{'.'.join(ident)}".lower()[:160], 'provider': prov, 'area': area_k,
                            'geo': k.get('REF_AREA') or k.get('CURRENCY'), 'title': t[:180], 'dataset': name, 'unit': k.get('UNIT_MEASURE'),
                            'adj': k.get('ADJUSTMENT'), 'first': min(periods), 'last': max(periods), 'n': len(set(periods)), 'lag_days': lag,
                            'fetch': _fetch_spec(name, url, {c: v for c, v in key if c.isupper()})})
            kept += 1
        log(f'  {name}: {len(groups)} series read, {kept} kept')
    return entries


# ------------------------------------------------------------------ IMF: monthly, worldwide

IMF_DATA = 'https://api.imf.org/external/sdmx/2.1/data/{flow}/{key}?startPeriod=2000-01&detail=dataonly'
IMF_STRUCT = 'https://api.imf.org/external/sdmx/2.1/dataflow/{agency}/{flow}/latest?references=all'
IMF_ACCEPT = 'application/vnd.sdmx.data+csv;version=1.0.0'
# flow, key (filters by position), area, publication lag in days
IMF = [('IMF.STA,CPI', '..CP01+CP02+CP03+CP04+CP045+CP05+CP06+CP07+CP072+CP08+CP09+CP10+CP11+CP12+_T.IX.M', 'prices', 45),
       ('IMF.STA,PPI', '..IX.M', 'prices', 45), ('IMF.STA,PI', '..IX.M', 'industry', 60), ('IMF.STA,ER', '...M', 'trade', 15),
       ('IMF.STA,MFS_IR', '..M', 'rates', 30), ('IMF.STA,ITG', '...M', 'trade', 60), ('IMF.STA,LS', '...M', 'labour', 60),
       ('IMF.RES,PCPS', 'all', 'energy', 10)]
GROWTH = ('PCH', 'YOY', 'POP_', '_GR', 'GR_')


def _imf_labels(agency: str, flow: str) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Dimension order and the English name of every code, from the dataflow's own structure."""
    import xml.etree.ElementTree as ET
    S = '{http://www.sdmx.org/resources/sdmxml/schemas/v2_1/structure}'; Cm = '{http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common}'
    root = ET.fromstring(_get_accept(IMF_STRUCT.format(agency=agency, flow=flow), 'application/xml'))
    lists = {cl.get('id'): {c.get('id'): next((n.text for n in c.findall(Cm + 'Name') if n.get('{http://www.w3.org/XML/1998/namespace}lang') == 'en'), c.get('id'))
                            for c in cl.iter(S + 'Code')} for cl in root.iter(S + 'Codelist')}
    # a dimension's codes are named by its concept's codelist (CoreRepresentation), else by the CL_<FLOW>_<DIM> / CL_<DIM> convention
    concept_cl = {}
    for c in root.iter(S + 'Concept'):
        ref = c.find(f'{S}CoreRepresentation/{S}Enumeration/Ref')
        if ref is not None:
            concept_cl.setdefault(c.get('id'), ref.get('id'))
    dims, names = [], {}
    for d in root.iter(S + 'Dimension'):
        did = d.get('id'); dims.append(did)
        ref = d.find(f'{S}LocalRepresentation/{S}Enumeration/Ref')
        for cl in ([ref.get('id')] if ref is not None else []) + [f'CL_{flow}_{did}', concept_cl.get(did, ''), f'CL_{did}']:
            if cl in lists:
                names[did] = lists[cl]; break
        else:
            names[did] = {}
    return dims, names


def build_imf(cutoff: str, log) -> list[dict]:
    entries = []
    for flow, key, area, lag in IMF:
        agency, fl = flow.split(',')
        try:
            dims, names = _imf_labels(agency, fl)
            url = IMF_DATA.format(flow=flow, key=key)
            rows = _csv(_get_accept(url, IMF_ACCEPT))
        except (Exception, SystemExit) as exc:
            log(f'  imf {fl}: skipped ({str(exc)[:80]})')
            continue
        dims = [d for d in dims if d in rows[0]] if rows else dims
        freq = 'FREQUENCY' if 'FREQUENCY' in dims else 'FREQ'
        trans = [d for d in dims if 'TRANSFORMATION' in d]
        series: dict[tuple, list[str]] = defaultdict(list)
        for r in rows:
            m = _month(r.get('TIME_PERIOD', ''))
            if not m or r.get(freq) != 'M' or r.get('OBS_VALUE') in ('', None, 'NaN'):
                continue
            if any(any(g in (r.get(t) or '') for g in GROWTH) for t in trans):
                continue
            series[tuple((d, r.get(d, '')) for d in dims)].append(m)
        concept = defaultdict(list)
        for k, periods in series.items():
            concept[tuple((d, v) for d, v in k if d not in trans and d not in (freq, 'UNIT'))].append((dict(k), periods))
        kept = 0
        for c, variants in concept.items():
            best = max(variants, key=lambda v: len(v[1]))
            k, periods = best
            if not _ok(periods, cutoff):
                continue
            country = k.get('COUNTRY', '')
            parts = [names.get(d, {}).get(v, v) for d, v in k.items() if d not in ('COUNTRY', freq) and v not in ('', '_Z', '_T')]
            title = f"{names.get('COUNTRY', {}).get(country, country)}: {' · '.join(dict.fromkeys(parts))}"
            series_key = '.'.join(k.get(d, '') for d in dims)
            entries.append({'id': f"imf.{fl}.{series_key}".lower()[:160], 'provider': 'IMF', 'area': area, 'geo': country, 'title': title[:180],
                            'dataset': fl, 'unit': None, 'adj': None, 'first': min(periods), 'last': max(periods), 'n': len(set(periods)), 'lag_days': lag,
                            'fetch': {'p': 'csv', 'url': IMF_DATA.format(flow=flow, key=series_key), 'accept': IMF_ACCEPT, 'match': {d: k[d] for d in dims if k.get(d)}}})
            kept += 1
        log(f'  imf {fl}: {len(series)} monthly level series, {len(concept)} concepts, {kept} kept')
        del rows
    return entries


def _get_accept(url: str, accept: str) -> bytes:
    from .indicators import _fetch
    return _fetch({'url': url, 'format': 'bulk', 'provider': 'catalogue', '_limit': 400 * 1024 * 1024, '_accept': accept})


# ------------------------------------------------------------------ national statistics through DBnomics (only datasets it keeps current)

DBN = 'https://api.db.nomics.world/v22/series/{prov}/{ds}'
DBN_SETS = [('ONS', 'MM23', 'prices', 20), ('ONS', 'PPI', 'prices', 20), ('ONS', 'DIOP', 'industry', 45), ('ONS', 'IOS1', 'demand', 45),
            ('ONS', 'DRSI', 'demand', 20), ('ONS', 'LMS', 'labour', 45), ('ONS', 'MGDP', 'growth', 45), ('ONS', 'MRET', 'trade', 45),
            ('ONS', 'UNEM', 'labour', 20), ('ONS', 'EMP', 'labour', 45), ('ONS', 'TOPSI', 'industry', 45)]


def build_dbn(cutoff: str, log) -> list[dict]:
    entries = []
    for prov, ds, area, lag in DBN_SETS:
        kept = seen = 0
        for offset in range(0, 20000, 1000):
            try:
                doc = json.loads(_get(DBN.format(prov=prov, ds=ds) + f'?limit=1000&offset={offset}&observations=1'))
            except (Exception, SystemExit) as exc:
                log(f'  dbnomics {prov}/{ds}: stopped at {offset} ({str(exc)[:60]})')
                break
            docs = doc.get('series', {}).get('docs') or []
            for x in docs:
                seen += 1
                if (x.get('@frequency') or '') != 'monthly':
                    continue
                periods = [p for p, v in zip(x.get('period') or [], x.get('value') or []) if isinstance(v, (int, float))]
                if not _ok(periods, cutoff):
                    continue
                code = x['series_code']
                name = (x.get('series_name') or code).replace(' - Monthly', '')
                entries.append({'id': f'dbn.{prov}.{ds}.{code}'.lower()[:160], 'provider': prov, 'area': area, 'geo': 'GB' if prov == 'ONS' else prov,
                                'title': f'United Kingdom: {name}'[:180] if prov == 'ONS' else name[:180], 'dataset': f'{prov} {ds}', 'unit': None, 'adj': None,
                                'first': min(periods), 'last': max(periods), 'n': len(periods), 'lag_days': lag,
                                'fetch': {'p': 'dbn', 'url': f"{DBN.format(prov=prov, ds=ds)}/{code}?observations=1&format=json"}})
                kept += 1
            if len(docs) < 1000:
                break
            time.sleep(.5)
        log(f'  dbnomics {prov}/{ds}: {seen} series read, {kept} monthly kept')
    return entries


# ------------------------------------------------------------------ United States through FRED (needs the free key)

FRED_RELEASES = {9: 'demand', 10: 'prices', 13: 'industry', 18: 'rates', 27: 'industry', 46: 'prices', 50: 'labour', 51: 'trade', 54: 'demand',
                 91: 'demand', 95: 'industry', 148: 'industry', 188: 'trade', 192: 'labour', 219: 'growth', 229: 'industry', 290: 'trade',
                 292: 'industry', 321: 'industry', 351: 'industry', 352: 'demand', 374: 'industry', 376: 'demand', 377: 'demand', 436: 'demand'}


def build_fred(cutoff: str, log) -> list[dict]:
    from . import fred
    try:
        fred.key()
    except SystemExit:
        log('  fred: no key file configured, skipped')
        return []
    y, m = int(cutoff[:4]) - 8, int(cutoff[5:7])
    start_by = f'{y}-{m:02d}-01'
    entries = []
    for rid, area in FRED_RELEASES.items():
        kept = seen = 0
        best: dict[str, dict] = {}
        for offset in range(0, 50000, 1000):
            try:
                doc = fred.get('release/series', release_id=rid, filter_variable='frequency', filter_value='Monthly', limit=1000, offset=offset)
            except SystemExit as exc:
                log(f'  fred release {rid}: stopped ({exc})')
                break
            batch = doc.get('seriess') or []
            for x in batch:
                seen += 1
                if x.get('observation_end', '')[:7] < cutoff or x.get('observation_start', '9999') > start_by:
                    continue
                concept = f"{x['title']}|{x.get('units')}"
                prev = best.get(concept)
                if prev is None or (x.get('seasonal_adjustment_short') == 'SA' and prev.get('seasonal_adjustment_short') != 'SA'):
                    best[concept] = x
            if len(batch) < 1000:
                break
            time.sleep(.6)                                   # FRED allows 120 requests a minute
        for x in best.values():
            first, last = x['observation_start'][:7], x['observation_end'][:7]
            n = (int(last[:4]) - int(first[:4])) * 12 + int(last[5:7]) - int(first[5:7]) + 1
            adj = x.get('seasonal_adjustment_short')
            entries.append({'id': f"fred.{x['id']}".lower(), 'provider': 'FRED', 'area': area, 'geo': 'US',
                            'title': f"United States: {x['title']}{' (SA)' if adj == 'SA' else ''}"[:180], 'dataset': f"FRED release {rid}",
                            'unit': x.get('units_short'), 'adj': adj, 'first': first, 'last': last, 'n': n, 'lag_days': 14,
                            'fetch': {'p': 'fred', 'series_id': x['id']}})
            kept += 1
        log(f'  fred release {rid}: {seen} monthly series listed, {kept} kept')
    return entries


# ------------------------------------------------------------------ BLS (key): average prices and regional / item consumer prices

BLS_API = 'https://api.bls.gov/publicAPI/v2/timeseries/data/'
BLS_SETS = [('ap', 'prices', lambda c: True), ('cu', 'prices', lambda c: len(c) > 3 and c[3] == 'R')]


def _bls_key() -> str | None:
    path = os.environ.get('FORECAST_BLS_API_KEY_FILE', '')
    try:
        p = Path(path)
        if path and p.is_file() and not p.stat().st_mode & 0o077:
            return p.read_text().strip()
    except OSError:
        pass
    return None


def bls_get(ids: list[str], start: int, end: int) -> dict[str, list[tuple[str, float]]]:
    """Up to 50 BLS series in one call; the key never appears in output (BLS echoes it in errors: those are dropped)."""
    import urllib.request, ssl, certifi
    key = _bls_key()
    if not key:
        raise SystemExit('BLS needs its key file')
    body = json.dumps({'seriesid': ids[:50], 'startyear': str(start), 'endyear': str(end), 'registrationkey': key}).encode()
    req = urllib.request.Request(BLS_API, data=body, headers={'Content-Type': 'application/json', 'User-Agent': 'Forecasting-to-Action/1.0'})
    try:
        with urllib.request.urlopen(req, timeout=90, context=ssl.create_default_context(cafile=certifi.where())) as r:
            d = json.loads(r.read(32 * 1024 * 1024))
    except Exception:
        raise SystemExit('BLS request failed (details withheld: they can contain the key)') from None
    if d.get('status') != 'REQUEST_SUCCEEDED':
        raise SystemExit('BLS did not process the request (details withheld: they can contain the key)')
    out = {}
    for sr in (d.get('Results') or {}).get('series') or []:
        out[sr['seriesID']] = sorted((f"{x['year']}-{x['period'][1:]}", float(x['value'])) for x in sr.get('data') or []
                                     if x.get('period', '').startswith('M') and x['period'] != 'M13' and x.get('value') not in ('-', ''))
    return out


def build_bls(cutoff: str, log) -> list[dict]:
    import urllib.request
    if not _bls_key():
        log('  bls: no key file configured, skipped')
        return []
    fred_ids = {e['fetch'].get('series_id', '').upper() for e in load()['signals'] if e['provider'] == 'FRED'} if DATA.exists() else set()
    end = int(cutoff[:4]) + 1
    entries = []
    for ds, area, monthly in BLS_SETS:
        names: dict[str, str] = {}
        for off in range(0, 40000, 1000):
            try:
                d = json.loads(_get(f'https://api.db.nomics.world/v22/series/BLS/{ds}?limit=1000&offset={off}&observations=0'))
            except (Exception, SystemExit):
                break
            docs = d['series']['docs']
            for x in docs:
                c = x['series_code'].upper()
                if monthly(c) and c not in fred_ids:
                    names[c] = x.get('series_name', c).split(' – Monthly')[0]
            if len(docs) < 1000:
                break
        ids, kept = sorted(names), 0
        for i in range(0, len(ids), 50):
            try:
                got = bls_get(ids[i:i + 50], end - 10, end)       # 10 years: enough for the 8-year rule
            except SystemExit as exc:
                log(f'  bls {ds}: stopped at {i} ({exc})')
                break
            for sid, obs in got.items():
                periods = [p for p, _ in obs]
                if not _ok(periods, cutoff):
                    continue
                entries.append({'id': f'bls.{sid}'.lower(), 'provider': 'BLS', 'area': area, 'geo': 'US', 'title': f'United States: {names.get(sid, sid)}'[:180],
                                'dataset': f'BLS {ds}', 'unit': None, 'adj': 'SA' if sid[2:3] == 'S' else None, 'first': min(periods), 'last': max(periods),
                                'n': len(periods), 'lag_days': 20, 'fetch': {'p': 'bls', 'series_id': sid}})
                kept += 1
            time.sleep(.3)
        log(f'  bls {ds}: {len(names)} new monthly series named, {kept} kept')
    return entries


def build_pink(cutoff: str, log) -> list[dict]:
    from .catalog import PINK, pink_link
    import openpyxl
    raw = _get(pink_link(_get(PINK)))
    wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    rows = list(wb['Monthly Prices'].iter_rows(values_only=True)); wb.close()
    head = next(i for i, r in enumerate(rows) if r and r[0] is None and any(isinstance(c, str) and 'Crude oil' in c for c in r))
    units = rows[head + 1] if head + 1 < len(rows) else []
    entries = []
    for j, name in enumerate(rows[head]):
        if not isinstance(name, str) or not name.strip():
            continue
        periods = [f'{r[0][:4]}-{r[0][5:]}' for r in rows[head + 2:] if isinstance(r[0], str) and len(r[0]) == 7 and r[0][4] == 'M'
                   and j < len(r) and isinstance(r[j], (int, float))]
        if not _ok(periods, cutoff):
            continue
        slug = ''.join(ch if ch.isalnum() else '-' for ch in name.strip().lower()).strip('-')
        entries.append({'id': f'wb.{slug}'[:80], 'provider': 'World Bank', 'area': 'energy', 'geo': 'WORLD', 'title': f'World: {name.strip()}',
                        'dataset': 'Pink Sheet', 'unit': str(units[j]).strip('() ') if j < len(units) and units[j] else None, 'adj': None,
                        'first': min(periods), 'last': max(periods), 'n': len(periods), 'lag_days': 5,
                        'fetch': {'p': 'pink', 'column': name}})
    log(f'  world bank pink sheet: {len(entries)} kept')
    return entries


def build(out: Path = DATA, only: list[str] | None = None) -> dict:
    """Build the whole catalogue, or (only=[source names]) re-read some sources and merge them into the existing one
    (a source that was rate-limited on the first pass). Every entry kept was read and checked in its own pass."""
    now = datetime.now(timezone.utc)
    y, m = now.year, now.month - 6
    while m < 1:
        y, m = y - 1, m + 12
    cutoff = f'{y}-{m:02d}'
    log = lambda s: print(s, file=sys.stderr, flush=True)
    if only:
        global BULK
        old = load()['signals'] if out.exists() else []
        keep_bulk = {k: v for k, v in BULK.items() if k in only}
        saved, BULK = BULK, keep_bulk
        try:
            fresh = build_bulk(cutoff, log) if keep_bulk else []
        finally:
            BULK = saved
        if 'imf' in only:
            fresh += build_imf(cutoff, log)
        if 'dbn' in only:
            fresh += build_dbn(cutoff, log)
        if 'fred' in only:
            fresh += build_fred(cutoff, log)
        if 'bls' in only:
            fresh += build_bls(cutoff, log)
        if 'eurostat' in only:
            fresh += build_eurostat(cutoff, log)
        replaced = {e['provider'] for e in fresh if e['provider'] in ('IMF', 'Eurostat', 'ONS', 'FRED', 'BLS')}
        names = {e['dataset'] for e in fresh}          # a source that failed again keeps its earlier checked entries
        entries = fresh + [e for e in old if e['dataset'] not in names and e['provider'] not in replaced]
    else:
        entries = build_bulk(cutoff, log) + build_pink(cutoff, log) + build_imf(cutoff, log) + build_dbn(cutoff, log) + build_fred(cutoff, log) + build_bls(cutoff, log) + build_eurostat(cutoff, log)
    seen, unique = set(), []
    for e in entries:
        if e['id'] not in seen:
            seen.add(e['id']); unique.append(e)
    for e in unique:
        e['license'] = LIC[e['provider']]
    stats = {'built_at': now.isoformat(), 'rule': 'readable now; >= 96 monthly observations; last observation on or after ' + cutoff,
             'total': len(unique), 'by_provider': {}, 'by_area': {}, 'geos': len({e['geo'] for e in unique})}
    stats['by_geo'] = {}
    for e in unique:
        stats['by_provider'][e['provider']] = stats['by_provider'].get(e['provider'], 0) + 1
        stats['by_area'][e['area']] = stats['by_area'].get(e['area'], 0) + 1
        g = ISO2.get(e['geo'] or '', e['geo'] or '')
        stats['by_geo'][g] = stats['by_geo'].get(g, 0) + 1
    stats['geos'] = len(stats['by_geo'])
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, 'wt') as f:
        json.dump({'stats': stats, 'signals': unique}, f, separators=(',', ':'))
    return stats


_LOADED: dict | None = None


def load() -> dict:
    global _LOADED
    if _LOADED is None:
        with gzip.open(DATA, 'rt') as f:
            _LOADED = json.load(f)
        if 'by_geo' not in _LOADED['stats']:           # catalogues built before the per-economy count
            by: dict[str, int] = {}
            for e in _LOADED['signals']:
                g = ISO2.get(e['geo'] or '', e['geo'] or ''); by[g] = by.get(g, 0) + 1
            _LOADED['stats']['by_geo'] = by; _LOADED['stats']['geos'] = len(by)
        _LOADED['by_id'] = {e['id']: e for e in _LOADED['signals']}
    return _LOADED


def search(q: str = '', area: str | None = None, limit: int = 40) -> list[dict]:
    words = [w for w in q.lower().split() if w]
    out = []
    for e in load()['signals']:
        text = f"{e['title']} {e['provider']} {e['dataset']} {e['geo']} {e['area']}".lower()
        if (not area or e['area'] == area) and all(w in text for w in words):
            out.append({k: e[k] for k in ('id', 'title', 'provider', 'area', 'geo', 'first', 'last', 'n', 'lag_days')})
            if len(out) >= limit:
                break
    return out


if __name__ == '__main__' and sys.argv[1:2] == ['build']:
    print(json.dumps(build(only=sys.argv[2:] or None), indent=1))


# ------------------------------------------------------------------ reading catalogue series for a run

def fetch(ids: list[str], report=None) -> tuple[list[dict], list[dict], list[dict]]:
    """Rows (indicator_id, period, value, available_at, source, license, vintage) for catalogue series, plus what was
    read and what failed. Series sharing a source file are read with one request (and the shared cache)."""
    from .catalog import available
    from .indicators import FETCHED, _fetch
    cat = load()['by_id']
    groups: dict[str, list[dict]] = defaultdict(list)
    bls_list: list[dict] = []
    for i in ids:
        e = cat.get(i)
        if not e:
            continue
        f = e['fetch']
        if f['p'] == 'fred':
            groups[f"fred|{f['series_id']}"].append(e)
        elif f['p'] == 'bls':
            bls_list.append(e)
        elif f['p'] == 'es':                       # one small request per dataset and country, all its chosen series
            groups[f"es|{f['ds']}|{f['key'].get('geo', '')}"].append(e)
        else:
            groups[f.get('url') or 'pink'].append(e)
    for k in range(0, len(bls_list), 50):                 # BLS answers up to 50 series per request
        groups[f'bls|{k}'] = bls_list[k:k + 50]
    rows, read, failed = [], [], []
    for k, (url, es) in enumerate(groups.items()):
        if report:
            report('reading', k, len(groups), f"{es[0]['provider']}: {es[0]['dataset'][:60]} ({len(es)} series)")
        try:
            if url == 'pink':
                from .catalog import PINK, pink_link, pairs as pink_pairs
                raw = _fetch({'url': pink_link(_fetch({'url': PINK, 'format': 'page'})), 'format': 'pink-sheet'})
                got = {e['id']: pink_pairs({'format': 'pink-sheet', 'column': e['fetch']['column']}, raw) for e in es}
                stamp = datetime.now(timezone.utc).isoformat()
            elif url.startswith('es|'):
                f0 = es[0]['fetch']
                key = '.'.join('+'.join(sorted({e['fetch']['key'].get(d, '') for e in es})) for d in f0['dims'])
                url = ES_SERIES.format(ds=f0['ds'], key=key)
                raw = _fetch({'url': url, 'format': 'bulk', '_limit': 50 * 1024 * 1024})
                stamp = FETCHED.get(url) or datetime.now(timezone.utc).isoformat()
                table = _csv(raw)
                got = {}
                for e in es:
                    k = e['fetch']['key']
                    got[e['id']] = sorted({(f"{_month(r['TIME_PERIOD'])}-01", float(r['OBS_VALUE'])) for r in table
                                           if r.get('OBS_VALUE') not in ('', None) and _month(r.get('TIME_PERIOD', ''))
                                           and all(r.get(d) == v for d, v in k.items() if d in r)})
            elif url.startswith('bls|'):
                from datetime import date as _d
                y = _d.today().year
                obs = bls_get([e['fetch']['series_id'] for e in es], y - 19, y)
                stamp = datetime.now(timezone.utc).isoformat()
                got = {e['id']: [(f'{p}-01', v) for p, v in obs.get(e['fetch']['series_id'], [])] for e in es}
                url = BLS_API
            elif url.startswith('fred|'):
                from .fred import series_rows
                e = es[0]
                frows, stamp, vint = series_rows(e['id'], e['fetch']['series_id'], e['lag_days'], allow_assumed_lag=True)  # labelled below
                rows += frows
                read.append({'indicator_id': e['id'], 'title': e['title'], 'provider': 'FRED', 'group': e['area'], 'observations': len(frows),
                             'license': e['license'], 'historical_vintages': vint,
                             'availability': 'every ALFRED release with its date, from 2 days after release' if vint else f"latest values; each assumed known {e['lag_days']} days after its period ends (revision risk)"})
                continue
            elif es[0]['fetch']['p'] == 'dbn':
                got = {}
                stamp = datetime.now(timezone.utc).isoformat()
                for e in es:
                    d = json.loads(_fetch({'url': e['fetch']['url'], 'format': 'bulk'}))['series']['docs'][0]
                    got[e['id']] = [(f"{p}-01", float(v)) for p, v in zip(d['period'], d['value']) if isinstance(v, (int, float)) and _month(p)]
                    stamp = FETCHED.get(e['fetch']['url']) or stamp
            else:
                raw = _fetch({'url': url, 'format': 'bulk', '_limit': 200 * 1024 * 1024, '_accept': es[0]['fetch'].get('accept')})
                stamp = FETCHED.get(url) or datetime.now(timezone.utc).isoformat()
                got = {}
                if False:
                    pass
                else:
                    table = _csv(raw)
                    for e in es:
                        m = e['fetch']['match']
                        got[e['id']] = sorted({(f"{_month(r['TIME_PERIOD'])}-01", float(r['OBS_VALUE'])) for r in table
                                               if r.get('OBS_VALUE') not in ('', None, 'NaN') and _month(r.get('TIME_PERIOD', ''))
                                               and all(r.get(c) == v for c, v in m.items() if c in r)})
            for e in es:
                pairs = sorted(got.get(e['id']) or [])
                if not pairs:
                    failed.append({'indicator_id': e['id'], 'provider': e['provider'], 'why': 'series not in the source answer'})
                    continue
                for p, v in pairs:
                    rows.append({'indicator_id': e['id'], 'period': p, 'value': v, 'available_at': min(available(p, e['lag_days']), stamp),
                                 'source': url if url != 'pink' else PINK, 'license': e['license'], 'vintage': 'assumed_lag'})
                read.append({'indicator_id': e['id'], 'title': e['title'], 'provider': e['provider'], 'group': e['area'],
                             'observations': len(pairs), 'license': e['license'], 'historical_vintages': False,
                             'availability': f"latest values; each assumed known {e['lag_days']} days after its period ends (revision risk)"})
        except (Exception, SystemExit) as exc:
            failed += [{'indicator_id': e['id'], 'provider': e['provider'], 'why': str(exc)[:160]} for e in es]
    return rows, read, failed


def related(series_codes: list[str], partners=('EA21', 'FR', 'IT', 'PL', 'CZ', 'AT', 'NL')) -> dict[str, list[str]]:
    """The deterministic Indicator agent: for each target series that names a NACE division (e.g. DE_C28), Germany's
    production, domestic and export producer prices and import prices for that division, then the division's production
    in 7 partner economies (their demand and capacity). Only these pairs are tested for that series, so thousands of
    signals do not drown the few that matter."""
    import re
    index: dict[tuple, str] = {}
    for e in load()['signals']:
        if e['provider'] != 'Eurostat':
            continue
        f = e['fetch']; k = f.get('key', {})
        code = k.get('nace_r2') or k.get('cpa2_1')
        ind = k.get('indic_bt', '')
        if code and f.get('ds') in ('sts_inpr_m', 'sts_inppd_m', 'sts_inppnd_m', 'sts_inpi_m') and ind in ('PRD', 'PRC_PRR_DOM', 'PRC_PRR_NDOM', 'IMPR', 'PRC_PRR', ''):
            index.setdefault((f['ds'], e['geo'], code), e['id'])
    out = {}
    for code in series_codes:
        m = re.search(r'C(\d\d)$', code)
        if not m:
            continue
        nace = f'C{m.group(1)}'
        want = [('sts_inpr_m', 'DE'), ('sts_inppd_m', 'DE'), ('sts_inppnd_m', 'DE'), ('sts_inpi_m', 'DE')] + [('sts_inpr_m', g) for g in partners]
        out[code] = [index[(ds, g, nace)] for ds, g in want if (ds, g, nace) in index]
    return out


def cat_geo(i: str) -> str:
    return load()['by_id'][i]['geo']

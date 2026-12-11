"""The outside-signal catalogue beyond the Bundesbank's real-time vintages: Eurostat, ECB, OECD and World Bank series,
read live from the official APIs. These sources publish LATEST values, not vintages, so each value is made available
only after a stated, conservative publication lag after its period ends (never at the period itself), and every row is
labelled `vintage=assumed_lag` so a result built on it is reported with its revision risk. Fixed definitions only: a
caller chooses an identifier, never a URL."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone

EUROSTAT = 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/'
ECB = 'https://data-api.ecb.europa.eu/service/data/'
OECD = 'https://sdmx.oecd.org/public/rest/data/'
# The Pink Sheet workbook's address changes with every monthly release; it is found on this fixed page each time.
PINK = 'https://www.worldbank.org/en/research/commodity-markets'
LIC = {'Eurostat': 'Eurostat reuse with attribution; https://ec.europa.eu/eurostat/help/copyright-notice',
       'European Central Bank': 'ECB statistical data reuse with attribution; https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html',
       'OECD': 'OECD data, CC BY 4.0; https://www.oecd.org/en/about/terms-conditions.html',
       'World Bank': 'World Bank Commodity Price Data (Pink Sheet), CC BY 4.0; https://www.worldbank.org/en/research/commodity-markets'}


def _es(dataset: str, lag: int, title: str, units: str, group: str, **f) -> dict:
    q = '&'.join(f'{k}={v}' for k, v in f.items())
    return {'provider': 'Eurostat', 'format': 'json-stat', 'url': f'{EUROSTAT}{dataset}?{q}&lang=en', 'lag_days': lag, 'title': title, 'unit': units, 'group': group}


def _ecb(key: str, lag: int, title: str, unit: str, group: str) -> dict:
    flow, rest = key.split('/', 1)
    return {'provider': 'European Central Bank', 'format': 'ecb-csv', 'url': f'{ECB}{flow}/{rest}?format=csvdata&startPeriod=1999-01', 'lag_days': lag, 'title': title, 'unit': unit, 'group': group}


def _oecd(flow: str, key: str, lag: int, title: str, unit: str, group: str) -> dict:
    return {'provider': 'OECD', 'format': 'oecd-csv', 'url': f'{OECD}{flow}/{key}?startPeriod=1999-01&format=csvfile', 'lag_days': lag, 'title': title, 'unit': unit, 'group': group}


def _pink(column: str, title: str, unit: str, group: str) -> dict:
    return {'provider': 'World Bank', 'format': 'pink-sheet', 'url': PINK, 'column': column, 'lag_days': 5, 'title': title, 'unit': unit, 'group': group}


SURVEY = dict(freq='M', s_adj='SA')
EXTRA: dict[str, dict] = {
    # business and consumer surveys (European Commission, via Eurostat): published at the end of the month itself
    'es-de-industry-confidence': _es('ei_bssi_m_r2', 2, 'Germany industrial confidence', 'balance, SA', 'sentiment', geo='DE', indic='BS-ICI-BAL', **SURVEY),
    'es-de-consumer-confidence': _es('ei_bssi_m_r2', 2, 'Germany consumer confidence', 'balance, SA', 'sentiment', geo='DE', indic='BS-CSMCI-BAL', **SURVEY),
    'es-de-construction-confidence': _es('ei_bssi_m_r2', 2, 'Germany construction confidence', 'balance, SA', 'sentiment', geo='DE', indic='BS-CCI-BAL', **SURVEY),
    'es-de-retail-confidence': _es('ei_bssi_m_r2', 2, 'Germany retail confidence', 'balance, SA', 'sentiment', geo='DE', indic='BS-RCI-BAL', **SURVEY),
    'es-de-services-confidence': _es('ei_bssi_m_r2', 2, 'Germany services confidence', 'balance, SA', 'sentiment', geo='DE', indic='BS-SCI-BAL', **SURVEY),
    'es-ea-industry-confidence': _es('ei_bssi_m_r2', 2, 'Euro area industrial confidence', 'balance, SA', 'sentiment', geo='EA21', indic='BS-ICI-BAL', **SURVEY),
    'es-de-sentiment': _es('ei_bssi_m_r2', 2, 'Germany economic sentiment indicator', 'index, SA', 'sentiment', geo='DE', indic='BS-ESI-I', freq='M', s_adj='SA'),
    # industry
    'es-de-production-manufacturing': _es('sts_inpr_m', 45, 'Germany manufacturing production', 'index 2021=100, SCA', 'industry', geo='DE', nace_r2='C', unit='I21', s_adj='SCA', indic_bt='PRD', freq='M'),
    'es-de-production-capital-goods': _es('sts_inpr_m', 45, 'Germany capital goods production', 'index 2021=100, SCA', 'industry', geo='DE', nace_r2='MIG_CAG', unit='I21', s_adj='SCA', indic_bt='PRD', freq='M'),
    'es-de-production-intermediate': _es('sts_inpr_m', 45, 'Germany intermediate goods production', 'index 2021=100, SCA', 'industry', geo='DE', nace_r2='MIG_ING', unit='I21', s_adj='SCA', indic_bt='PRD', freq='M'),
    'es-de-production-consumer': _es('sts_inpr_m', 45, 'Germany consumer goods production', 'index 2021=100, SCA', 'industry', geo='DE', nace_r2='MIG_COG', unit='I21', s_adj='SCA', indic_bt='PRD', freq='M'),
    'es-ea-production-manufacturing': _es('sts_inpr_m', 45, 'Euro area manufacturing production', 'index 2021=100, SCA', 'industry', geo='EA21', nace_r2='C', unit='I21', s_adj='SCA', indic_bt='PRD', freq='M'),
    'es-de-construction-output': _es('sts_copr_m', 55, 'Germany construction output', 'index 2021=100, SCA', 'industry', geo='DE', nace_r2='F', unit='I21', s_adj='SCA', indic_bt='PRD', freq='M'),
    'es-de-retail-volume': _es('sts_trtu_m', 40, 'Germany retail trade volume', 'index 2021=100, SCA', 'demand', geo='DE', nace_r2='G47', unit='I21', s_adj='SCA', indic_bt='VOL_SLS', freq='M'),
    # prices
    'es-de-producer-prices-manufacturing': _es('sts_inppd_m', 40, 'Germany producer prices, manufacturing', 'index 2021=100', 'prices', geo='DE', nace_r2='C', unit='I21', s_adj='NSA', indic_bt='PRC_PRR_DOM', freq='M'),
    'es-de-producer-prices-energy': _es('sts_inppd_m', 40, 'Germany producer prices, energy', 'index 2021=100', 'prices', geo='DE', nace_r2='MIG_NRG', unit='I21', s_adj='NSA', indic_bt='PRC_PRR_DOM', freq='M'),
    'es-de-producer-prices-intermediate': _es('sts_inppd_m', 40, 'Germany producer prices, intermediate goods', 'index 2021=100', 'prices', geo='DE', nace_r2='MIG_ING', unit='I21', s_adj='NSA', indic_bt='PRC_PRR_DOM', freq='M'),
    'es-de-hicp': _es('prc_hicp_minr', 20, 'Germany consumer prices (HICP)', 'index 2015=100', 'prices', geo='DE', coicop18='TOTAL', unit='I15', freq='M'),
    'es-de-hicp-energy': _es('prc_hicp_minr', 20, 'Germany consumer prices, energy', 'index 2015=100', 'prices', geo='DE', coicop18='NRG', unit='I15', freq='M'),
    # labour
    'es-de-unemployment': _es('une_rt_m', 35, 'Germany unemployment rate', '% of labour force, SA', 'labour', geo='DE', age='TOTAL', sex='T', unit='PC_ACT', s_adj='SA', freq='M'),
    # currencies, rates, money (ECB): monthly averages are final when published
    **{f'ecb-eur{c.lower()}': _ecb(f'EXR/M.{c}.EUR.SP00.A', 2, f'EUR/{c} monthly average', f'{c} per EUR', 'fx') for c in ('GBP', 'CHF', 'CNY', 'JPY', 'PLN', 'CZK', 'SEK', 'TRY')},
    'ecb-euribor-3m': _ecb('FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA', 2, 'Euribor 3-month, monthly average', '% per year', 'rates'),
    'ecb-bund-10y': _ecb('IRS/M.DE.L.L40.CI.0000.EUR.N.Z', 5, 'Germany 10-year government bond yield', '% per year', 'rates'),
    'ecb-m3-growth': _ecb('BSI/M.U2.Y.V.M30.X.I.U2.2300.Z01.A', 30, 'Euro area M3, annual growth', '%', 'rates'),
    # OECD leading and confidence indicators (revised as new data arrive: revision risk)
    **{f'oecd-cli-{c.lower()}': _oecd('OECD.SDD.STES,DSD_STES@DF_CLI,4.1', f'{c}.M.LI...AA...H', 45, f'OECD leading indicator, {n}', 'index, amplitude adjusted', 'leading')
       for c, n in (('DEU', 'Germany'), ('USA', 'United States'), ('CHN', 'China'), ('G7', 'G7'), ('FRA', 'France'), ('ITA', 'Italy'))},
    'oecd-bci-deu': _oecd('OECD.SDD.STES,DSD_STES@DF_CLI,4.1', 'DEU.M.BCICP...AA...H', 45, 'OECD business confidence, Germany', 'index, amplitude adjusted', 'leading'),
    'oecd-cci-deu': _oecd('OECD.SDD.STES,DSD_STES@DF_CLI,4.1', 'DEU.M.CCICP...AA...H', 45, 'OECD consumer confidence, Germany', 'index, amplitude adjusted', 'leading'),
    # commodities (World Bank Pink Sheet, monthly averages)
    **{f'wb-{k}': _pink(col, t, u, 'commodities') for k, col, t, u in (
        ('brent', 'Crude oil, Brent', 'Crude oil, Brent', 'USD per barrel'),
        ('gas-europe', 'Natural gas, Europe', 'Natural gas, Europe (TTF)', 'USD per mmbtu'),
        ('coal-australia', 'Coal, Australian', 'Coal, Australia', 'USD per tonne'),
        ('copper', 'Copper', 'Copper', 'USD per tonne'), ('aluminum', 'Aluminum', 'Aluminium', 'USD per tonne'),
        ('iron-ore', 'Iron ore, cfr spot', 'Iron ore', 'USD per dry tonne'), ('nickel', 'Nickel', 'Nickel', 'USD per tonne'),
        ('zinc', 'Zinc', 'Zinc', 'USD per tonne'), ('wheat', 'Wheat, US HRW', 'Wheat (US HRW)', 'USD per tonne'),
        ('maize', 'Maize', 'Maize', 'USD per tonne'), ('sugar', 'Sugar, world', 'Sugar (world)', 'USD per kg'),
        ('palm-oil', 'Palm oil', 'Palm oil', 'USD per tonne'), ('cotton', 'Cotton, A Index', 'Cotton', 'USD per kg'),
('urea', 'Urea ', 'Urea', 'USD per tonne'))},
}
for k, v in EXTRA.items():
    v['license'] = LIC[v['provider']]

# Packs: what the Scout reads for a kind of business in one step (identifiers only; the definitions above are fixed).
PACKS = {
    'pack-de-industry': {'title': 'German industry: orders, output, sentiment, prices, rates, FX, commodities',
                         'ids': ['bbk-orders-industry', 'bbk-orders-domestic', 'bbk-orders-foreign', 'bbk-production',
                                 'es-de-industry-confidence', 'es-de-sentiment', 'es-ea-industry-confidence', 'es-de-production-capital-goods',
                                 'es-de-production-intermediate', 'es-ea-production-manufacturing', 'es-de-producer-prices-manufacturing',
                                 'es-de-producer-prices-energy', 'oecd-cli-deu', 'oecd-cli-usa', 'oecd-cli-chn', 'oecd-bci-deu',
                                 'ecb-eurusd-monthly', 'ecb-eurcny', 'ecb-euribor-3m', 'ecb-bund-10y', 'wb-brent', 'wb-gas-europe',
                                 'wb-copper', 'wb-aluminum', 'wb-iron-ore']},
}


def available(period: str, lag_days: int) -> str:
    """A period's value is treated as known `lag_days` after the period ends (00:00 UTC)."""
    start = datetime.strptime(period[:7] + '-01', '%Y-%m-%d')
    end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    return (end + timedelta(days=lag_days)).replace(tzinfo=timezone.utc).isoformat()


def pink_link(page: bytes) -> str:
    import re
    m = re.search(rb'https://thedocs\.worldbank\.org/en/doc/[0-9a-f]{32}-\d{10}/related/CMO-Historical-Data-Monthly\.xlsx', page)
    if not m:
        raise SystemExit('the World Bank page no longer links its monthly commodity workbook')
    return m.group(0).decode()


def pairs(meta: dict, raw: bytes) -> list[tuple[str, float]]:
    fmt = meta['format']
    if fmt == 'oecd-csv':
        return [(r['TIME_PERIOD'] + '-01', float(r['OBS_VALUE'])) for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
                if r.get('OBS_VALUE') and len(r.get('TIME_PERIOD', '')) == 7]
    if fmt == 'pink-sheet':
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
        ws = wb['Monthly Prices']
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        head = next(i for i, r in enumerate(rows) if r and any(isinstance(c, str) and c.strip() == meta['column'].strip() for c in r))
        col = next(j for j, c in enumerate(rows[head]) if isinstance(c, str) and c.strip() == meta['column'].strip())
        out = []
        for r in rows[head + 1:]:
            stamp, v = r[0], r[col] if col < len(r) else None
            if isinstance(stamp, str) and len(stamp) == 7 and stamp[4] == 'M' and isinstance(v, (int, float)):
                out.append((f'{stamp[:4]}-{stamp[5:]}-01', float(v)))
        return out
    raise ValueError(fmt)

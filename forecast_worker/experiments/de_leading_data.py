"""P12 data (PROTOCOL.md section 17.1): leading-indicator candidates for the 24 German manufacturing divisions.

Download once (network: `fetch_ecfin`, `fetch_fred`), then load from the cache only. Everything lives under
THESIS_DATA_DIR/de_leading_20261120/ with one top-level manifest.json (URL without any key, retrieval time, sha256,
size, licence). git holds only the checksums in SOURCES (never the data); every load re-hashes the files it reads and
refuses a changed file.

Sets (PROTOCOL 17.1)
  1  DG ECFIN Business and Consumer Surveys, industry survey by NACE division (subsector file, not seasonally
     adjusted), Germany (DE) and euro area (EA): every monthly question.
  2  The same survey's industry total (NSA) and main industrial groupings (MIG; published seasonally adjusted only),
     plus the total-sector balances of the services, retail, building and consumer surveys (NSA), DE and EA.
  3  FRED series named in configs/rq1_de_leading.json (ALFRED vintages, rq1_data.fetch_alfred).
  4  The four Bundesbank real-time series already held (rq1_sources "de_indicators_bbkrt").

Availability
  survey month m: usable from 00:00 UTC on the first day of month m+1 (published in the last days of m; PROTOCOL 17.1).
  FRED: ALFRED realtime_start + 2 days (rq1_data). Periods that existed before the series' first ALFRED vintage
     carry that first vintage date, which is not their release date. For those periods (every period up to the last
     month of the first vintage), available_at = month end + the 90th percentile of the series' first-release lags over
     the months after it, rounded up to a whole day (+ the 2 days already in those lags; PROTOCOL 17.3.1 point 3), with the first published value (`backfill_first_vintage`;
     deviation, stated in RESULTS_DE_LEADING.md).
  Bundesbank: release date + 1 day (BBKRT key, rq1_data.load_bbkrt).
Survey data: one snapshot, no vintages (the publisher revises history; limit stated in advance in PROTOCOL 17.1).
"""
from __future__ import annotations

import hashlib
import io
import json
import ssl
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets as D
from . import rq1_data as RD

ROOT = "de_leading_20261120"
ECFIN_BASE = "https://ec.europa.eu/economy_finance/db_indicators/surveys/documents/series/nace2_ecfin_2610/"
ECFIN_PAGES = ["https://economy-finance.ec.europa.eu/economic-forecast-and-surveys/business-and-consumer-surveys/"
               "download-business-and-consumer-survey-data/subsector-data_en",
               "https://economy-finance.ec.europa.eu/economic-forecast-and-surveys/business-and-consumer-surveys/"
               "download-business-and-consumer-survey-data/time-series_en"]
ECFIN_FILES = {   # local name -> URL
    "industry_subsectors_nsa_nace2.zip": ECFIN_BASE + "industry_subsectors_nsa_nace2.zip",
    "industry_total_nsa_nace2.zip": ECFIN_BASE + "industry_total_nsa_nace2.zip",
    "industry_mig_sa_nace2.zip": ECFIN_BASE + "industry_mig_sa_nace2.zip",
    "services_total_nsa_nace2.zip": ECFIN_BASE + "services_total_nsa_nace2.zip",
    "retail_total_nsa_nace2.zip": ECFIN_BASE + "retail_total_nsa_nace2.zip",
    "building_total_nsa_nace2.zip": ECFIN_BASE + "building_total_nsa_nace2.zip",
    "consumer_total_nsa_nace2.zip": ECFIN_BASE + "consumer_total_nsa_nace2.zip",
    "bcs_user_guide.pdf": "https://ec.europa.eu/economy_finance/db_indicators/surveys/documents/methodological_guidelines/bcs_user_guide.pdf",
}
ECFIN_LICENCE = ("European Commission, DG ECFIN, Business and Consumer Surveys. Re-use authorised with acknowledgement "
                 "of the source under the Commission's reuse policy (Commission Decision 2011/833/EU; "
                 "https://commission.europa.eu/legal-notice_en). German data are collected by the ifo institute on "
                 "behalf of the Commission.")

# sha256 of every cached raw file (relative to THESIS_DATA_DIR/de_leading_20261120/). Filled from the 2026-11-20
# downloads; a changed file is refused.
SOURCES: dict[str, dict] = {
    # ECFIN files of 2026-10-26 (zip member dates), retrieved 2026-11-20; FRED/ALFRED retrieved 2026-11-20
    "ecfin": {"dir": "ecfin", "files": {
            "raw/bcs_user_guide.pdf": "cd4c2807b61ab45cae0e44e6104adf32b099a8d75a9f015570acef0beef48290",
            "raw/building_total_nsa_nace2.zip": "504388f0ed6b14d4cb798fa73558f12e6134ac43af1a17afce4ece14b8ab9940",
            "raw/consumer_total_nsa_nace2.zip": "1b9275579519243bd8ff75c9e7228abe3a4f6332cce0f42964c53c655fad87a2",
            "raw/industry_mig_sa_nace2.zip": "0d05c25029ea1f6a3327d6c500c8f8fdef96e18175955b9e86e88ef95a399016",
            "raw/industry_subsectors_nsa_nace2.zip": "f8e3a7e51fa0a6328501ca41f618efa5fb1a2497506db403c4372651fbcd9697",
            "raw/industry_total_nsa_nace2.zip": "762825027c6b7f9772c6037c5a954d8b2cc4010beda8c0578cb3dc2fc613bf91",
            "raw/retail_total_nsa_nace2.zip": "3f904fffbee16fb3b0f195dcdd3b9633cbadde5bddaf35038e6659dd35848156",
            "raw/services_total_nsa_nace2.zip": "7be85462afe9ebcdfca74611844f892563fb7047c39a412d48dd92c136986eee",
        }},
    "ecb": {"dir": "ecb", "files": {   # retrieved 2026-11-20
            "raw/STS.M.DE.Y.CREG.PC0000.3.ABS.csv": "c07e0d0b26c6a055614ae1048bbfb520581d0429885cc2d2f1c24cc4790be36f",
            "raw/STS.M.I9.Y.CREG.PC0000.3.ABS.csv": "c7f7711f0c89a3e4c52d01502df063a459224c109a7dc2c35a8a016648fcb85c"}},
    "fred": {"dir": "fred", "files": {
            "CHNLOLITOAASTSAM/raw/CHNLOLITOAASTSAM.p00.json": "350d88fc03956e8ae2c398e28f79b859f00dda0f6d4db3f0015d97f0a6f7a5dc",
            "CHNLOLITOAASTSAM/raw/CHNLOLITOAASTSAM.p01.json": "9347a538d63a68dd4f6c985c90276f60c574f76983f72a0308bbc75f030c2b19",
            "DEULOLITOAASTSAM/raw/DEULOLITOAASTSAM.p00.json": "92cb0b122d19f8f6033cdaa4b326586f4f4f78447686229b316f8d662f9f009e",
            "DEULOLITOAASTSAM/raw/DEULOLITOAASTSAM.p01.json": "2f300b09817673210e5343e7ff60f1137c3e010df737b35af85832ea68d00cab",
            "DEULOLITOAASTSAM/raw/DEULOLITOAASTSAM.p02.json": "bd89579979c100d89b75dc8c7ba83830c22a580b8936e485b181dc2d25c5a02a",
            "DEULOLITOAASTSAM/raw/DEULOLITOAASTSAM.p03.json": "7b693cf049fbad88fcb8553f6c59ae69c961012754be4ff7aab333d4b265f3d1",
            "DGORDER/raw/DGORDER.p00.json": "8fe51c71d39bcb9e72d29589bc6668eaa49ae0e54ebfbe930e5859d809584b0c",
            "EXCHUS/raw/EXCHUS.p00.json": "74fe88cff537ade84c08a62efcce52294cab3ba8702dcc3e132e0b2ca58ba136",
            "EXJPUS/raw/EXJPUS.p00.json": "6230af69f0186c0266512c8d2e83c449acd3d49f4c1f1ebfe88302475de9a04b",
            "EXKOUS/raw/EXKOUS.p00.json": "8f001cc5f4290ff726d82029f83757cb500cb54591c95a0670ead2698c4e99ed",
            "EXSZUS/raw/EXSZUS.p00.json": "dcae1534858cf8a0dc99dbd74947041fcf7fabe8f985100d00941139b76eeedf",
            "EXUSEU/raw/EXUSEU.p00.json": "37f0e84bf7df636d7955917286430d133adaa4d58af2e9c894c284eb3b42247d",
            "EXUSUK/raw/EXUSUK.p00.json": "762e34a1d0c7a2b128e73d712ae9c2aff6cac8fea33f31bc1992bf0b04a58f0c",
            "FRALOLITOAASTSAM/raw/FRALOLITOAASTSAM.p00.json": "5028d476f74acdda2707c4a53ec2e7aca6c47a2bc4ba1be138309010884e71b8",
            "FRALOLITOAASTSAM/raw/FRALOLITOAASTSAM.p01.json": "cb565514c3838e4032f70878f382479a67e020eb818592d994080e08eff512e5",
            "FRALOLITOAASTSAM/raw/FRALOLITOAASTSAM.p02.json": "8c7be49a7da444d21a9a8516288f0157d777cfc03ef8d01cc4fa818110fbbbf3",
            "FRALOLITOAASTSAM/raw/FRALOLITOAASTSAM.p03.json": "269c10b054950e6e9612296c89ff5d5793e74096c2a312302e1f0a1146765055",
            "FRAPROINDMISMEI/raw/FRAPROINDMISMEI.p00.json": "3fe8e91e1322da5ef1ef8206c92ee16345b0b2165639aa6027acb5bab564cbc0",
            "FRAPROINDMISMEI/raw/FRAPROINDMISMEI.p01.json": "fedfec45f4d0ed4e9f67bde7425622deb835fd8d708955cdd7f614ad3ceca0b7",
            "FRAPROINDMISMEI/raw/FRAPROINDMISMEI.p02.json": "d66a13c555f4621c7ed18d2a194bbabd366dfa0816c52bde210164b4b59ce452",
            "GBRLOLITOAASTSAM/raw/GBRLOLITOAASTSAM.p00.json": "1b3b545b08bb9d10cab7879554bee6a4edfbb118097ef976bcde18c5dad80f97",
            "GBRLOLITOAASTSAM/raw/GBRLOLITOAASTSAM.p01.json": "f4941e62ab38697d3062d25ed18bedf0caa9d03393bd5f21bacda4936c5092a0",
            "GBRLOLITOAASTSAM/raw/GBRLOLITOAASTSAM.p02.json": "fca14d9b69a716b4c0df16ff6e91b1a3bfb350f8f5543825c7a7a9e90b89524e",
            "GBRLOLITOAASTSAM/raw/GBRLOLITOAASTSAM.p03.json": "e31f013d47ba0269d8b9a19bb7e329e35e6481869bb53ea0aee315e6818f3485",
            "GBRPROINDMISMEI/raw/GBRPROINDMISMEI.p00.json": "6f29cbe9e81477f79442db7ff24220684c29ca55dd1f6d8165b0fa3e896e3fbc",
            "IPB50001N/raw/IPB50001N.p00.json": "71b9c63025bbbeb432327067115f6868ccc82cffec5bdaeb3bffc4ecbe23bf44",
            "IPGMFN/raw/IPGMFN.p00.json": "180aa4f4fde60f92b9ada423c016e001eee35a2ec1990ba9d43495f547de8015",
            "ITALOLITOAASTSAM/raw/ITALOLITOAASTSAM.p00.json": "b27dbf01d08c62e503afcda78383f4358efa47b062dd154650bc3e517c57d19b",
            "ITALOLITOAASTSAM/raw/ITALOLITOAASTSAM.p01.json": "3283b80b098a14298fc180c2f52bb3f25577e4394ff11d8c77549d637fd192c5",
            "ITALOLITOAASTSAM/raw/ITALOLITOAASTSAM.p02.json": "cdc8a97a525ba0102f77c16dac5b5c16b88b629df3130aa29902702b2f8d1d33",
            "ITALOLITOAASTSAM/raw/ITALOLITOAASTSAM.p03.json": "141d83b1bc3293a0015e42ac41954d5445c845fee768ebf97e2223e3c379df5e",
            "ITAPROINDMISMEI/raw/ITAPROINDMISMEI.p00.json": "1fe8971fb09f32de3276189b0ab4f4d5127bf5a8ec1dfa70fde21261b68baab1",
            "ITAPROINDMISMEI/raw/ITAPROINDMISMEI.p01.json": "05c2c6c97f344e9044f60815cd3456a3dd8c5243db06c9f65c6a7a9820bfa5d4",
            "NBDEBIS/raw/NBDEBIS.p00.json": "a694fb25a5a9ff4e76e7dc016ff308b3ba9bceee7b28865a2efcb6c5ccad81db",
            "PALLFNFINDEXM/raw/PALLFNFINDEXM.p00.json": "5f4d1c0e37344878abf095de870b7a321ef2246628a7f2a9049bbd092bbd9361",
            "PALUMUSDM/raw/PALUMUSDM.p00.json": "1979ddfc9893063f853945940457477d05cd4ef17d0160480f7988dd75693d67",
            "PCOALAUUSDM/raw/PCOALAUUSDM.p00.json": "d5ebb989ecde3b88feec13eaefd3245a005bab467671315a64854f050eb4d075",
            "PCOPPUSDM/raw/PCOPPUSDM.p00.json": "16efe8c4f0230a397eda56478e31da43f4771c9df9b84e09d4bbe895c55c4750",
            "PCOTTINDUSDM/raw/PCOTTINDUSDM.p00.json": "ca47d8ce7e4bb4c373614031b7ec7c222dbb126282b460f3e5c4e3e72e55d3d4",
            "PFOODINDEXM/raw/PFOODINDEXM.p00.json": "8c4b8131421481b2182b663a4471a91bf589adb6b8f680be2bbbb5e317930e25",
            "PINDUINDEXM/raw/PINDUINDEXM.p00.json": "1bdb73e4abe5374d38d838e2a2ed77180efb2a876348ac5c1869b762335ab38f",
            "PIORECRUSDM/raw/PIORECRUSDM.p00.json": "6db6cc3fddcf4af7466453dc2c2d7a9dfc8f2996877d44582d0f6ec21bdf1c35",
            "PLEADUSDM/raw/PLEADUSDM.p00.json": "7a66c6c5fc973beea1ee1d8724fa1200e06112e26eee9813f9ad13444b27cfea",
            "PLOGSKUSDM/raw/PLOGSKUSDM.p00.json": "b3ba322a1aaf97c872857e9481b1bae9464820da56b47b5cdb448480885ce8bc",
            "PMAIZMTUSDM/raw/PMAIZMTUSDM.p00.json": "51707fd4bdc6611ea6928e4dc1867e3570d721557ac7953251ee2dc596659e4e",
            "PMETAINDEXM/raw/PMETAINDEXM.p00.json": "35fbe381d2427eee110bc32e2319206cfb7e436171b08c86ce7b603c1ebe8120",
            "PNGASEUUSDM/raw/PNGASEUUSDM.p00.json": "9cdb5f688bb4063d034568f4b41a3168fc3ee2063f3dfa4a85e90df15ca17ada",
            "PNGASJPUSDM/raw/PNGASJPUSDM.p00.json": "5b68eadff9fb9d65a448a0cfb778cfec76c71eb5ee0f758dfdf23c1cc54f5f0f",
            "PNGASUSUSDM/raw/PNGASUSUSDM.p00.json": "7d518c5b9908178d73f102cdd4876936f7cd0ff5bab3e74283d101e068fb4bfd",
            "PNICKUSDM/raw/PNICKUSDM.p00.json": "b3b24e5f0e2a1a64dea69c6e77fa319d1b1b83da83de4ffef258b2d5f85c1699",
            "PNRGINDEXM/raw/PNRGINDEXM.p00.json": "038eda4ea606bc633cc47ccf53e7f9865ec74928f2dadaa44395000ee7c2fa79",
            "POILBREUSDM/raw/POILBREUSDM.p00.json": "de1d64d2f4b8b39696ca4084f6fca39d0301e3ce7de9a919b4cb7dd86185514a",
            "POILDUBUSDM/raw/POILDUBUSDM.p00.json": "03ef97adfcd9c778f9417b6deb7249de468147e38d9b1162f47f5b2fd66e708c",
            "POILWTIUSDM/raw/POILWTIUSDM.p00.json": "8952994ee03f6b808ca70ff168c77c71da73fc7da2e209bce32e7b28f347ebae",
            "PPIACO/raw/PPIACO.p00.json": "3005ffb73b0310dee9c6d16bc2dd00fe7198ed1d369c1649d72c49df5fc9fd4e",
            "PPOILUSDM/raw/PPOILUSDM.p00.json": "788f2cd86a68d1d7a89582f104ca594f900dede619a7114c08e8e0da04faa23d",
            "PRAWMINDEXM/raw/PRAWMINDEXM.p00.json": "1f3878d4294dbf389598df55f6b7153ad2e88d51ff86e4d001d0763407eb29ec",
            "PRUBBUSDM/raw/PRUBBUSDM.p00.json": "be210e9ac440faf88b2a053df9d1a615d595dad10ab1993da1a195b7e9328c5d",
            "PSAWMALUSDM/raw/PSAWMALUSDM.p00.json": "918d65c2f0fda06c42305fb3ef7f02b8b45c15449324f9eb77f3ef37dcdd70a9",
            "PSOYBUSDM/raw/PSOYBUSDM.p00.json": "f00db64d930c41390e80975ae6738d23bf8f5d47846f6942f7d6d4a523e60caf",
            "PSUGAISAUSDM/raw/PSUGAISAUSDM.p00.json": "f305388f7213a033363b3ad0a346d3f4094ee0cfed8ac18cc70abc3ba8835921",
            "PTINUSDM/raw/PTINUSDM.p00.json": "6fc05bb3096bd488db96c8ce4c3ac98623cc562b694d38b6afaa2210fedd0989",
            "PWHEAMTUSDM/raw/PWHEAMTUSDM.p00.json": "c4ec0b9b51f363c4efd240595ccee2393a5ac3f19eb764f4a58e039313697982",
            "PZINCUSDM/raw/PZINCUSDM.p00.json": "18a6f8e5ae7241cc56f1775bb071e8bf8ce2d7e4d5fa2b64badfd6cdef6180e9",
            "RBXMBIS/raw/RBXMBIS.p00.json": "1e04189e79d81060301e501ec9aff5bfb56cd1aa96b0bc3b0351315c25315131",
            "TOTALNSA/raw/TOTALNSA.p00.json": "71d5aee7840f1cfbc7290985d8c2622b854f9906c9143e4a5bfeb2d9528fa6a0",
            "UMTMNO/raw/UMTMNO.p00.json": "0482fecbbab1f8ba701e22b6f51f7c9fc5d2390b701f813e422895be9e4cb92b",
            "USALOLITOAASTSAM/raw/USALOLITOAASTSAM.p00.json": "bb63a3b1d977aa42afdb39d17f96f34c32e5614d90a07b75e45b1eecbef52517",
            "USALOLITOAASTSAM/raw/USALOLITOAASTSAM.p01.json": "e076bf4c0074209062b13affc722f561e32d2e35d458ed0d84e8f2db286e519f",
            "USALOLITOAASTSAM/raw/USALOLITOAASTSAM.p02.json": "3c71e545efcc329271af926deb9fee629c2818475c08cfddecbca92e07af45e5",
            "USALOLITOAASTSAM/raw/USALOLITOAASTSAM.p03.json": "b8a5e57cbbd2b011b18efb2377adb12f301b496fac998b0d9772da5a944313da",
            "WPU0561/raw/WPU0561.p00.json": "6f6b903c8ccca060691a5d93de49d9d9673e60568d67fe5f43262b9356170328",
            "WPU101/raw/WPU101.p00.json": "955f59e45c4dd131fa5a23517b5cbec03e8e40e5933d33b5f6c8b2ed074f408c",
        }},
}


def root() -> Path:
    return D.data_dir() / ROOT


def _get(url: str, limit: int = 256 * 1024 * 1024) -> bytes:
    import certifi
    req = urllib.request.Request(url, headers={"User-Agent": "thesis-research-client/1.0"})
    with urllib.request.urlopen(req, timeout=300, context=ssl.create_default_context(cafile=certifi.where())) as r:
        raw = r.read(limit + 1)
    if len(raw) > limit:
        raise SystemExit(f"{url}: response over {limit} bytes: refused")
    return raw


def _manifest_update(part: str, doc: dict) -> None:
    p = root() / "manifest.json"
    man = json.loads(p.read_text()) if p.exists() else {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "parts": {}}
    man["parts"][part] = doc
    man["files"] = {f"{q['dir']}/{rel}": dig for q in man["parts"].values() for rel, dig in q.get("files", {}).items()}
    p.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


def fetch_ecfin(pause: float = 3.0) -> dict:
    """Network. One request per file, a pause between requests. Writes raw files + the manifest part."""
    out = root() / "ecfin" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    doc = {"dir": "ecfin", "pages": ECFIN_PAGES, "licence": ECFIN_LICENCE, "files": {}, "items": {}}
    for name, url in ECFIN_FILES.items():
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        raw = _get(url)
        (out / name).write_bytes(raw)
        dig = hashlib.sha256(raw).hexdigest()
        doc["files"][f"raw/{name}"] = dig
        doc["items"][name] = {"url": url, "retrieved_utc": stamp, "bytes": len(raw), "sha256": dig}
        time.sleep(pause)
    _manifest_update("ecfin", doc)
    return doc


def fetch_fred(ids: list[str], sleep: float = 1.0) -> dict:
    """Network. ALFRED full vintages per id with rq1_data.fetch_alfred (key read by fred.key(), never shown). An id that
    fails (does not exist, or is refused by the ALFRED checks) is dropped and listed with the reason."""
    from .. import fred
    fred.key()                               # no key file: stop here (SystemExit), nothing is dropped or written
    got, dropped = {}, {}
    for sid in ids:
        name = f"{ROOT}/fred/{sid}"
        try:
            RD.fetch_alfred([sid], name, {"protocol": "PROTOCOL.md 17.1 set 3"}, sleep=sleep)
        except SystemExit as e:
            dropped[sid] = str(e)
            continue
        m = json.loads((D.data_dir() / name / "manifest.json").read_text())
        got[sid] = m
    files = {f"{sid}/{rel}": dig for sid, m in got.items() for rel, dig in m["files"].items()}
    doc = {"dir": "fred", "source": RD.ALFRED_URL + " (key omitted)", "licence": RD.ALFRED_LICENCE, "files": files,
           "series": {sid: {**m["series"][sid], "retrieved_utc": m["retrieved_utc"]} for sid, m in got.items()},
           "dropped_at_fetch": dropped}
    _manifest_update("fred", doc)
    return doc


# --------------------------------------------------------------------------------- ECB car registrations
ECB_URL = "https://data-api.ecb.europa.eu/service/data/STS/"
# New passenger car registrations, monthly, pure number (ECB short-term statistics, dataflow STS). Keys found on
# 2026-11-20 by keyless queries of the ECB Data Portal; Germany is published only seasonally adjusted (Y) and
# working-day adjusted (W) and ends 2022-12; the euro area (I9, changing composition) only as Y, to 2025-05.
ECB_KEYS = ["STS.M.DE.Y.CREG.PC0000.3.ABS", "STS.M.I9.Y.CREG.PC0000.3.ABS"]
ECB_LICENCE = ("ECB Data Portal: reuse of ECB statistics is free with the source acknowledged "
               "(https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html); "
               "the national source of car registrations is named in each series' attributes.")


def fetch_ecb(pause: float = 3.0) -> dict:
    out = root() / "ecb" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    doc = {"dir": "ecb", "licence": ECB_LICENCE, "files": {}, "items": {}}
    for key in ECB_KEYS:
        url = ECB_URL + key.split(".", 1)[1] + "?format=csvdata"
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        raw = _get(url, 32 * 1024 * 1024)
        (out / f"{key}.csv").write_bytes(raw)
        dig = hashlib.sha256(raw).hexdigest()
        doc["files"][f"raw/{key}.csv"] = dig
        doc["items"][key] = {"url": url, "retrieved_utc": stamp, "bytes": len(raw), "sha256": dig}
        time.sleep(pause)
    _manifest_update("ecb", doc)
    return doc


def ecb_available_at(period: pd.Timestamp) -> pd.Timestamp:
    """PROTOCOL 17.3.1 point 4: usable from the first day of the second month after the reference month."""
    return (pd.Timestamp(period) + pd.DateOffset(months=2)).tz_localize("UTC")


def load_ecb() -> tuple[pd.DataFrame, dict]:
    s = SOURCES["ecb"]
    base = root() / s["dir"]
    inputs = {str(base / rel): D.checked(base / rel, dig) for rel, dig in sorted(s["files"].items())}
    rows = []
    for rel in sorted(s["files"]):
        d = pd.read_csv(base / rel)
        for key, per, v in zip(d["KEY"], d["TIME_PERIOD"], d["OBS_VALUE"]):
            if pd.notna(v):
                p = pd.Timestamp(per + "-01")
                rows.append({"indicator_id": "ecb:" + key, "period": p, "value": float(v), "available_at": ecb_available_at(p)})
    return RD._canonical(rows), inputs


# ------------------------------------------------------------------------------------------- survey parsing
DIVISIONS = [str(d) for d in range(10, 34)]
GEOS = ("DE", "EA")
QUESTIONS = {"COF": "confidence indicator (Q2 - Q4 + Q5)/3", "1": "production trend observed in recent months",
             "2": "assessment of order-book levels", "3": "assessment of export order-book levels",
             "4": "assessment of stocks of finished products", "5": "production expectations for the months ahead",
             "6": "selling price expectations for the months ahead", "7": "employment expectations for the months ahead"}
# Main industrial grouping of each division, by the larger part of the division in Commission Regulation (EC)
# No 656/2007 (MIG definitions). Assigned at division level by the author, not checked against output weights.
# Division 19 is "energy", which has no MIG sheet in the survey file: no grouping.
MIG_OF = {"10": "CNDU", "11": "CNDU", "12": "CNDU", "13": "INTM", "14": "CNDU", "15": "CNDU", "16": "INTM", "17": "INTM",
          "18": "CNDU", "19": None, "20": "INTM", "21": "CNDU", "22": "INTM", "23": "INTM", "24": "INTM", "25": "INTM",
          "26": "INVE", "27": "INVE", "28": "INVE", "29": "INVE", "30": "INVE", "31": "CDUR", "32": "CNDU", "33": "INVE"}
MIG_SHEETS = ("CONS", "INTM", "INVE", "CDUR", "CNDU", "FOBE")
OTHER_TOTALS = {   # set 2, total-sector confidence balances (NSA)
    "services_total_nsa_nace2.zip": ("services_total_nsa_nace2.xlsx", "SERVICES MONTHLY", "SERV"),
    "retail_total_nsa_nace2.zip": ("retail_total_nsa_nace2.xlsx", "RETAIL TRADE MONTHLY", "RETA"),
    "building_total_nsa_nace2.zip": ("building_total_nsa_nace2.xlsx", "BUILDING MONTHLY", "BUIL"),
    "consumer_total_nsa_nace2.zip": ("consumer_total_nsa_nace2.xlsx", "CONSUMER MONTHLY", "CONS"),
}


def survey_available_at(period: pd.Timestamp) -> pd.Timestamp:
    """PROTOCOL 17.1: a survey month is usable from 00:00 UTC on the first day of the next month. The user guide
    (bcs_user_guide.pdf, section 4.1, footnote 36) says the December results are published in early January: a
    December month is therefore usable from 15 January (stated as a deviation)."""
    nxt = pd.Timestamp(period) + pd.offsets.MonthBegin(1)
    if pd.Timestamp(period).month == 12:
        nxt = nxt + pd.Timedelta(days=14)
    return nxt.tz_localize("UTC")


def _sheet(zbytes: bytes, member: str, sheet: str) -> pd.DataFrame:
    x = pd.read_excel(io.BytesIO(zipfile.ZipFile(io.BytesIO(zbytes)).read(member)), sheet)
    first = x.columns[0]
    x = x.rename(columns={first: "date"})
    x["date"] = pd.to_datetime(x["date"], errors="coerce")
    return x[x["date"].notna()]


def _long(x: pd.DataFrame, cols: list[str], meta: dict) -> list[dict]:
    rows = []
    for c in cols:
        s = pd.to_numeric(x[c], errors="coerce")
        for d, v in zip(x["date"], s):
            if np.isfinite(v):
                p = (pd.Timestamp(d) - pd.offsets.MonthBegin(1)) if pd.Timestamp(d).day != 1 else pd.Timestamp(d)
                rows.append({"indicator_id": "ecfin:" + c, "period": p.normalize(), "value": float(v),
                             "available_at": survey_available_at(p.normalize())})
        meta[c] = None
    return rows


def load_ecfin() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(vintage table, catalogue, inputs). Catalogue columns: indicator_id, set, geo, group, question, form, sa."""
    s = SOURCES["ecfin"]
    if not s["files"]:
        raise SystemExit("ecfin: no recorded files (fetch first and record the checksums)")
    base = root() / s["dir"]
    inputs = {str(base / rel): D.checked(base / rel, dig) for rel, dig in sorted(s["files"].items())}
    raw = {Path(rel).name: (base / rel).read_bytes() for rel in s["files"]}
    rows, cat, seen = [], [], {}
    x_all = pd.ExcelFile(io.BytesIO(zipfile.ZipFile(io.BytesIO(raw["industry_subsectors_nsa_nace2.zip"])).read(
        "industry_subsectors_nsa_m_nace2.xlsx")))
    for d in DIVISIONS:
        if d not in x_all.sheet_names:
            continue
        x = _sheet(raw["industry_subsectors_nsa_nace2.zip"], "industry_subsectors_nsa_m_nace2.xlsx", d)
        for g in GEOS:
            cols = [f"INDU.{g}.{d}.{q}.B.M" for q in QUESTIONS if f"INDU.{g}.{d}.{q}.B.M" in x.columns]
            rows += _long(x, cols, seen)
            cat += [{"indicator_id": "ecfin:" + c, "set": 1, "geo": g, "group": d, "question": c.split(".")[3], "form": "level", "sa": False} for c in cols]
    x = _sheet(raw["industry_total_nsa_nace2.zip"], "industry_total_nsa_nace2.xlsx", "INDUSTRY MONTHLY")
    for g in GEOS:
        cols = [f"INDU.{g}.TOT.{q}.B.M" for q in QUESTIONS if f"INDU.{g}.TOT.{q}.B.M" in x.columns]
        rows += _long(x, cols, seen)
        cat += [{"indicator_id": "ecfin:" + c, "set": 2, "geo": g, "group": "TOT", "question": c.split(".")[3], "form": "level", "sa": False} for c in cols]
    for m in MIG_SHEETS:
        x = _sheet(raw["industry_mig_sa_nace2.zip"], "industry_mig_sa_m_nace2.xlsx", m)
        for g in GEOS:
            cols = [f"INDU.{g}.{m}.{q}.BS.M" for q in QUESTIONS if f"INDU.{g}.{m}.{q}.BS.M" in x.columns]
            rows += _long(x, cols, seen)
            cat += [{"indicator_id": "ecfin:" + c, "set": 2, "geo": g, "group": m, "question": c.split(".")[3], "form": "level", "sa": True} for c in cols]
    for zname, (member, sheet, code) in OTHER_TOTALS.items():
        x = _sheet(raw[zname], member, sheet)
        for g in GEOS:
            c = f"{code}.{g}.TOT.COF.B.M"
            if c in x.columns:
                rows += _long(x, [c], seen)
                cat.append({"indicator_id": "ecfin:" + c, "set": 2, "geo": g, "group": code, "question": "COF", "form": "level", "sa": False})
    return RD._canonical(rows), pd.DataFrame(cat), inputs


# ------------------------------------------------------------------------------------------------- FRED
def backfill_first_vintage(vint: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """History loaded into ALFRED at once has no release dates. Let V0 be a series' first vintage date and L the last
    period present in that vintage. Periods after L are "new" months with real release dates; the release lag is the
    largest (first release - month end) over them. Every period <= L (in the first vintage, or added to the history in
    a later vintage) gets an extra row with available_at = month end + that lag, and its first published value, when
    that is earlier than its recorded first release. Returns (table, {id: info})."""
    out, info = [vint], {}
    fr = RD.first_release(vint)
    for sid, g in fr.groupby("indicator_id"):
        v0 = g["available_at"].min()
        L = g.loc[g["available_at"] == v0, "period"].max()
        mend = (g["period"] + pd.offsets.MonthEnd(0)).dt.tz_localize("UTC")
        new = g["period"] > L
        if not new.any():
            info[sid] = {"first_vintage": str(v0.date()), "last_period_first_vintage": str(L.date()), "max_lag_days": None, "backfilled_periods": 0}
            continue
        lags = (g.loc[new, "available_at"] - mend[new]).dt.total_seconds().to_numpy()
        lag = max(pd.Timedelta(seconds=float(np.percentile(lags, 90))).ceil("D"), pd.Timedelta(0))
        at = mend + lag
        sel = (~new) & (at < g["available_at"])
        out.append(g[sel].assign(available_at=at[sel]))
        info[sid] = {"first_vintage": str(v0.date()), "last_period_first_vintage": str(L.date()), "max_lag_days": int(lag.days),
                     "new_periods": int(new.sum()), "backfilled_periods": int(sel.sum())}
    t = pd.concat(out, ignore_index=True).sort_values(["indicator_id", "period", "available_at"], ignore_index=True)
    return t, info


def load_fred(ids: list[str]) -> tuple[pd.DataFrame, dict, dict]:
    s = SOURCES["fred"]
    files = {k: v for k, v in s["files"].items() if k.split("/")[0] in ids}
    parts, inputs = [], {}
    for sid in sorted({k.split("/")[0] for k in files}):
        f = {k.split("/", 1)[1]: v for k, v in files.items() if k.split("/")[0] == sid}
        v, inp = RD.load_alfred(f"{ROOT}/fred/{sid}", f)
        parts.append(v)
        inputs.update(inp)
    if not parts:
        raise SystemExit("fred: no recorded files")
    vint, info = backfill_first_vintage(pd.concat(parts, ignore_index=True))
    return vint, info, inputs


# ------------------------------------------------------------------------------------------------ catalogue
def load_all(P: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Every candidate (sets 1-4) as one vintage table + catalogue; candidates that do not cover coverage_start ..
    the last origin month without a gap (final view) are dropped and listed. Returns (vint, cat, inputs, report)."""
    from . import rq1_sources as S
    ev, ecat, inputs = load_ecfin()
    fids = [i for v in P["fred"].values() for i in v]
    fv, finfo, inp = load_fred(fids)
    inputs.update(inp)
    fcat = pd.DataFrame([{"indicator_id": i, "set": 3, "geo": "", "group": grp, "question": "", "form": "logchange", "sa": None}
                         for grp, v in P["fred"].items() for i in v if i in set(fv.indicator_id)])
    cv, inp = load_ecb()
    inputs.update(inp)
    fv = pd.concat([fv, cv], ignore_index=True)
    fcat = pd.concat([fcat, pd.DataFrame([{"indicator_id": i, "set": 3, "geo": i.split(".")[2], "group": "car_registrations_ecb", "question": "",
                                           "form": "logchange", "sa": True} for i in sorted(cv.indicator_id.unique())])], ignore_index=True)
    bv, inp = S.load(P["bundesbank"])
    inputs.update(inp)
    bv = bv[bv.indicator_id.isin(P["bundesbank"]["ids"])]
    bcat = pd.DataFrame([{"indicator_id": i, "set": 4, "geo": "DE", "group": "bundesbank", "question": "", "form": "logchange", "sa": True}
                         for i in P["bundesbank"]["ids"]])
    vint = pd.concat([ev, fv, bv], ignore_index=True)
    cat = pd.concat([ecat, fcat, bcat], ignore_index=True)
    report = {"fred_not_obtained": sorted(set(fids) - set(fv.indicator_id)), "fred_backfill": finfo, "dropped_coverage": {}}
    return vint, cat, inputs, report


def coverage_filter(vint: pd.DataFrame, cat: pd.DataFrame, start, end) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fin = RD.latest(vint)
    need = pd.date_range(start, end, freq="MS")
    keep, dropped = [], {}
    for r in cat.itertuples():
        s = fin[fin.indicator_id == r.indicator_id].set_index("period")["value"]
        miss = need.difference(s.index)
        nonpos = r.form == "logchange" and (s <= 0).any()
        if len(miss) or nonpos:
            dropped[r.indicator_id] = (f"{len(miss)} months missing in {need[0].date()}..{need[-1].date()}"
                                       + (f" (first {miss[0].date()}, last {miss[-1].date()})" if len(miss) else "")
                                       + ("; non-positive values" if nonpos else ""))
        else:
            keep.append(r.indicator_id)
    cat = cat[cat.indicator_id.isin(keep)].reset_index(drop=True)
    return vint[vint.indicator_id.isin(keep)].reset_index(drop=True), cat, dropped

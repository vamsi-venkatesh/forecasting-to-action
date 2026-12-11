"""Fixed RQ1 external sources: cached raw files (outside git) and their sha256 (in git). Downloaded 2026-11-13 by
`rq1_data.fetch_*`; every run re-reads these files, refuses a changed checksum and never touches the network."""
from __future__ import annotations

from . import rq1_data as RD

US_TARGETS = ["RSAFSNA", "RSCCASN", "RSDBSN", "RSEASN", "RSFHFSN", "RSFSDPN", "RSGASSN", "RSGMSN", "RSHPCSN", "RSMVPDN",
              "RSNSRN", "RSSGHBMSN", "RSXFSN"]

SOURCES = {
    "us_retail_alfred": {"source": "alfred", "retrieved": "2026-11-13T02:43:16+00:00", "files": {
        "raw/RSAFSNA.p00.json": "091cdcd6f967d90c0bfae7cb41ed32dc4c49bb46073fbf7cb86eacf72119b020",
        "raw/RSCCASN.p00.json": "26c2b755c643dbff3eb9fb0f8988affbe5ca665fbb83a32f1243a491d88a8f15",
        "raw/RSDBSN.p00.json": "f8dc60b94e8256b9480d9b1fa777bcfef99c4195473ce741005f39ef8af64a2e",
        "raw/RSEASN.p00.json": "1a9dc57ff3ee0a064a1839c55802bb5243a29f909e5d845513c878cabe139b2c",
        "raw/RSFHFSN.p00.json": "f080854520420641677f5c9c702324e99a0b4f4dbc1339a17f3c50670d9b4e2f",
        "raw/RSFSDPN.p00.json": "36027bc41151fd8c66a80c406a4305b4e470083ad677a7f0d121bd4203a0ce54",
        "raw/RSGASSN.p00.json": "3f59c34fff23705e90dd62d8ae7d8ee66daf37d83c3c13f65f809601e05287ff",
        "raw/RSGMSN.p00.json": "657371711ea40daa5ceb69a2ba2b144b4eb1ac883b99dc5f4c96fff656c08abc",
        "raw/RSHPCSN.p00.json": "9b527987711b7bacb4a80c01d2a8abbe1c6e535a5bd44a75395914e9ada87637",
        "raw/RSMVPDN.p00.json": "74599d98e6e54a178f993620cc1292f94134262101ed334cd827afb169b14ea8",
        "raw/RSNSRN.p00.json": "8aee02346138b2127e6fc29fa8d44f70500ec3808b5c4e37218c343f1e214594",
        "raw/RSSGHBMSN.p00.json": "52a924861dd7ea481299f6493d75507e8d51c4d6640ecbee5d09d64ab5ec063b",
        "raw/RSXFSN.p00.json": "2ea6df949719297f27cbfa96c81a2f2dc91271da2fc38783b9a41f67b55f7abe"}},
    "us_indicators_alfred": {"source": "alfred", "retrieved": "2026-11-13T02:44:17+00:00", "files": {
        "raw/CPIAUCNS.p00.json": "9f0871b1d7575af35e0882095c17d753386d567b28a4404ff720b80a7a2bf6c4",
        "raw/INDPRO.p00.json": "03a1b7585a0c4d6bcd5f1963f6ee3b0b6829212774c8411049ce08acb478fbad",
        "raw/INDPRO.p01.json": "88b17cf5aa3de3570687258a67bec3f04bf8694e6ed7c6f51fd2b8cf3aee60fb",
        "raw/UMCSENT.p00.json": "c2cded491ad3b2bb9530c1580ee5747e15d248e5b196f9fc786dc7824d7864d5",
        "raw/UNRATE.p00.json": "77250a328a302ff7e67a6dafad1f75233f10bec58fb5b671e544352beb2705a7"}},
    "de_indicators_bbkrt": {"source": "bbkrt", "retrieved": "2026-11-13T02:45:10+00:00", "files": {
        "raw/bbk-orders-domestic.csv": "8d027495462279b7c97de1c68361bf59081803ca0da4d2b57efe1ea6ae579ccc",
        "raw/bbk-orders-foreign.csv": "58e757a83498148f774069e6306ec2dc991d450b771ec697b68d9351d919cef0",
        "raw/bbk-orders-industry.csv": "4adbb1543f3502187735ef187a73a8c6628aa30daf5d9f3b8cd0a72abb7c149b",
        "raw/bbk-production.csv": "4851b2b038464652295ba6eee40139f7cd388b49b4ab152c004981a233ab8171"}},
    # GDELT, retrieved 2026-11-13 02:46-03:45 UTC, 4 passes, throttled (23 logged retry attempts ; log in the cached manifest). Obtained:
    # de_auftragseingang vol+tone, de_kurzarbeit tone only (vol: rate-limited every time), us_* vol+tone.
    # de_lieferengpass: GDELT returned an empty timeline for "Lieferengpässe" (vol and tone): no data.
    "gdelt_themes": {"source": "gdelt", "end": "2026-11-01", "files": {
        "raw/de_auftragseingang.tone.json": "906d00145422366d3a2350db81d6adda71f3e30349cae2c4e4c9bc0f0c8464fe",
        "raw/de_auftragseingang.vol.json": "b5c0dfe2e6e176c9a525a1fe75cf5adaea030f8b31ec8898a906d633c6fd429a",
        "raw/de_kurzarbeit.tone.json": "f7af764d2cbca1329b2472041f973e9668789a68d66b674ce60db996c60a8d6d",
        "raw/us_consumer_spending.tone.json": "926ada268ddf3fccc602c0354a104dae914a79f0704275e41dc7f16a4a63b936",
        "raw/us_consumer_spending.vol.json": "8385f8907c3340e184b13d9a15dc9b178b319d25ea69c542f382ee65d458733f",
        "raw/us_layoffs.tone.json": "103c50e24b5fc6a627d38cc80f3d8c573194831bb38f550bf297607128ab35b1",
        "raw/us_layoffs.vol.json": "9116bcfc6dd0f9fc26e065a07b000de5d610824740db7eb24918873464cd1cbf",
        "raw/us_retail_sales.tone.json": "d3e93a019c269635393290a9224d1b5cae9335ae58eb75db738f237ebcf1884c",
        "raw/us_retail_sales.vol.json": "028c4e56572188fccf21c79ec5c7669169b2541c09709766fa819379fd2a9721"}},
}


def load(spec: dict):
    """spec = {"name": <key of SOURCES>}; returns (vintage table, {path: sha256})."""
    s = SOURCES[spec["name"]]
    if not s["files"]:
        raise SystemExit(f"source {spec['name']} has no recorded files: nothing to load")
    if s["source"] == "alfred":
        return RD.load_alfred(spec["name"], s["files"])
    if s["source"] == "bbkrt":
        return RD.load_bbkrt(spec["name"], s["files"], s["retrieved"])
    if s["source"] == "gdelt":
        return RD.load_gdelt(spec["name"], s["files"], s["end"])
    raise SystemExit(f"unknown source kind {s['source']}")

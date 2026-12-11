"""python -m forecast_worker.experiments run <config> [--out DIR] [--final]
   python -m forecast_worker.experiments verify <output dir>"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .harness import run, verify


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m forecast_worker.experiments")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one experiment config")
    r.add_argument("config", type=Path)
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--final", action="store_true",
                   help="OPEN the reserved final period: writes a dated, hashed record and a ledger line first")
    v = sub.add_parser("verify", help="re-hash an output directory against its manifest")
    v.add_argument("out", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "run":
        cfg = json.loads(a.config.read_text()) if a.config.suffix == ".json" else {}
        if cfg.get("kind") in ("rq4_reports", "iowa_papers"):
            raise SystemExit(f"kind {cfg['kind']!r} is not part of this repository")
        out = run(a.config, a.out, final=a.final)
        m = json.loads((out / "manifest.json").read_text())
        print(f"output {out}")
        print(f"wall_seconds {m['wall_seconds']} peak_rss_mb {m['peak_rss_mb']} nodes {m['dataset']['series_nodes']} "
              f"origins {len(m['origins'])} population {json.dumps(m['population'])}")
        return 0
    problems = verify(a.out)
    for x in problems:
        print("FAIL", x)
    print("verified: manifest, outputs and inputs match" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

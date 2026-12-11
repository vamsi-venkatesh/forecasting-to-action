import json, sys, pandas as pd, numpy as np
from pathlib import Path
import forecast_worker.experiments.rq1_m5_snap_cost as M
R = Path(sys.argv[1]); out = Path(sys.argv[2])
res = json.loads((R/"results.json").read_text()); cfg = json.loads((R/"resolved_config.json").read_text())
print({k: cfg[k] for k in cfg if k in ("seed","n_boot","params")} , file=sys.stderr)
def find(d, key):
    if isinstance(d, dict):
        if key in d: return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None: return r
n_boot = find(cfg, "n_boot") or find(res, "n_boot"); seed = find(cfg, "seed")
print("n_boot", n_boot, "seed", seed, file=sys.stderr)
C = pd.read_csv(R/"cost_series_origin.csv", parse_dates=["origin"])
scored = [pd.Timestamp(o) for o in res["scored_origins"]]; xmas = [pd.Timestamp(o) for o in res["windows_with_25dec"]]
sets = {"all_scored": scored, "without_25dec": [o for o in scored if o not in xmas]}
# check: the run's own pair reproduces comparisons.csv
M.C_PAIRS = [("arimax_s", "arima", "arimax_s~perm")]
chk, _ = M.reading_c(C, sets, n_boot, seed)
old = pd.read_csv(R/"comparisons.csv"); old = old[(old.reading=="C")&(old.a=="arimax_s")]
k = ["set","level","category","ratio"]
m = chk.merge(old, on=k, suffixes=("","_old"))
print("reproduction check rows", len(m), "max abs diff pct", float((m.pct-m.pct_old).abs().max()), "ci", float((m.ci_lo-m.ci_lo_old).abs().max()), file=sys.stderr)
M.C_PAIRS = [("lgbm:H+S", "lgbm:H", None), ("lgbm:H+S", "lgbm:Hd", None), ("lgbm:Hd", "lgbm:H", None)]
new, cov = M.reading_c(C, sets, n_boot, seed)
new.to_csv(out/"later_cost_19_9.csv", index=False, float_format="%.10g")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
v = new.assign(pct=(100*new.pct).round(1), lo=(100*new.ci_lo).round(1), hi=(100*new.ci_hi).round(1), p=new.dm_p_holm.round(3), ca=(100*new.coverage_a).round(1), cb=(100*new.coverage_b).round(1))
print(v[["set","a","b","level","category","ratio","series","pct","lo","hi","p","ca","cb","comparable"]].to_string(index=False))

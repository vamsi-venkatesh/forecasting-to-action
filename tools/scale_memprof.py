"""Memory profile of one scale-path evaluate (SCALE_PATH §8.6). Evidence: docs/forecast/scale-bench/memory_blocks.json.

python -m tools.scale_memprof --n N --seed S --workers W --work DIR --out OUTDIR [--params JSON] [--locals]

The panel is synth_mix(N, seed) (tools/scale_bench.py), written to WORK/panel_mixN_SEED/sales_weekly.csv by a separate
process in batches of series (write_mix: the same bytes as synth_mix(N, seed).to_csv(index=False), checked by
--check-writer), so generating it never counts in the measured process. CODE_ROOT (env) selects the code to measure
(default: this repository), e.g. an exported older commit.

Runs evaluate in this process; a sampler thread records every 0.2 s the parent RSS, the sum of children RSS, swap used
and the line of rule2._run / pipeline being executed (stage = the last '# ----' marker above that line). With --locals,
at each new parent peak (at most every 3 s) it records the sizes of the DataFrames / ndarrays held as locals by the
frames on the main thread's stack (shallow: memory_usage(deep=False) + object column pointer bytes)."""
from __future__ import annotations

import argparse, hashlib, json, os, re, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(os.environ.get("CODE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))


def write_mix(n, seed, path, batch=5000):
    """synth_mix(n, seed).to_csv(index=False), written in batches of series (same rows, same text, less memory)."""
    from tools.scale_bench import END
    rng = np.random.default_rng(seed)
    rows, first = [], True
    def flush():
        nonlocal rows, first
        if not rows:
            return
        df = pd.concat(rows, ignore_index=True)
        df["available_at"] = (df.week_start + pd.Timedelta(days=9)).dt.strftime("%Y-%m-%dT00:00:00Z")
        df["week_start"] = df.week_start.dt.strftime("%Y-%m-%d")
        df.to_csv(path, index=False, header=first, mode="w" if first else "a")
        first, rows = False, []
    for i in range(n):
        weeks = int(rng.integers(156, 261))
        t = np.arange(weeks)
        kind = i % 4
        season = 1 + rng.uniform(0, 0.4) * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 6.3))
        if kind == 0:
            mean = np.clip(float(np.exp(rng.normal(3.0, 1.0))) * (1 + rng.uniform(-0.003, 0.003) * t) * season, 0.05, None)
            y = rng.poisson(mean)
        elif kind == 1:
            m, k = rng.uniform(5, 60), rng.uniform(0.5, 1.5)
            mu = m * season
            y = 1 + rng.negative_binomial(k, k / (k + mu))
        elif kind == 2:
            y = rng.poisson(np.full(weeks, rng.uniform(0.05, 0.8)) * season)
        else:
            pz, m, k = rng.uniform(0.10, 0.45), rng.uniform(4, 30), rng.uniform(0.3, 0.8)
            y = (rng.random(weeks) < pz) * (1 + rng.negative_binomial(k, k / (k + m), size=weeks))
        start = END - pd.Timedelta(weeks=weeks - 1)
        rows.append(pd.DataFrame({"series_id": f"S{i:05d}", "week_start": pd.date_range(start, periods=weeks, freq="W-MON"),
                                  "qty": np.asarray(y, dtype=float), "generated_as": ["smooth", "erratic", "intermittent", "lumpy"][kind]}))
        if len(rows) == batch:
            flush()
    flush()



def markers(path: Path) -> list[tuple[int, str]]:
    out = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        m = re.search(r"# ---- (.+)$", line)
        if m:
            out.append((i, m.group(1).strip()[:40]))
    return out


import ctypes
_lib = ctypes.CDLL("/usr/lib/libproc.dylib")
class _RU(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(35)]


def footprint(pid: int) -> tuple[float, float]:
    """(phys_footprint, lifetime_max_phys_footprint) in MB: includes compressed memory, unlike RSS."""
    ru = _RU()
    if _lib.proc_pid_rusage(int(pid), 4, ctypes.byref(ru)) != 0:
        return float("nan"), float("nan")
    return ru.f7 / 2**20, ru.f28 / 2**20


def swap_mb() -> float:
    s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", s)
    return float(m.group(1)) if m else float("nan")


def sizes(frame) -> list:
    out = []
    for k, v in list(frame.f_locals.items()):
        try:
            if isinstance(v, pd.DataFrame):
                b = int(v.memory_usage(index=True, deep=False).sum())
                out.append((k, "DataFrame", len(v), b, list(map(str, v.columns))[:20]))
            elif isinstance(v, pd.Series):
                out.append((k, "Series", len(v), int(v.memory_usage(index=True, deep=False)), str(v.dtype)))
            elif isinstance(v, np.ndarray):
                out.append((k, "ndarray", v.size, int(v.nbytes), str(v.dtype)))
        except Exception as exc:
            out.append((k, "error", 0, 0, str(exc)[:60]))
    return sorted(out, key=lambda x: -x[3])[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="{}"); ap.add_argument("--locals", action="store_true")
    ap.add_argument("--swap-kill-mb", type=float, default=6144); ap.add_argument("--rss-kill-mb", type=float, default=12288)
    ap.add_argument("--gen-only", action="store_true"); ap.add_argument("--check-writer", action="store_true")
    a = ap.parse_args()
    from tools.scale_bench import BASE, synth_mix, hashes
    if a.check_writer:
        p = Path(a.work) / "check_writer.csv"; p.parent.mkdir(parents=True, exist_ok=True)
        write_mix(1203, 7, p, batch=100)
        same = p.read_bytes() == synth_mix(1203, seed=7).to_csv(index=False).encode(); p.unlink()
        print("write_mix == synth_mix:", same); return
    data = Path(a.work) / f"panel_mix{a.n}_{a.seed}"; data.mkdir(parents=True, exist_ok=True)
    if a.gen_only:
        write_mix(a.n, a.seed, data / "sales_weekly.csv"); return
    t = time.perf_counter()
    if not (data / "sales_weekly.csv").exists():
        subprocess.run([sys.executable, "-W", "ignore", "-m", "tools.scale_memprof", "--n", str(a.n), "--seed", str(a.seed), "--work", a.work,
                        "--out", a.out, "--gen-only"], cwd=ROOT, check=True)
    gen_s = time.perf_counter() - t
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rec_path = out.parent / f"{out.name}.mem.json"
    files = {}
    for f in ("rule2.py", "pipeline.py", "blocks.py", "globalml.py", "panel.py"):
        p = ROOT / "forecast_worker" / "scale" / f
        if p.exists():
            files[str(p)] = markers(p)
    me = psutil.Process()
    main_id = threading.main_thread().ident
    state = {"samples": 0, "parent_peak": 0.0, "children_peak": 0.0, "together_peak": 0.0, "together_at": None,
             "fp_parent_peak": 0.0, "fp_children_concurrent_peak": 0.0, "fp_together_peak": 0.0, "fp_together_at": None,
             "fp_child_lifetime_max": {}, "swap_peak": 0.0, "swap_start": swap_mb(), "stages": {}, "peaks_locals": [], "killed": None}
    stop = threading.Event()
    last_loc = [0.0]

    def where():
        fr = sys._current_frames().get(main_id)
        stack = []
        while fr is not None:
            fn = fr.f_code.co_filename
            if fn in files:
                stack.append(fr)
            fr = fr.f_back
        if not stack:
            return "outside", None
        top = stack[-1]                     # outermost tracked frame (rule2._run or pipeline.evaluate)
        inner = stack[0]
        for f in stack:                     # prefer the _run / evaluate frame for the stage label
            if f.f_code.co_name in ("_run", "_evaluate", "run_blocks"):
                top = f; break
        lab = "start"
        for ln, name in files[top.f_code.co_filename]:
            if ln <= top.f_lineno:
                lab = name
        tag = "|lgbm" if any(f.f_code.co_filename.endswith("globalml.py") for f in stack) else ("|load" if any(f.f_code.co_filename.endswith("panel.py") for f in stack) else "")
        return f"{top.f_code.co_name}:{lab}{tag}", stack

    def sample():
        k = 0
        while not stop.is_set():
            try:
                p = me.memory_info().rss / 2**20
                kids = me.children(recursive=True)
                c = sum(ch.memory_info().rss for ch in kids) / 2**20
                fpp, fpl = footprint(me.pid)
                fc = 0.0
                for ch in kids:
                    cur, mx = footprint(ch.pid)
                    if cur == cur:
                        fc += cur
                        state["fp_child_lifetime_max"][str(ch.pid)] = max(state["fp_child_lifetime_max"].get(str(ch.pid), 0.0), mx)
            except Exception:
                time.sleep(0.2); continue
            sw = swap_mb() if k % 5 == 0 else state["swap_peak"]
            k += 1
            lab, stack = where()
            st = state["stages"].setdefault(lab, {"parent_max": 0.0, "children_max": 0.0, "together_max": 0.0, "n": 0})
            st["parent_max"] = max(st["parent_max"], p); st["children_max"] = max(st["children_max"], c)
            st["together_max"] = max(st["together_max"], p + c); st["n"] += 1
            state["samples"] += 1
            state["children_peak"] = max(state["children_peak"], c)
            state["fp_parent_peak"] = max(state["fp_parent_peak"], fpl if fpl == fpl else fpp)
            state["fp_children_concurrent_peak"] = max(state["fp_children_concurrent_peak"], fc)
            st["fp_parent_max"] = max(st.get("fp_parent_max", 0.0), fpp); st["fp_together_max"] = max(st.get("fp_together_max", 0.0), fpp + fc)
            if fpp + fc > state["fp_together_peak"]:
                state["fp_together_peak"] = fpp + fc; state["fp_together_at"] = lab
            state["swap_peak"] = max(state["swap_peak"], sw)
            if p + c > state["together_peak"]:
                state["together_peak"] = p + c; state["together_at"] = lab
            if p > state["parent_peak"]:
                state["parent_peak"] = p
                if a.locals and stack and time.time() - last_loc[0] > 3:
                    last_loc[0] = time.time()
                    state["peaks_locals"].append({"parent_mb": round(p), "stage": lab,
                                                  "frames": [{"fn": f.f_code.co_name, "line": f.f_lineno, "locals": sizes(f)} for f in stack[:3]]})
                    state["peaks_locals"] = state["peaks_locals"][-6:]
            if sw > a.swap_kill_mb or fpp + fc > a.rss_kill_mb:
                state["killed"] = {"swap_mb": sw, "parent_mb": p, "children_mb": c, "stage": lab}
                rec_path.write_text(json.dumps(state, indent=1, default=str))
                for ch in me.children(recursive=True):
                    ch.kill()
                os._exit(3)
            if k % 25 == 0:
                rec_path.write_text(json.dumps(state, indent=1, default=str))
            time.sleep(0.2)

    th = threading.Thread(target=sample, daemon=True); th.start()
    params = {**BASE, "scale_rule": "scale-rule-3", "scale_calibration": "v1", "workers": a.workers, **json.loads(a.params)}   # §8.6 profiles: v1
    from forecast_worker.scale import evaluate
    t = time.perf_counter()
    res = evaluate(data, out, params)
    wall = time.perf_counter() - t
    stop.set(); th.join()
    import resource
    state.update({"n": a.n, "seed": a.seed, "workers": a.workers, "params": params, "gen_seconds": round(gen_s, 1),
                  "wall_seconds": round(wall, 2), "timing": res["timing"],
                  "parent_ru_maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
                  "work_dir_mb": round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20, 1),
                  "hashes": hashes(out)})
    rec_path.write_text(json.dumps(state, indent=1, default=str))
    state["fp_children_sum_of_peaks"] = round(sum(state["fp_child_lifetime_max"].values()), 1)
    rec_path.write_text(json.dumps(state, indent=1, default=str))
    print(json.dumps({k: state[k] for k in ("wall_seconds", "parent_peak", "children_peak", "together_peak", "together_at", "fp_parent_peak",
                                           "fp_children_concurrent_peak", "fp_children_sum_of_peaks", "fp_together_peak", "fp_together_at", "swap_peak", "swap_start")}))


if __name__ == "__main__":
    main()

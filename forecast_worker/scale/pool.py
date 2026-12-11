"""Step 2 (SCALE_RESEARCH_2026-11-14 §5.1 change 3): the statistical fits of one run spread over a persistent pool of
worker processes, without changing a single forecast.

- One pool per run, started once in `evaluate` and closed at the end (a pool start costs seconds on macOS; it is never
  started per call). `workers = 1` runs the very same Rollers in-process, exactly as step 1.
- Chunk c of the series (`roll.chunks`) is owned by worker c % W for the whole run: its fitted models stay in that
  worker between the backtest, the tail and the issue, and only point-forecast arrays come back to the parent.
- Results are gathered by chunk index, never by completion order, so the merged arrays are the serial ones.
- No nested parallelism: every worker starts with OMP / OpenBLAS / MKL / Accelerate (vecLib) / numexpr / numba thread
  counts set to 1 in its environment (set before the process starts, so it holds for `spawn` and `fork`) and, once
  running, threadpoolctl limits every loaded BLAS/OpenMP pool to 1 and numba to 1 thread. `stats()` reports what each
  worker actually has, so the cap is checked on the running processes, not assumed.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import resource
import sys
import time

import numpy as np

from .roll import Roller

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")
MAX_WORKERS = 6                    # this repo's machines: never more than the 6-core server has


def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 2**20 if sys.platform == "darwin" else r / 1024, 1)


def _thread_state() -> dict:
    out = {"env": {k: os.environ.get(k) for k in THREAD_VARS}}
    try:
        from threadpoolctl import threadpool_info
        out["threadpools"] = [{"api": x.get("user_api"), "lib": x.get("internal_api"), "threads": x.get("num_threads")}
                              for x in threadpool_info()]
    except ImportError:            # pragma: no cover - threadpoolctl ships with scikit-learn in the worker venv
        out["threadpools"] = None
    if "numba" in sys.modules:
        out["numba_threads"] = int(sys.modules["numba"].get_num_threads())
    return out


class _Chunks:
    """The Rollers of the chunks one process owns; also the whole in-process path when workers = 1."""

    def __init__(self, items, cal, gap, h, opts):
        # items: [(chunk index, panel the rollers read, local rows, global rows)]
        self.items = [(c, Roller(p, local, cal, gap, h, opts), None if glob is None else np.asarray(glob, dtype=np.int64))
                      for c, p, local, glob in items]

    def roll(self, models, origins, refit_at, applies=None, only=None):
        """only: chunk indices to roll (None = every chunk this process owns); a chunk's fits do not depend on any
        other chunk, so rolling the chunks in several calls gives the same arrays (SCALE_PATH §8.6 blocks)."""
        res = []
        for c, ro, glob in self.items:
            if only is not None and c not in only:
                continue
            sec: dict = {}
            fits0 = ro.fits
            out, sk = ro.roll(models, origins, refit_at, sec, applies)
            if glob is not None and len(out["row"]):          # sub-panel rows -> the run's global series rows
                out["row"] = glob[out["row"].astype(np.int64)]
            res.append((c, out, sk, sec, ro.fits - fits0))
        return res

    def keep(self, models):
        for _, ro, _ in self.items:
            ro.keep(models)


def _worker(conn, items, cal, gap, h, opts):
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:            # pragma: no cover
        pass
    try:
        import numba
        numba.set_num_threads(1)
    except Exception:              # numba absent or already at 1
        pass
    state = _Chunks(items, cal, gap, h, opts)
    conn.send(("ready", os.getpid()))
    while True:
        cmd, args = conn.recv()
        try:
            if cmd == "roll":
                conn.send(("ok", state.roll(*args)))
            elif cmd == "keep":
                state.keep(args); conn.send(("ok", None))
            elif cmd == "stats":
                conn.send(("ok", {"pid": os.getpid(), "peak_rss_mb": _rss_mb(), **_thread_state()}))
            elif cmd == "stop":
                conn.send(("ok", None)); break
        except Exception as exc:    # surfaced in the parent, never swallowed
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
    conn.close()


class SeriesPool:
    """Rollers over every chunk of the panel, in-process (workers = 1) or in W persistent worker processes."""

    starts = 0                                   # pools started in this process (tests: one per run)

    def __init__(self, panel, chunk_rows: list[range], cal, gap: int, h: int, opts: dict, workers: int = 1,
                 start_method: str | None = None):
        self.workers = max(1, min(int(workers), MAX_WORKERS, len(chunk_rows)))
        self.n_chunks = len(chunk_rows)
        self.procs, self.conns = [], []
        self.start_seconds = 0.0
        if self.workers == 1:
            # exactly step 1: one Roller per chunk over the whole panel, global rows
            self.local = _Chunks([(c, panel, rows, None) for c, rows in enumerate(chunk_rows)], cal, gap, h, opts)
            return
        self.local = None
        t = time.perf_counter()
        ctx = mp.get_context(start_method) if start_method else mp.get_context()
        self.start_method = ctx.get_start_method()
        own = [[] for _ in range(self.workers)]
        for c, rows in enumerate(chunk_rows):
            own[c % self.workers].append((c, rows))
        saved = {k: os.environ.get(k) for k in THREAD_VARS}
        os.environ.update({k: "1" for k in THREAD_VARS})
        try:
            for w in range(self.workers):
                items = []
                for c, rows in own[w]:
                    sub = panel.subset(rows)
                    items.append((c, sub, range(len(rows)), np.arange(rows.start, rows.stop)))
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(b, items, cal, gap, h, opts), daemon=True)
                p.start(); b.close()
                self.procs.append(p); self.conns.append(a)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        for a in self.conns:
            msg = a.recv()
            if msg[0] != "ready":
                raise RuntimeError(f"scale worker failed to start: {msg}")
        SeriesPool.starts += 1
        self.start_seconds = time.perf_counter() - t

    def _all(self, cmd, args=None):
        for a in self.conns:
            a.send((cmd, args))
        return self._recv_all()

    def _recv_all(self):
        out = []
        for a in self.conns:
            kind, val = a.recv()
            if kind == "error":
                raise RuntimeError(f"scale worker: {val}")
            out.append(val)
        return out

    def roll(self, models, origins, refit_at, seconds: dict, applies: dict | None = None) -> tuple[list[dict], list[dict], int]:
        """Point forecasts of every chunk, merged in chunk order. Returns (parts, skipped, fits)."""
        return self.roll_finish(self.roll_start(models, origins, refit_at, applies), seconds)

    def roll_start(self, models, origins, refit_at, applies: dict | None = None, chunks=None):
        """Send the roll to the workers and return without waiting (in-process: computed here, now). roll_finish
        collects it; the caller may do other work in between (rule2: the global LightGBM). chunks: only these chunk
        indices (a block of series, blocks.py); None = every chunk."""
        only = None if chunks is None else set(int(c) for c in chunks)
        if self.local is not None:
            return ("done", self.local.roll(models, origins, refit_at, applies, only))
        for a in self.conns:
            a.send(("roll", (models, origins, refit_at, applies, only)))
        return ("sent", None)

    def roll_finish(self, pending, seconds: dict) -> tuple[list[dict], list[dict], int]:
        kind, res = pending
        if kind == "sent":
            res = [x for part in self._recv_all() for x in part]
        res.sort(key=lambda x: x[0])
        parts, skipped, fits = [], [], 0
        for _, out, sk, sec, f in res:
            parts.append(out); skipped += sk; fits += f
            for m, v in sec.items():
                seconds[m] = seconds.get(m, 0.0) + v
        return parts, skipped, fits

    def keep(self, models) -> None:
        if self.local is not None:
            self.local.keep(models)
        else:
            self._all("keep", list(models))

    def stats(self) -> dict:
        """Peak memory of the parent and of each worker (MB, ru_maxrss), and the thread caps each worker runs with."""
        ws = self._all("stats") if self.local is None else []
        return {"workers": self.workers, "start_method": getattr(self, "start_method", None), "chunks": self.n_chunks,
                "pool_start_seconds": round(self.start_seconds, 3), "parent_peak_rss_mb": _rss_mb(),
                "worker_peak_rss_mb": [w["peak_rss_mb"] for w in ws],
                "worker_peak_rss_mb_sum": round(sum(w["peak_rss_mb"] for w in ws), 1),
                "worker_threads": [{k: w[k] for k in ("env", "threadpools", "numba_threads") if k in w} for w in ws]}

    def close(self) -> None:
        if self.local is None and self.conns:
            try:
                self._all("stop")
            except (EOFError, OSError, RuntimeError):
                pass
            for p in self.procs:
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
            self.conns, self.procs = [], []

"""Load a long-format panel once and keep it as sorted per-series numpy arrays (no pandas copy per origin).

Same input contract and the same meaning as baseline._load (sales_*.csv with series_id, week_start|period_start,
the owner-mapped quantity column and available_at; the owner's missing-period answer; inventory.csv stock-outs),
written vectorised so 10,000 series load in seconds. baseline._load itself is not changed or called.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..calendar import Calendar

NEVER = np.iinfo(np.int64).max          # available_at unknown (an imputed period): never known


@dataclass
class Panel:
    ids: list[str]                      # sorted series ids
    indptr: np.ndarray                  # rows of series i are indptr[i]:indptr[i+1]
    ds: np.ndarray                      # datetime64[ns], sorted within each series
    y: np.ndarray                       # float64
    avail: np.ndarray                   # int64 ns UTC, NEVER when unknown
    imputed: np.ndarray                 # bool
    stockout: np.ndarray                # bool
    info: dict
    now: int = NEVER                    # int ns UTC: nothing published after this is ever read (the run's clock)
    segment: np.ndarray | None = None   # step 3a: demand class per series (object array), None under scale-rule-1

    def last(self) -> pd.Timestamp:
        """The last period with a row published by `now`."""
        return pd.Timestamp(self.ds[self.avail <= self.now].max())

    def frame(self) -> pd.DataFrame:
        sizes = np.diff(self.indptr)
        av = pd.Series(pd.to_datetime(self.avail, utc=True)).where(self.avail != NEVER)
        return pd.DataFrame({"unique_id": np.repeat(np.array(self.ids, dtype=object), sizes), "ds": self.ds, "y": self.y,
                             "imputed": self.imputed, "stockout": self.stockout, "available_at": av})

    def series(self, i: int) -> slice:
        return slice(int(self.indptr[i]), int(self.indptr[i + 1]))

    def subset(self, rows: range) -> "Panel":
        """The series rows[0] .. rows[-1] (contiguous) as their own Panel: what one pool worker is sent (step 2)."""
        a, b = int(self.indptr[rows.start]), int(self.indptr[rows.stop])
        return Panel(self.ids[rows.start:rows.stop], self.indptr[rows.start:rows.stop + 1] - a, self.ds[a:b], self.y[a:b],
                     self.avail[a:b], self.imputed[a:b], self.stockout[a:b], self.info, self.now,
                     None if self.segment is None else self.segment[rows.start:rows.stop])


def from_frame(df: pd.DataFrame, info: dict | None = None, now: pd.Timestamp | None = None) -> Panel:
    """A frame with unique_id, ds, y, available_at (UTC) and optional imputed / stockout columns."""
    df = df.sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)
    ids, start = np.unique(df["unique_id"].astype(str).to_numpy(), return_index=True)
    indptr = np.append(start, len(df)).astype(np.int64)
    av = pd.to_datetime(df["available_at"], utc=True)
    ns = av.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]").astype(np.int64)
    avail = np.where(av.isna().to_numpy(), NEVER, ns)
    return Panel(list(ids), indptr, pd.to_datetime(df["ds"]).to_numpy("datetime64[ns]"), df["y"].to_numpy(float),
                 avail.astype(np.int64), df.get("imputed", pd.Series(False, index=df.index)).to_numpy(bool),
                 df.get("stockout", pd.Series(False, index=df.index)).to_numpy(bool), info or {},
                 NEVER if now is None else int(pd.Timestamp(now).tz_convert("UTC").value))


READ_ROWS = 1_000_000          # rows parsed at a time (memory, SCALE_PATH §8.6; never changes a value)


def _read_sales(p: Path, qmap: dict) -> pd.DataFrame:
    """One sales file -> unique_id, ds, y, available_at. Read in slices of READ_ROWS rows, only the four columns used,
    instead of every column of every row as text at once (at 100,000 series that text alone is several GB). Each value
    is parsed exactly as before: as text, then pd.to_numeric / pd.to_datetime; the date format is the one pandas infers
    for the whole column (from its first non-empty value, as pd.to_datetime does), fixed for every slice."""
    from pandas.core.tools.datetimes import _guess_datetime_format_for_array
    head = pd.read_csv(p, dtype=str, nrows=0)
    col = next((c for c in head.columns if c in qmap), None)
    if col is None:
        raise SystemExit(f"{p.name}: no quantity column the owner mapped")
    date_col = "week_start" if "week_start" in head.columns else "period_start"
    if date_col not in head.columns:
        raise SystemExit(f"{p.name}: no week_start or period_start column")
    use = [c for c in dict.fromkeys(("series_id", date_col, col, "available_at")) if c in head.columns]
    fmt, parts = {}, []
    for df in pd.read_csv(p, dtype=str, usecols=use, chunksize=READ_ROWS):
        for c in (date_col, "available_at"):
            if c not in fmt and c in df:
                v = df[c].dropna()
                if len(v):
                    fmt[c] = _guess_datetime_format_for_array(np.asarray(v.iloc[:1], dtype=object)) or "mixed"
        parts.append(pd.DataFrame({"unique_id": df["series_id"], "ds": pd.to_datetime(df[date_col], format=fmt.get(date_col)),
                                   "y": pd.to_numeric(df[col]),
                                   "available_at": pd.to_datetime(df["available_at"], utc=True, format=fmt.get("available_at"))}))
    if not parts:                     # header only: as before, an empty frame
        df = pd.read_csv(p, dtype=str)
        return pd.DataFrame({"unique_id": df["series_id"], "ds": pd.to_datetime(df[date_col]), "y": pd.to_numeric(df[col]),
                             "available_at": pd.to_datetime(df["available_at"], utc=True)})
    return pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]


def load(data: Path, answers: dict, cal: Calendar, now: pd.Timestamp | None = None) -> Panel:
    qmap = answers.get("quantity_columns")
    missing_policy = answers.get("missing_weeks")
    if not qmap or missing_policy not in {"missing", "zero"}:
        raise SystemExit("baseline needs the owner's answers: quantity_columns and missing_weeks")
    frames = []
    for p in sorted(data.glob("sales_*.csv")):
        frames.append(_read_sales(p, qmap))
    if not frames:
        raise SystemExit("no sales_*.csv file")
    sales = pd.concat(frames).sort_values(["unique_id", "ds"], kind="mergesort").drop_duplicates(["unique_id", "ds"], keep="last")
    if cal.name == "monthly" and (sales["ds"].dt.day != 1).any():
        raise SystemExit("monthly periods must start on the first day of the month; confirm monthly aggregation in the mapping")
    # every period between a series' first and last row (as baseline._load: pd.date_range per series)
    bounds = sales.groupby("unique_id")["ds"].agg(["min", "max"])
    if missing_policy == "zero":
        # D5.1 (PROTOCOL_IOWA_OPS.md): "missing weeks = zero" means a period without a row is an observed zero, so
        # every series runs to the file's last period (a series without a row there still gets a forecast)
        bounds["max"] = sales["ds"].max()
    grid = pd.concat([pd.DataFrame({"unique_id": sid, "ds": pd.date_range(lo, hi, freq=cal.freq)})
                      for sid, lo, hi in zip(bounds.index, bounds["min"], bounds["max"])], ignore_index=True)
    full = grid.merge(sales, on=["unique_id", "ds"], how="left")
    imputed = full["y"].isna()
    filled_zero = 0
    if missing_policy == "zero":
        # ... known at the same delay as the series' recorded periods (the median of available_at - period start over
        # its rows; a series with no known delay keeps the filled periods unknown, as before)
        filled = full["y"].isna().to_numpy()
        filled_zero = int(filled.sum())
        if filled.any():
            rec = sales[sales["available_at"].notna()]
            delay = (rec["available_at"].dt.tz_convert("UTC").dt.tz_localize(None) - rec["ds"]).groupby(rec["unique_id"]).median()
            d = full["unique_id"].map(delay)
            at = (full["ds"] + d).dt.tz_localize("UTC")
            full["available_at"] = full["available_at"].where(~filled, at)
        full["y"] = full["y"].fillna(0.0); imputed[:] = False
    else:
        full["y"] = full.groupby("unique_id")["y"].ffill()
    full["imputed"] = imputed.to_numpy(bool)
    stockout = pd.Series(False, index=full.index)
    if (data / "inventory.csv").exists():
        stock = pd.read_csv(data / "inventory.csv", dtype=str)
        snap = pd.to_datetime(stock["snapshot_time"].str[:10])
        monday = snap - pd.to_timedelta(snap.dt.weekday, unit="D")
        zero = pd.DataFrame({"unique_id": stock["series_id"], "ds": monday})[pd.to_numeric(stock["usable_on_hand"]).to_numpy() == 0]
        keys = set(zip(zero["unique_id"], zero["ds"]))
        stockout = pd.Series([k in keys for k in zip(full["unique_id"], full["ds"])], index=full.index) if keys else stockout
    full["stockout"] = stockout.to_numpy(bool)
    # Rows published after `now` are kept but never read: every history masks values unpublished by min(the origin's
    # issue cutoff, now) and forward-fills them from the known past (baseline.training_at's rule). The default
    # evaluate drops such rows instead; masking keeps the period grid intact and reads no more than dropping does.
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    info = {"missing_policy": missing_policy, "quantity_columns": qmap,
            "imputed_periods": int(full["imputed"].sum()), "stockout_periods": int(full["stockout"].sum())}
    if filled_zero:
        info["zero_filled_periods"] = filled_zero
    return from_frame(full, info, now)

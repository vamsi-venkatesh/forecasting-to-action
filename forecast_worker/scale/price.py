"""The price group of the outside-factors step (PROTOCOL_IOWA_OPS.md addition D12 point 1; the method of D11 Part A).

Built from the customer's own file when the mapped file has a revenue column and a quantity column: no other source,
no network. Per item and target week d, from weeks up to d - 1 only:
  p:log_price           log of the current price, value.price_from_revenue (revenue over quantity of the item's last 8
                        weeks with sales before the decision)
  p:dlog_4|13|52        its log change against the current price 4, 13 and 52 weeks earlier
  p:log_rel_category    log of the current price over the median current price of the item's group (the file's category
                        column; all items when the file has none)
  p:weeks_since_change  weeks since the last change of the weekly unit price (revenue / quantity of a week with sales)
                        above 0.5 %
Control: each item receives the columns of another item of its group (a fixed random permutation inside the group).
These functions were written for D11 (experiments/iowa_factors2.py imports them from here, unchanged).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import value as V

PRICE_WEEKS = 8
CHANGE_P = 0.005
P_COLS = ["p:log_price", "p:dlog_4", "p:dlog_13", "p:dlog_52", "p:log_rel_category", "p:weeks_since_change"]
INPUT = "price_input.parquet"      # written into a job's private staging folder before the mapping step (not a .csv:
                                   # the mapping step and the panel read every .csv as data)
INFO = "price_input.json"




# ------------------------------------------------------------------------------------------------ price features
def unit_price(Y: np.ndarray, D: np.ndarray) -> np.ndarray:
    """revenue / quantity of each week with quantity > 0 and revenue > 0; NaN otherwise."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((Y > 0) & (D > 0), D / Y, np.nan)


def change_weeks(U: np.ndarray, thr: float) -> np.ndarray:
    """Boolean (n, T): week c has a unit price and it differs by more than thr from the unit price of the item's
    previous week with a unit price."""
    n, T = U.shape
    out = np.zeros((n, T), bool)
    for i in range(n):
        pos = np.flatnonzero(np.isfinite(U[i]))
        if len(pos) < 2:
            continue
        u = U[i, pos]
        out[i, pos[1:]] = np.abs(u[1:] / u[:-1] - 1.0) > thr
    return out


def current_price(Y: np.ndarray, D: np.ndarray) -> np.ndarray:
    """CP (n, T + 1): column d = the price known at origin d - 1 (value.price_from_revenue for week d: the item's
    last 8 weeks with sales among weeks <= d - 1); column 0 NaN. Column T is the origin after the last data week."""
    n, T = Y.shape
    CP = np.full((n, T + 1), np.nan)
    Yx = np.concatenate([Y, np.zeros((n, 1))], axis=1)        # one empty week so that week T can be asked for
    Dx = np.concatenate([D, np.zeros((n, 1))], axis=1)
    CP[:, 1:] = V.price_from_revenue(Yx, Dx, 1, T, PRICE_WEEKS)
    return CP


def price_features(Y: np.ndarray, D: np.ndarray, cats: np.ndarray) -> np.ndarray:
    """(6, n, T + 1) feature arrays indexed by target week d; every entry of column d uses weeks <= d - 1 only."""
    n, T = Y.shape
    CP = current_price(Y, D)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(CP > 0, np.log(CP), np.nan)
    def lagged(k):
        out = np.full_like(L, np.nan)
        out[:, k:] = L[:, k:] - L[:, :-k]
        return out
    rel = np.full_like(L, np.nan)
    for c in np.unique(cats):
        m = cats == c
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(np.where(CP[m] > 0, CP[m], np.nan), axis=0)
        rel[m] = L[m] - np.where(med > 0, np.log(med), np.nan)[None, :]
    C = change_weeks(unit_price(Y, D), CHANGE_P)                # (n, T): change at week c
    since = np.full((n, T + 1), np.nan)
    for i in range(n):
        last = -1
        for d in range(1, T + 1):                                # row d may use weeks <= d - 1
            if C[i, d - 1]:
                last = d - 1
            if last >= 0:
                since[i, d] = (d - 1) - last
    return np.stack([L, lagged(4), lagged(13), lagged(52), rel, since])


def permutation(cats: np.ndarray, seed: int) -> np.ndarray:
    """src[i] = the product whose price features product i receives: a fixed random permutation inside each category
    (items in their given order; numpy default_rng(seed), categories in sorted order)."""
    rng = np.random.default_rng(int(seed))
    src = np.arange(len(cats))
    for c in sorted(set(cats)):
        m = np.flatnonzero(cats == c)
        src[m] = m[rng.permutation(len(m))]
    return src


def price_table(feat: np.ndarray, ids: list[str], weeks: pd.DatetimeIndex, src: np.ndarray | None = None,
                prefix: str = "p:") -> pd.DataFrame:
    """Long per-series table (unique_id, ds, the six columns) for target weeks weeks[1] .. weeks[-1] + 1 week."""
    n = len(ids)
    T1 = feat.shape[2]
    ds = pd.DatetimeIndex(list(weeks[1:]) + [weeks[-1] + pd.Timedelta(weeks=1)])[: T1 - 1]
    f = feat[:, src, 1:] if src is not None else feat[:, :, 1:]
    out = pd.DataFrame({"unique_id": np.repeat(np.asarray(ids, dtype=object), len(ds)), "ds": np.tile(ds.to_numpy(), n)})
    for k, c in enumerate(P_COLS):
        out[c.replace("p:", prefix, 1)] = f[k].reshape(-1).astype(np.float32)
    return out


def with_w1(pt: pd.DataFrame, w1: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The per-series table with the W1 columns of each target week added (the same for every series)."""
    w = w1.reindex(pd.DatetimeIndex(pt.ds)).reset_index(drop=True).astype(np.float32)
    return pd.concat([pt.reset_index(drop=True), w], axis=1), list(w1.columns)


# ------------------------------------------------------------------------------------------------ the product's input
def write_input(data: Path, answers: dict, value_columns: dict | None) -> dict | None:
    """Before the mapping step replaces the raw files: the item-week table of revenue and quantity (and the group) read
    from the raw data files with the confirmed mapping, as value_job.load_history reads them. The revenue and group
    columns are the project's confirmed value columns, else suggested by column name (recorded which). None (no file
    written) when the file has no revenue column."""
    from ..value_job import ROLE_HINTS, _data_files, load_history, suggest_roles
    data = Path(data)
    try:
        files = _data_files(data)
    except SystemExit:
        return None
    files = [p for p in files if not p.name.startswith("sales_") and p.name != INPUT]
    if not files:
        return None
    cols = list(pd.read_csv(files[0], nrows=0).columns)
    given = {k: v for k, v in (value_columns or {}).items() if k in ("revenue", "category") and v}
    m = (answers or {}).get("columns") or {}
    taken = {m.get("date") or "", *(m.get("series") or []), *((answers or {}).get("quantity_columns") or {})}
    roles = given or {k: v for k, v in suggest_roles(cols, taken).items() if k in ("revenue", "category")}
    if not roles.get("revenue") or roles["revenue"] not in cols:
        return None
    roles = {k: v for k, v in roles.items() if v in cols}
    try:
        hist, info = load_history(files, answers, roles)
    except SystemExit:
        return None
    if hist.D is None:
        return None
    n, T = hist.Y.shape
    ii, wi = np.nonzero(hist.R)
    out = pd.DataFrame({"item": np.asarray(hist.items, dtype=object)[ii], "week": hist.weeks[wi].strftime("%Y-%m-%d"),
                        "quantity": hist.Y[ii, wi], "revenue": hist.D[ii, wi],
                        "group": hist.category[ii] if "category" in roles else "all"})
    out.to_parquet(data / INPUT, index=False)
    info = {"revenue": roles["revenue"], "group": roles.get("category"), "source": "confirmed" if given else "suggested by column name",
            "items": int(n), "weeks": int(T)}
    (data / INFO).write_text(json.dumps(info) + "\n")
    return info


def read_input(data: Path) -> pd.DataFrame | None:
    p = Path(data) / INPUT if data else None
    if not p or not p.exists():
        return None
    f = pd.read_parquet(p)
    f["item"], f["group"] = f["item"].astype(str), f["group"].astype(str)
    f["week"] = pd.to_datetime(f.week)
    return f


def matrices(f: pd.DataFrame, ids: list[str], weeks: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Y, D, groups) for the panel's series ids on weeks (zero where the file has no row)."""
    ii = pd.Index(ids).get_indexer(f.item.astype(str))
    wi = pd.DatetimeIndex(weeks).get_indexer(f.week)
    ok = (ii >= 0) & (wi >= 0)
    Y = np.zeros((len(ids), len(weeks)))
    D = np.zeros_like(Y)
    Y[ii[ok], wi[ok]] = f.quantity.to_numpy(float)[ok]
    D[ii[ok], wi[ok]] = f.revenue.to_numpy(float)[ok]
    g = f.drop_duplicates("item").set_index("item")["group"].astype(str)
    grp = g.reindex(ids).fillna("all").to_numpy(object)
    return Y, D, grp


def table(f: pd.DataFrame, ids: list[str], weeks: pd.DatetimeIndex, seed: int | None = None, prefix: str = "p:") -> pd.DataFrame:
    """The per-series price table for the panel's series on target weeks weeks[1] .. weeks[-1] + 1 (seed: the permuted
    control)."""
    Y, D, grp = matrices(f, ids, weeks)
    feat = price_features(Y, D, grp)
    src = None if seed is None else permutation(grp, seed)
    return price_table(feat, ids, weeks, src, prefix)


def rebuild(spec: dict, data: Path, ids: list[str] | None = None) -> dict | None:
    """An issue's copy of a per-series added-column table whose price group was used (D12): the price rows rebuilt from
    the issue's own data (price_input.csv, written by the job before the mapping step), every other column taken from
    the evaluation's stored table by week. Written into the issue's staging folder; returns the new spec (None: no
    price input, the stored table is used as it is)."""
    import hashlib
    f = read_input(data)
    if f is None:
        return None
    old = pd.read_parquet(spec["path"])
    other = [c for c in old.columns if c not in ("unique_id", "ds") and not c.startswith("p:")]
    ids = sorted(f.item.astype(str).unique()) if ids is None else list(ids)
    weeks = pd.date_range(f.week.min(), f.week.max(), freq="7D")
    t = table(f, ids, weeks)
    if other:
        w = old.drop_duplicates("ds").set_index("ds")[other]
        w.index = pd.DatetimeIndex(w.index)
        t = pd.concat([t.reset_index(drop=True), w.reindex(pd.DatetimeIndex(t.ds)).reset_index(drop=True)], axis=1)
    cols = [c for c in t.columns if c not in ("unique_id", "ds")]
    t[cols] = t[cols].astype(np.float32)
    path = Path(data) / "outside_factors_table_issue.parquet"
    t.to_parquet(path, index=False)
    return {**spec, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rebuilt_from": "the issue's own data (D12 price group)"}

"""Value engine: what ordering from the forecasts is worth, for any weekly item file (product function, P3).

The eight reasons a company pays a forecast provider (PROTOCOL_IOWA_OPS.md section 0) are shown for the user's own
data. This module computes the numeric parts on the worker side; the engine adds the records it holds (approvals,
writes to the business system, job times) when it serves the report.

Ordering model (PROTOCOL_IOWA_OPS.md section 3, the same for every method). Weekly review. At the END of week t the
demand of weeks <= t is known and an order is placed; with lead time L weeks it arrives at the START of week t + L + 1,
so the order-up-to level covers W = L + 1 weeks. In week t: receive what is due, fill min(on hand, demand), the rest
is lost, hold the end stock. Orders in whole cases, order-up-to S: q = round_up_to_case(max(S - position, 0)).
Start stock of a window = the method's order-up-to level at the decision before the window, rounded up to cases.

Three ways of ordering:
  fixed rule    order up to k x the mean weekly demand of the last 52 weeks;
  spreadsheet   forecast of the next W weeks = W x mean(last 8 weeks) x a seasonal index (section 4), order up to
                forecast + z x sd(last 26 weeks) x sqrt(W);
  system        the product's own point forecast for the W weeks plus the tau-quantile of the item's own past
                out-of-sample W-week errors (pool of the last `pool` origins; D2.2).

Money: holding per unit on hand at the end of a week = hold_rate x c / 52; a lost unit costs p - c. Price p and cost c
come from the file (recorded unit price / unit cost, or revenue / quantity over the item's last 8 sales weeks), each
the value known before the decision. Cost may be derived from price with a stated mark-up; it is never invented. When
neither cost nor price can be had, money figures are not computed and the report says so; units and service only.

Cost-based service level (D3 "Product consequence"): per item tau_i = p_short / (p_short + h x cycle) with
p_short = p - c (the margin lost on a unit short), h = hold_rate x c / 52 and cycle = the review period in weeks; a
fixed target can be set instead. With a pool of m past errors the highest level the empirical quantile can express is
(m - 1) / m (any higher tau returns the largest error); the report counts the items whose requested level is above it.

Everything here is deterministic; no AI call.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

VERSION = "value-engine-1"
SEASON = 52
Z80 = 1.2815515655446004                                        # standard normal 0.90 quantile (80 % central range)

from .value_spec import DEFAULTS, REASONS, assumptions, reasons  # noqa: F401  (numpy-free: the engine imports them)


# ------------------------------------------------------------------------------------------------ eligibility
def eligible(Y: np.ndarray, start_ix: int, weeks: int = 104, share: float = 0.80, recent: int = 8) -> np.ndarray:
    """Demand > 0 in >= `share` of the `weeks` weeks before the window and > 0 in at least one of the last `recent`."""
    w = Y[:, start_ix - weeks:start_ix]
    if start_ix - weeks < 0 or w.shape[1] != weeks:
        raise ValueError(f"fewer than {weeks} weeks before the window")
    return ((w > 0).mean(axis=1) >= share) & (w[:, -recent:] > 0).any(axis=1)


# ------------------------------------------------------------------------------------------------ spreadsheet method
def seasonal_index(hist: np.ndarray, weeks_ahead: list[int]) -> np.ndarray:
    """(mean of the same calendar weeks one year earlier) / (mean of the 8 weeks before them one year earlier), limited
    to [0.5, 2.0]; 1.0 where it cannot be computed (too little history or a zero base).
    hist (n, t+1) ends at the decision week t; weeks_ahead = the forecast weeks as offsets 1, 2, ... from t."""
    n, L = hist.shape
    t = L - 1
    lo = t - SEASON - 7                                   # the 8 weeks t-59 .. t-52: "the 8 weeks before them"
    tgt = [t + h - SEASON for h in weeks_ahead]
    if lo < 0 or min(tgt) < 0:
        return np.ones(n)
    base = hist[:, lo:t - SEASON + 1].mean(axis=1)
    top = hist[:, tgt].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = np.where(base > 0, top / base, np.nan)
    return np.where(np.isfinite(idx), np.clip(idx, 0.5, 2.0), 1.0)


def spreadsheet_window(hist: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Forecast of the next W weeks' total = W x mean(last 8) x index(those W weeks), and the 26-week std (ddof 0)."""
    m8 = hist[:, -8:].mean(axis=1)
    sd = hist[:, -26:].std(axis=1)
    return W * m8 * seasonal_index(hist, list(range(1, W + 1))), sd


def spreadsheet_weekly(hist: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-week forecasts h = 1..H (each week its own index, same base) with the 80 % range f -/+ 1.2816 sd26, lower
    bound clipped at 0."""
    m8 = hist[:, -8:].mean(axis=1)
    sd = hist[:, -26:].std(axis=1)
    f = np.stack([m8 * seasonal_index(hist, [h]) for h in range(1, H + 1)], axis=1)
    return f, np.maximum(f - Z80 * sd[:, None], 0.0), f + Z80 * sd[:, None]


# ------------------------------------------------------------------------------------------------ the weekly cycle
def case_round(q: np.ndarray, pack: np.ndarray) -> np.ndarray:
    """Whole units up, then whole cases up; 0 stays 0."""
    q = np.asarray(q, float)
    whole = np.where(q > 0, np.ceil(q - 1e-9), 0.0)
    return np.ceil(whole / pack - 1e-12) * pack


def simulate_weeks(demand: np.ndarray, order_up_to, pack: np.ndarray, lead: int = 1) -> dict:
    """The weekly cycle (module docstring). demand (n, T); order_up_to(t) -> (n,) S known at the end of week t, called
    for t = -1 (start stock) .. T-1. Returns per-week (n, T) arrays: on_hand (end of week), filled, lost, received,
    ordered (placed at the end of t), plus start stock and what is on order at the end."""
    demand = np.asarray(demand, float)
    n, T = demand.shape
    A = int(lead) + 1
    on = case_round(np.maximum(order_up_to(-1), 0.0), pack)
    start = on.copy()
    pipe = np.zeros((n, T + A + 1))
    out = {k: np.zeros((n, T)) for k in ("on_hand", "filled", "lost", "received", "ordered")}
    for t in range(T):
        r = pipe[:, t]
        on = on + r
        f = np.minimum(on, demand[:, t])
        on = on - f
        out["received"][:, t], out["filled"][:, t], out["lost"][:, t], out["on_hand"][:, t] = r, f, demand[:, t] - f, on
        pos = on + pipe[:, t + 1:].sum(axis=1)
        q = case_round(np.maximum(order_up_to(t) - pos, 0.0), pack)
        pipe[:, t + A] += q
        out["ordered"][:, t] = q
    out["start"] = start
    out["on_order_end"] = pipe[:, T:].sum(axis=1)
    return out


def conservation(sim: dict) -> float:
    """start stock + receipts - filled - end stock, summed over items (0 for a correct simulation)."""
    return float(np.abs(sim["start"] + sim["received"].sum(axis=1) - sim["filled"].sum(axis=1) - sim["on_hand"][:, -1]).max())


def costs(sim: dict, demand: np.ndarray, c: np.ndarray, p: np.ndarray, hold_rate: float = 0.25) -> dict:
    """holding = on hand at the end of week t x hold_rate x c_t / 52; lost margin = lost x (p_t - c_t); fill rate
    weighted by price; stock-out week = a week with a lost unit. c, p (n, T), already 'known before t'."""
    hold = sim["on_hand"] * hold_rate * c / 52.0
    lostm = sim["lost"] * (p - c)
    dem = np.asarray(demand, float)
    return {"avg_stock_usd": float((sim["on_hand"] * c).sum(axis=0).mean()), "holding": float(hold.sum()),
            "lost_margin": float(lostm.sum()), "total": float(hold.sum() + lostm.sum()),
            "fill_rate": float((p * sim["filled"]).sum() / (p * dem).sum()),
            "weeks_without_stockout": float((sim["lost"] <= 0).mean()),
            "bottles_demanded": float(dem.sum()), "bottles_lost": float(sim["lost"].sum()),
            "per_item_week_total": hold + lostm}


def unit_measures(sim: dict, demand: np.ndarray) -> dict:
    """The money-free measures (no cost or price): stock in units, lost units, fill rate in units."""
    dem = np.asarray(demand, float)
    return {"avg_stock_units": float(sim["on_hand"].sum(axis=0).mean()), "units_demanded": float(dem.sum()),
            "units_lost": float(sim["lost"].sum()), "fill_rate_units": float(sim["filled"].sum() / dem.sum()) if dem.sum() else math.nan,
            "weeks_without_stockout": float((sim["lost"] <= 0).mean())}


def choose(curve: list[tuple[float, float]], target: float = 0.95):
    """The smallest setting whose fill rate is >= target; None if no setting reaches it."""
    ok = sorted(s for s, f in curve if f >= target - 1e-12)
    return ok[0] if ok else None


def lowest_cost(curve: pd.DataFrame, grids: dict) -> dict:
    """Per method the setting with the lowest total cost; `at_edge` when it is the grid's first or last value."""
    out = {}
    for kind, g in grids.items():
        c = curve[curve.method == kind].sort_values("setting")
        r = c.loc[c.total.idxmin()]
        out[kind] = {"setting": float(r.setting), "total": float(r.total), "avg_stock_usd": float(r.avg_stock_usd),
                     "fill_rate": float(r.fill_rate), "at_edge": bool(r.setting in (min(g), max(g))),
                     "edge": "low" if r.setting == min(g) else "high" if r.setting == max(g) else None}
    return out


def fixed_rule(k: float):
    return lambda hist, W: k * hist[:, -52:].mean(axis=1)


def spreadsheet(z: float):
    def S(hist, W):
        f, sd = spreadsheet_window(hist, W)
        return f + z * sd * math.sqrt(W)
    return S


def policy_levels(rule, Y: np.ndarray, start_ix: int, W: int):
    """order_up_to(t): rule(history through absolute week start_ix + t, W); nothing of week start_ix + t + 1 or later."""
    return lambda t: rule(Y[:, : start_ix + t + 1], W)


def oracle(Y: np.ndarray, start_ix: int, W: int):
    """Perfect-foresight reference: order up to the realised demand of the next W weeks (reads the future)."""
    pad = np.concatenate([Y, np.zeros((Y.shape[0], W + 1))], axis=1)
    return lambda t: pad[:, start_ix + t + 1: start_ix + t + 1 + W].sum(axis=1)


# ------------------------------------------------------------------------------------------------ price, cost, system level
def price_from_revenue(Y: np.ndarray, D: np.ndarray, start: int, T: int, weeks: int = 8) -> np.ndarray:
    """p for week start+t = revenue / quantity of the item over its last `weeks` weeks with sales (quantity > 0) among
    weeks <= start+t-1 (before the decision that precedes week t). NaN if the item has no such week. Shape (n, T)."""
    n = Y.shape[0]
    P = np.full((n, T), np.nan)
    for i in range(n):
        pos = np.flatnonzero(Y[i, : start + T - 1] > 0)
        if not len(pos):
            continue
        cy = np.r_[0.0, np.cumsum(Y[i, pos])]
        cd = np.r_[0.0, np.cumsum(D[i, pos])]
        k = np.searchsorted(pos, np.arange(start, start + T) - 1, side="right")      # positive weeks <= t-1
        lo = np.maximum(k - weeks, 0)
        b = cy[k] - cy[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            P[i] = np.where((k > 0) & (b > 0), (cd[k] - cd[lo]) / b, np.nan)
    return P


def known_before(M: np.ndarray, start: int, T: int) -> np.ndarray:
    """A recorded per-week value (NaN where none) as 'last recorded in a week <= t-1' for weeks start .. start+T-1."""
    F = pd.DataFrame(M.T).ffill().to_numpy().T
    lo = start - 1
    out = np.full((M.shape[0], T), np.nan)
    if lo >= 0:
        out[:] = F[:, lo: lo + T]
    else:
        out[:, 1:] = F[:, : T - 1]
    return out


def pool_quantiles(cum: np.ndarray, err: np.ndarray, taus) -> np.ndarray:
    """Quantile tau (inverted_cdf) of max(cum + e, 0) over the item's available errors e (NaN = not available).
    cum (n,), err (pool, n). No error available: the point forecast itself. Returns (len(taus), n)."""
    smp = np.maximum(cum[None, :] + err, 0.0)
    smp = np.where(np.isfinite(err), smp, np.inf)
    smp.sort(axis=0)
    m = np.isfinite(err).sum(axis=0)
    out = np.empty((len(taus), len(cum)))
    for j, t in enumerate(taus):
        k = np.clip(np.ceil(t * m).astype(int) - 1, 0, None)
        v = np.take_along_axis(smp, np.minimum(k, smp.shape[0] - 1)[None, :], axis=0)[0]
        out[j] = np.where(m > 0, v, np.maximum(cum, 0.0))
    return out


def pool_quantile_per_item(cum: np.ndarray, err: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """pool_quantiles with one level per item (tau (n,)); the same inverted_cdf rule. Returns (n,)."""
    smp = np.maximum(cum[None, :] + err, 0.0)
    smp = np.where(np.isfinite(err), smp, np.inf)
    smp.sort(axis=0)
    m = np.isfinite(err).sum(axis=0)
    k = np.clip(np.ceil(np.asarray(tau, float) * m).astype(int) - 1, 0, None)
    v = np.take_along_axis(smp, np.minimum(k, smp.shape[0] - 1)[None, :], axis=0)[0]
    return np.where(m > 0, v, np.maximum(cum, 0.0))


def window_errors(F: np.ndarray, Y: np.ndarray, W: int) -> np.ndarray:
    """err[i, o] = realised demand of weeks o+1 .. o+W minus the forecast made at origin o for those weeks (NaN where
    the system made no forecast or the window is not observed)."""
    n = Y.shape[0]
    Ypad = np.concatenate([Y, np.zeros((n, W + 1))], axis=1)
    errs = np.full((n, Y.shape[1]), np.nan)
    for o in range(Y.shape[1] - W):
        errs[:, o] = Ypad[:, o + 1: o + 1 + W].sum(axis=1) - F[:, o, :W].sum(axis=1)
    return errs


def system_levels(F: np.ndarray, Y: np.ndarray, start: int, T: int, W: int, taus, pool: int = 52,
                  tau_items: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """S[tau, i, t+1] for decisions t = -1..T-1 (absolute origin a = start + t): point forecast of weeks a+1..a+W plus
    the tau-quantile of the item's own past out-of-sample W-week errors from origins o with o + W <= a (their whole
    window observed by a), the last `pool` such origins. With `tau_items` (n,) one more level is appended: each item
    at its own tau (the cost-based service level)."""
    n = Y.shape[0]
    L = len(taus) + (tau_items is not None)
    S = np.full((L, n, T + 1), np.nan)
    errs = window_errors(F, Y, W)
    pool_n, missing = [], 0
    for t in range(-1, T):
        a = start + t
        cum = F[:, a, :W].sum(axis=1)
        hi = a - W                                          # last origin whose window ended by a
        lo = max(hi - pool + 1, 0)
        e = errs[:, lo: hi + 1].T
        miss = ~np.isfinite(cum)
        missing += int(miss.sum())
        c0 = np.where(miss, 0.0, cum)
        q = pool_quantiles(c0, e, taus) if len(taus) else np.empty((0, n))
        if tau_items is not None:
            q = np.vstack([q, pool_quantile_per_item(c0, e, tau_items)[None, :]])
        q[:, miss] = np.nan
        S[:, :, t + 1] = q
        pool_n.append(int(np.isfinite(e).sum(axis=0).min()) if e.size else 0)
    return S, {"forecast_missing_item_decisions": missing, "min_pool_size": min(pool_n), "first_pool_size": pool_n[0]}


def critical_ratio(p: np.ndarray, c: np.ndarray, hold_rate: float, cycle_weeks: float) -> np.ndarray:
    """tau = p_short / (p_short + h x cycle), p_short = p - c, h = hold_rate x c / 52 per unit and week."""
    short = np.asarray(p, float) - np.asarray(c, float)
    h = hold_rate * np.asarray(c, float) / 52.0 * cycle_weeks
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((short > 0) & (h >= 0) & np.isfinite(short + h), short / (short + h), np.nan)
    return r


def pool_ceiling(m: int | np.ndarray):
    """The highest level the inverted-cdf quantile of m errors can express: (m - 1) / m (higher levels all return the
    largest error)."""
    m = np.asarray(m, float)
    return np.where(m > 0, (m - 1) / np.maximum(m, 1), 0.0)


# ------------------------------------------------------------------------------------------------ product: data
def weekly_axis(first: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(first, last, freq="7D")


class History:
    """A weekly item file as matrices. `frame` columns: item, week (a Monday), quantity, and optionally revenue,
    unit_cost, unit_price, case_size, vendor, category."""

    def __init__(self, frame: pd.DataFrame):
        f = frame.copy()
        f["item"] = f["item"].astype(str)
        f["week"] = pd.to_datetime(f["week"])
        if (f.week.dt.weekday != 0).any():
            raise ValueError("weeks must start on a Monday")
        f = f.sort_values(["item", "week"], kind="mergesort")
        agg = {"quantity": "sum"}
        for col, how in (("revenue", "sum"), ("unit_cost", "last"), ("unit_price", "last"), ("case_size", "first"),
                         ("vendor", "first"), ("category", "first")):
            if col in f:
                agg[col] = how
        g = f.groupby(["item", "week"], sort=True).agg(agg).reset_index()
        self.negative = int((g.quantity < 0).sum())
        g["quantity"] = g.quantity.clip(lower=0.0)
        self.weeks = weekly_axis(g.week.min(), g.week.max())
        self.items = sorted(g["item"].unique())
        ii = pd.Index(self.items).get_indexer(g["item"])
        wi = self.weeks.get_indexer(g.week)
        n, T = len(self.items), len(self.weeks)
        self.Y = np.zeros((n, T))
        self.Y[ii, wi] = g.quantity.to_numpy(float)
        self.R = np.zeros((n, T), bool)
        self.R[ii, wi] = True
        self.columns = sorted(set(agg) - {"quantity"})
        self.D = self.cost_rec = self.price_rec = None
        if "revenue" in g:
            self.D = np.zeros((n, T))
            self.D[ii, wi] = pd.to_numeric(g.revenue, errors="coerce").fillna(0.0).to_numpy(float)
        for col, attr in (("unit_cost", "cost_rec"), ("unit_price", "price_rec")):
            if col in g:
                M = np.full((n, T), np.nan)
                v = pd.to_numeric(g[col], errors="coerce").to_numpy(float)
                ok = np.isfinite(v) & (v > 0)
                M[ii[ok], wi[ok]] = v[ok]
                setattr(self, attr, M)
        first = g.groupby("item", sort=True)
        self.pack = np.ones(n)
        self.has_pack = "case_size" in g
        if self.has_pack:
            p = pd.to_numeric(first.case_size.first(), errors="coerce").reindex(self.items).to_numpy(float)
            self.pack = np.where(np.isfinite(p) & (p >= 1), np.round(p), np.nan)
        self.vendor = (first.vendor.first().reindex(self.items).astype(str).to_numpy() if "vendor" in g else None)
        self.category = (first.category.first().reindex(self.items).fillna("all").astype(str).to_numpy()
                         if "category" in g else np.array(["all"] * n))

    def money(self, start: int, T: int, a: dict) -> dict:
        """Price and cost per item-week known before each decision, and where they come from."""
        P = C = None
        src = {}
        if self.price_rec is not None:
            P, src["price"] = known_before(self.price_rec, start, T), "recorded unit price (last recorded before the decision)"
        elif self.D is not None:
            P = price_from_revenue(self.Y, self.D, start, T, a["price_weeks"])
            src["price"] = f"revenue / quantity over the item's last {a['price_weeks']} weeks with sales before the decision"
        if self.cost_rec is not None:
            C, src["cost"] = known_before(self.cost_rec, start, T), "recorded unit cost (last recorded before the decision)"
        elif P is not None and a.get("cost_markup"):
            C, src["cost"] = P / float(a["cost_markup"]), f"price / {a['cost_markup']} (stated mark-up, an assumption)"
        mode = "full" if (P is not None and C is not None) else "cost_only" if C is not None else "none"
        if mode == "none":
            src["note"] = ("no cost could be read or derived: money figures are not shown" if P is not None else
                           "no cost or price column: money figures are not shown; units and service only")
        elif mode == "cost_only":
            src["note"] = "no price column: lost margin and total cost are not shown"
        return {"P": P, "C": C, "mode": mode, "source": src}


def forecast_tensor(fc: pd.DataFrame, items: list[str], weeks: pd.DatetimeIndex, H: int, col: str = "yhat") -> np.ndarray:
    """F[i, origin week index, h-1] (NaN where no forecast). fc columns: item, origin, horizon, <col>."""
    F = np.full((len(items), len(weeks), H), np.nan)
    if fc is None or not len(fc):
        return F
    ii = pd.Index(items).get_indexer(fc["item"].astype(str))
    oi = weeks.get_indexer(pd.to_datetime(fc["origin"]))
    h = fc["horizon"].to_numpy(int)
    m = (ii >= 0) & (oi >= 0) & (h >= 1) & (h <= H)
    F[ii[m], oi[m], h[m] - 1] = pd.to_numeric(fc[col], errors="coerce").to_numpy(float)[m]
    return F


# ------------------------------------------------------------------------------------------------ product: the report
def _window(h: History, fc_origins: np.ndarray, a: dict, eval_start: str | None, sel_start: str | None,
            eval_end: str | None = None) -> dict:
    """Evaluation window: `window_weeks` weeks ending at the last week whose decision had a forecast (or from
    eval_start); selection window: the `window_weeks` weeks before it (or from sel_start), cut to weeks with forecasts."""
    Wk, n = h.weeks, int(a["window_weeks"])
    has = np.flatnonzero(fc_origins)
    if not len(has):
        raise ValueError("no out-of-sample forecasts: evaluate the forecast first")
    first_dec, last_dec = int(has[0]), int(has[-1])
    if eval_end:                                   # D5.4: a weekly cycle's window runs to its week
        ee = min(Wk.get_loc(pd.Timestamp(eval_end)), last_dec + 1, len(Wk) - 1)
        es = Wk.get_loc(pd.Timestamp(eval_start)) if eval_start else max(ee - n + 1, first_dec + 1)
    elif eval_start:
        es = Wk.get_loc(pd.Timestamp(eval_start))
        ee = min(es + n - 1, last_dec + 1, len(Wk) - 1)
    else:
        ee = min(last_dec + 1, len(Wk) - 1)
        es = max(ee - n + 1, first_dec + 1)
    if sel_start:
        ss = Wk.get_loc(pd.Timestamp(sel_start))
        se = es - 1
    else:
        se = es - 1
        ss = max(se - n + 1, first_dec + 1)
    return {"eval": (es, ee), "select": (ss, se) if se - ss + 1 >= 8 else None}


def _frame(h: History, s: int, e: int, a: dict) -> dict:
    T = e - s + 1
    el = a["eligibility"]
    E = eligible(h.Y, s, int(el["weeks"]), float(el["share"]), int(el["recent"]))
    money = h.money(s, T + 1, a)
    keep = E.copy()
    dropped = {}
    if money["mode"] == "full":
        bad = E & ~(np.isfinite(money["P"][:, :T]).all(axis=1) & np.isfinite(money["C"][:, :T]).all(axis=1))
        dropped["no_price_or_cost"] = int(bad.sum())
        keep &= ~bad
    elif money["mode"] == "cost_only":
        bad = E & ~np.isfinite(money["C"][:, :T]).all(axis=1)
        dropped["no_cost"] = int(bad.sum())
        keep &= ~bad
    if h.has_pack:
        bad = keep & ~np.isfinite(h.pack)
        dropped["no_case_size"] = int(bad.sum())
        keep &= ~bad
    return {"start": s, "end": e, "T": T, "eligible": int(E.sum()), "keep": keep, "dropped": dropped, "money": money,
            "P": money["P"][keep] if money["P"] is not None else None, "C": money["C"][keep] if money["C"] is not None else None}


def _levels(kind, x, Y, s, T, W, S=None, row=None):
    if kind == "fixed":
        f = policy_levels(fixed_rule(x), Y, s, W)
    elif kind == "spreadsheet":
        f = policy_levels(spreadsheet(x), Y, s, W)
    elif kind == "oracle":
        f = oracle(Y, s, W)
    else:
        M = S[row]
        f = lambda t: M[:, t + 1]
    return lambda t: np.nan_to_num(f(t), nan=0.0)      # no forecast for an item at a decision: no order (counted)


def _measure(sim, dem, fr, a):
    out = unit_measures(sim, dem)
    if fr["money"]["mode"] == "full":
        c = costs(sim, dem, fr["C"][:, :fr["T"]], fr["P"][:, :fr["T"]], float(a["hold_rate"]))
        out.update({k: v for k, v in c.items() if k not in ("per_item_week_total", "bottles_demanded", "bottles_lost")})
        out["lost_units"] = c["bottles_lost"]
    elif fr["money"]["mode"] == "cost_only":
        C = fr["C"][:, :fr["T"]]
        out["avg_stock_usd"] = float((sim["on_hand"] * C).sum(axis=0).mean())
        out["holding"] = float((sim["on_hand"] * float(a["hold_rate"]) * C / 52.0).sum())
    out["fill_rate_used"] = out.get("fill_rate", out["fill_rate_units"])
    return out


def _tau_items(fr: dict, a: dict, n: int) -> tuple[np.ndarray, dict]:
    """The system's service level per item for this window (cost-based or one fixed level)."""
    sv = a["service"]
    if sv["mode"] == "fixed_level" or (sv["mode"] == "cost_based" and fr["money"]["mode"] != "full"):
        lvl = float(sv.get("fixed_level") or sv.get("target_fill") or 0.95)
        return np.full(n, lvl), {"mode": "fixed_level", "level": lvl,
                                 "why": "set by the user" if sv["mode"] == "fixed_level" else
                                 "cost-based service needs cost and price; one fixed level is used instead"}
    P, C = fr["P"][:, 0], fr["C"][:, 0]
    tau = critical_ratio(P, C, float(a["hold_rate"]), float(a["review_weeks"]))
    tau = np.where(np.isfinite(tau), tau, float(sv.get("target_fill") or 0.95))
    return tau, {"mode": "cost_based", "rule": "tau = (p - c) / ((p - c) + hold_rate x c / 52 x review weeks), per item",
                 "median": float(np.median(tau)) if n else None, "min": float(tau.min()) if n else None,
                 "max": float(tau.max()) if n else None}


def run_window(h: History, F: np.ndarray, fr: dict, a: dict, grids: dict, tau_items: np.ndarray | None = None,
               inactive: np.ndarray | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """Every (method, setting) of `grids` on one window, plus the cost-based system when tau_items is given.
    `inactive` [item, week] (D6.2, guards on): the system orders nothing for an item at a decision where it is inactive."""
    W, lead = int(a["lead_weeks"]) + 1, int(a["lead_weeks"])
    k, s, T = fr["keep"], fr["start"], fr["T"]
    Y = h.Y[k]
    dem = Y[:, s: s + T]
    taus = list(grids.get("system", []))
    S, info = system_levels(F[k], Y, s, T, W, taus, int(a["pool"]), tau_items)
    if inactive is not None:
        Z = inactive[k][:, s - 1: s + T]                     # S[..., t + 1] is the decision at week s + t, t = -1 .. T-1
        S[:, Z] = np.where(np.isfinite(S[:, Z]), 0.0, S[:, Z])
        info["inactive_item_decisions_no_order"] = int(Z[:, 1:].sum())
    rows, sims = [], {}
    pack = h.pack[k]
    for kind, values in list(grids.items()) + ([("system_cost", ["per item"])] if tau_items is not None else []):
        for j, x in enumerate(values):
            row = j if kind == "system" else len(taus) if kind == "system_cost" else None
            sim = simulate_weeks(dem, _levels("system" if kind == "system_cost" else kind, x, Y, s, T, W, S, row), pack, lead)
            if conservation(sim) > 1e-6:
                raise RuntimeError(f"stock conservation broken: {kind} {x}")
            rows.append({"method": kind, "setting": x, **_measure(sim, dem, fr, a)})
            sims[(kind, x)] = sim
    return pd.DataFrame(rows), sims, info


def accuracy(h: History, F: np.ndarray, LO: np.ndarray, HI: np.ndarray, fr: dict) -> list[dict]:
    """WAPE, MASE, bias and 80 % range coverage of the system and the spreadsheet forecast, 1 and 2 weeks ahead,
    targets = the window's weeks. MASE scale per item = mean |lag-1 difference| before the window."""
    k, s, T = fr["keep"], fr["start"], fr["T"]
    Y = h.Y[k]
    scale = np.abs(np.diff(Y[:, :s], axis=1)).mean(axis=1)
    rows = []
    for hz in (1, 2):
        tg = np.arange(s, s + T)
        y = Y[:, tg]
        fs = F[k][:, tg - hz, hz - 1]
        lo, hi = LO[k][:, tg - hz, hz - 1], HI[k][:, tg - hz, hz - 1]
        sw = [spreadsheet_weekly(Y[:, : o + 1], hz) for o in tg - hz]
        sp = np.stack([x[0][:, hz - 1] for x in sw], axis=1)
        slo = np.stack([x[1][:, hz - 1] for x in sw], axis=1)
        shi = np.stack([x[2][:, hz - 1] for x in sw], axis=1)
        for name, f, l, u in (("system", fs, lo, hi), ("spreadsheet", sp, slo, shi)):
            m = np.isfinite(f)
            ok = m & (scale[:, None] > 0)
            r = np.isfinite(l) & np.isfinite(u) & m
            tot = y[m].sum()
            rows.append({"method": name, "horizon": hz, "points": int(m.sum()), "points_missing": int((~m).sum()),
                         "wape": float(np.abs(f - y)[m].sum() / tot) if tot else None,
                         "mase": float((np.abs(f - y) / np.where(scale > 0, scale, np.nan)[:, None])[ok].mean()) if ok.any() else None,
                         "bias_rel": float((f - y)[m].sum() / tot) if tot else None,
                         "coverage_80": float(((y >= l) & (y <= u))[r].mean()) if r.any() else None,
                         "coverage_points": int(r.sum())})
    return rows


def cycle_log(h: History, F: np.ndarray, LO: np.ndarray, HI: np.ndarray, fr: dict, sim: dict,
              guard: tuple[np.ndarray, np.ndarray] | None = None) -> list[dict]:
    """One row per weekly cycle of the window (the system at its setting): weeks read, monitor checks and alerts,
    items re-forecast, proposals made. Checks: missing week (no rows for the window's items), level shift
    (monitoring.drift_signal on the category totals, or the total when the file has no category), coverage of the
    80 % range over the last 13 weeks outside 0.65 to 0.92. D5.2 adds the calibrated level-shift check
    (level_shift.py) beside the old one: its own columns and `alerts_calibrated`; `alerts` keeps the old check."""
    from .monitoring import drift_signal
    from . import level_shift
    k, s, T = fr["keep"], fr["start"], fr["T"]
    Y, R, Fk, L, U, cat = h.Y[k], h.R[k], F[k], LO[k], HI[k], h.category[k]
    cats = sorted(set(cat))
    C = fr["C"]
    cal = level_shift.check(Y, cat, s, s + T - 1)          # D5.2: the calibrated check, beside the old one
    rows = []
    for t in range(T):
        a = s + t
        lvl = 0
        tg = np.arange(max(a - 12, 1), a + 1)
        per = [str(h.weeks[w].date()) for w in tg]
        for cg in cats:
            m = cat == cg
            fr_ = pd.DataFrame({"period": per, "forecast": np.nansum(Fk[m][:, tg - 1, 0], axis=0), "actual": Y[m][:, tg].sum(axis=0)})
            lvl += drift_signal(fr_)["status"] == "review rising error"
        tg = np.arange(max(a - 12, 1), a + 1)
        y, lo, hi = Y[:, tg], L[:, tg - 1, 0], U[:, tg - 1, 0]
        r = np.isfinite(lo) & np.isfinite(hi)
        cov = float(((y >= lo) & (y <= hi))[r].mean()) if r.any() else math.nan
        q = sim["ordered"][:, t]
        cov_bad = not (np.isfinite(cov) and 0.65 <= cov <= 0.92)
        rows.append({"cycle_week": str(h.weeks[a].date()), "weeks_read": a + 1,
                     "check_missing_week": bool(R[:, a].sum() == 0), "rows_this_week": int(R[:, a].sum()),
                     "level_shift_groups_flagged": int(lvl), "groups_checked": len(cats),
                     "coverage_80_last_13_weeks": None if not np.isfinite(cov) else round(cov, 4),
                     "check_coverage_outside_band": bool(cov_bad),
                     "level_shift_calibrated_groups_flagged": cal["flagged_per_week"][t],
                     "level_shift_calibrated_groups": cal["groups_per_week"][t],
                     "alerts": int(R[:, a].sum() == 0) + int(lvl > 0) + int(cov_bad),
                     "alerts_calibrated": int(R[:, a].sum() == 0) + int(cal["flagged_per_week"][t] > 0) + int(cov_bad),
                     "items_reforecast": int(np.isfinite(Fk[:, a, :2]).all(axis=1).sum()), "items": int(len(Y)),
                     "proposals": int((q > 0).sum()), "proposal_units": float(q.sum()),
                     "proposal_value": float((q * C[:, t + 1]).sum()) if C is not None else None})
        if guard is not None:                                 # D6.2 / D6.3: items inactive / forecasts flagged at this week
            rows[-1]["inactive_items"] = int(guard[0][k][:, a].sum())
            rows[-1]["flagged_forecasts"] = int(guard[1][k][:, a].sum())
    return rows


def _fmt(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}"


def proposals(h: History, F: np.ndarray, issued: np.ndarray | None, fr: dict, a: dict, sim: dict, tau: np.ndarray,
              unit: str, stock: dict | None = None, guard: dict | None = None) -> tuple[list[dict], dict]:
    """Order proposals for the week after the last data week, per item of the window: quantity in whole cases, a
    one-sentence reason built from the numbers, the risk (chance and money of a shortfall, money held) and the money.
    Forecast: the issued forecast for the W weeks after the last data week (`issued` (n, W)); its range comes from the
    item's own past W-week errors (the same pool as the order level). Position: the stock file's on-hand when given
    (`stock`: item -> on hand), else the simulated end position of the system in the window (labelled simulated)."""
    W, k = int(a["lead_weeks"]) + 1, fr["keep"]
    ids = [h.items[i] for i in np.flatnonzero(k)]
    Y = h.Y[k]
    T_all = Y.shape[1]
    last = T_all - 1
    errs = window_errors(F[k], Y, W)
    hi_o = last - W
    e = errs[:, max(hi_o - int(a["pool"]) + 1, 0): hi_o + 1].T             # (pool, n)
    m = np.isfinite(e).sum(axis=0)
    cum = issued.sum(axis=1) if issued is not None else np.full(len(ids), np.nan)
    has_fc = np.isfinite(cum)
    c0 = np.where(has_fc, cum, 0.0)
    ceiling = pool_ceiling(m)
    eff = np.minimum(tau, ceiling)
    S = pool_quantile_per_item(c0, e, tau)
    r10 = pool_quantiles(c0, e, [0.10, 0.90])
    samples = np.maximum(c0[None, :] + e, 0.0)                              # possible W-week demands (NaN = none)
    if stock:
        pos = np.array([float(stock.get(i, np.nan)) for i in ids])
        pos_src = "stock file (on hand); open orders not in the file are not counted"
    else:
        # the position before the window's own decision at its last week: the proposal IS that week's order (D5.4: a
        # cycle's window ends at the week it decides on; counting the simulated order of that week too gave 0 proposals)
        pos = sim["on_hand"][:, -1] + sim["on_order_end"] - sim["ordered"][:, -1]
        pos_src = "simulated: the system's own stock and open orders at the end of the window (no stock file)"
    pack = h.pack[k]
    q = np.where(has_fc & np.isfinite(pos), case_round(np.maximum(S - np.nan_to_num(pos), 0.0), pack), 0.0)
    after = np.nan_to_num(pos) + q
    C = fr["C"][:, -1] if fr["C"] is not None else None
    P = fr["P"][:, -1] if fr["P"] is not None else None
    out, inactive_rows = [], []
    for j, item in enumerate(ids):
        if not has_fc[j]:
            continue
        if guard is not None and guard["inactive"][j]:        # D6.2: no proposal; listed with the last week of sales
            inactive_rows.append({"item": item, "last_sale_week": guard["last_sale"][j],
                                  "model_forecast": round(float(guard["model"][j]), 3)})
            continue
        sm = samples[:, j][np.isfinite(samples[:, j])]
        short = float((sm > after[j]).mean()) if len(sm) else None
        exp_short = float(np.maximum(sm - after[j], 0).mean()) if len(sm) else None
        exp_left = float(np.maximum(after[j] - sm, 0).mean()) if len(sm) else None
        cases = int(round(q[j] / pack[j])) if q[j] > 0 else 0
        cap = tau[j] > ceiling[j] + 1e-12
        level_txt = (f"{tau[j]:.1%} cost-based service level" if a["service"]["mode"] == "cost_based" and P is not None
                     else f"{tau[j]:.1%} service level")
        if cap:
            level_txt += f" (above the {ceiling[j]:.1%} that {int(m[j])} past errors can express)"
        reason = (f"Covers the next {W} weeks: forecast {_fmt(cum[j])} {unit} (80 % range {_fmt(r10[0, j])} to {_fmt(r10[1, j])}); "
                  f"stock and open orders {_fmt(pos[j])}; ordering up to {_fmt(S[j])} for a {level_txt}.")
        if q[j] <= 0:
            reason = (f"No order: stock and open orders {_fmt(pos[j])} already cover the next {W} weeks "
                      f"(forecast {_fmt(cum[j])} {unit}, order-up-to level {_fmt(S[j])}).")
        flagged = guard is not None and bool(guard["flagged"][j])
        if flagged:                                           # D6.3: the proposal says so
            reason = (f"Plausibility check: the model's forecast {_fmt(guard['model'][j])} {unit} was above "
                      f"{guard['factor']:g} x the item's largest recorded demand over as many weeks, so the seasonal-naive value is used. ") + reason
        row = {"item": item, "vendor": None if h.vendor is None else str(h.vendor[k][j]), "case_size": int(pack[j]),
               "quantity": float(q[j]), "cases": cases, "order_up_to": round(float(S[j]), 3),
               "position": round(float(pos[j]), 3), "forecast": round(float(cum[j]), 3),
               "range_80": [round(float(r10[0, j]), 3), round(float(r10[1, j]), 3)],
               "service_level": round(float(tau[j]), 4), "service_level_effective": round(float(eff[j]), 4),
               "pool_errors": int(m[j]), "level_above_pool": bool(cap),
               "risk": {"chance_short": None if short is None else round(short, 4),
                        "expected_short_units": None if exp_short is None else round(exp_short, 3),
                        "expected_short_money": None if (exp_short is None or P is None or C is None) else round(exp_short * (P[j] - C[j]), 2),
                        "expected_money_held": None if (exp_left is None or C is None) else round(exp_left * C[j], 2)},
               "money": {"order_value": None if C is None else round(float(q[j] * C[j]), 2),
                         "unit_cost": None if C is None else round(float(C[j]), 4),
                         "unit_price": None if P is None else round(float(P[j]), 4)},
               "reason": reason}
        if guard is not None:
            row["guard"] = "plausibility" if flagged else ""
            if flagged:
                row["model_forecast"] = round(float(guard["model"][j]), 3)
        out.append(row)
    info = {"order_week": str((h.weeks[last] + pd.Timedelta(days=7)).date()), "decided_after_week": str(h.weeks[last].date()),
            "position_source": pos_src, "items_without_forecast": int((~has_fc).sum()),
            "items_above_pool_ceiling": int(sum(r["level_above_pool"] for r in out)),
            "proposals": int(sum(r["quantity"] > 0 for r in out)),
            "units": float(sum(r["quantity"] for r in out)),
            "value": None if C is None else round(float(sum(r["money"]["order_value"] or 0 for r in out)), 2)}
    if guard is not None:
        info.update({"inactive_items": len(inactive_rows), "inactive": inactive_rows,
                     "flagged_forecasts": int(sum(r.get("guard") == "plausibility" for r in out))})
    return out, info


def _round(obj):
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else round(obj, 6)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return _round(float(obj))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def report(hist: History, fc: pd.DataFrame, issued: pd.DataFrame | None, given: dict | None = None,
           eval_start: str | None = None, select_start: str | None = None, unit: str = "units",
           stock: dict | None = None, eval_end: str | None = None, guards: dict | None = None) -> dict:
    """The value report for one project. `fc`: out-of-sample forecasts (item, origin, horizon, yhat, lo_80, hi_80) of
    the chosen model; `issued`: the forward forecast (item, origin, horizon, yhat). `guards` (D6.2 / D6.3, product
    setting; None = off, the report as before): inactive items and the plausibility check on the system's forecasts.
    Returns a JSON-ready dict."""
    a = assumptions(given)
    W = int(a["lead_weeks"]) + 1
    H = max(W, 2)
    gstat = None
    if guards:
        from . import guards as G
        fc, g_fc = G.apply(fc, hist.Y, hist.items, hist.weeks, guards, tuple(c for c in ("lo_80", "hi_80") if c in fc))
        MF = forecast_tensor(fc, hist.items, hist.weeks, W, "model_forecast")
        gstat = G.status(fc, hist.items, hist.weeks)
        if issued is not None and len(issued):
            issued, _ = G.apply(issued, hist.Y, hist.items, hist.weeks, guards)
    F = forecast_tensor(fc, hist.items, hist.weeks, H)
    LO = forecast_tensor(fc, hist.items, hist.weeks, 2, "lo_80") if "lo_80" in fc else np.full_like(F[:, :, :2], np.nan)
    HI = forecast_tensor(fc, hist.items, hist.weeks, 2, "hi_80") if "hi_80" in fc else np.full_like(F[:, :, :2], np.nan)
    has = np.isfinite(F[:, :, :W]).all(axis=2).any(axis=0)
    win = _window(hist, has, a, eval_start, select_start, eval_end)
    grids = {k: list(v) for k, v in a["grids"].items()}
    notes = []
    # ---- selection window: one setting per method
    chosen, sel_curve, sel = {}, None, None
    if win["select"]:
        sel = _frame(hist, *win["select"], a)
        sel_curve, _, sel_info = run_window(hist, F, sel, a, grids, inactive=None if gstat is None else gstat[0])
        mode = a["service"]["mode"]
        money_full = sel["money"]["mode"] == "full"
        for kind in grids:
            c = sel_curve[sel_curve.method == kind]
            if mode == "target_fill" or not money_full:
                v = choose([(r.setting, r.fill_rate_used) for r in c.itertuples()], float(a["service"]["target_fill"]))
                chosen[kind] = {"setting": v, "rule": f"smallest setting with fill rate >= {a['service']['target_fill']} in the selection window"}
            else:
                lc = lowest_cost(c.rename(columns={}), {kind: grids[kind]})[kind]
                chosen[kind] = {"setting": lc["setting"], "rule": "lowest total cost in the selection window", "at_edge": lc["at_edge"]}
        if any(v["setting"] is None for v in chosen.values()):
            notes.append("a method reached no setting with the target fill rate in the selection window; its highest setting is used")
            for kind, v in chosen.items():
                if v["setting"] is None:
                    v["setting"] = max(grids[kind])
    else:
        notes.append("fewer than 8 weeks with forecasts before the evaluation window: settings are not chosen on an earlier "
                     "window; each method uses the middle of its grid")
        for kind in grids:
            chosen[kind] = {"setting": grids[kind][len(grids[kind]) // 2], "rule": "no selection window (too few forecast weeks)"}
    # ---- evaluation window
    ev = _frame(hist, *win["eval"], a)
    n_ev = int(ev["keep"].sum())
    if a["service"]["mode"] == "target_fill":
        lvl = float(chosen["system"]["setting"])
        tau, tau_info = np.full(n_ev, lvl), {"mode": "target_fill", "level": lvl, "rule": chosen["system"]["rule"]}
    else:
        tau, tau_info = _tau_items(ev, a, n_ev)
    use_cost_system = a["service"]["mode"] in ("cost_based", "fixed_level")
    curve, sims, sys_info = run_window(hist, F, ev, a, {**grids, "oracle": [0]}, tau if use_cost_system else None,
                                       inactive=None if gstat is None else gstat[0])
    sys_key = ("system_cost", "per item") if use_cost_system else ("system", chosen["system"]["setting"])
    at = {"system": sys_key, "spreadsheet": ("spreadsheet", chosen["spreadsheet"]["setting"]),
          "fixed": ("fixed", chosen["fixed"]["setting"]), "oracle": ("oracle", 0)}
    results = {}
    for name, (kind, x) in at.items():
        r = curve[(curve.method == kind) & curve.setting.map(lambda v: v == x)].iloc[0].to_dict()
        results[name] = {"setting": x, **{kk: v for kk, v in r.items() if kk not in ("method", "setting")}}
    # pool ceiling (the known limit): items whose requested level is above what their pool can express
    errs = window_errors(F[ev["keep"]], hist.Y[ev["keep"]], W)
    s0 = ev["start"] - 1
    pool_now = np.isfinite(errs[:, max(s0 - W - int(a["pool"]) + 1, 0): s0 - W + 1]).sum(axis=1)
    above = int((tau > pool_ceiling(pool_now) + 1e-12).sum())
    tau_info.update({"pool": int(a["pool"]), "highest_expressible_level_with_full_pool": round((int(a["pool"]) - 1) / int(a["pool"]), 6),
                     "items_requested_above_pool_ceiling": above, "items": n_ev,
                     "note": (f"{above} of {n_ev} items ask for a level above what their pool of past errors can express "
                              f"(at most (m - 1)/m with m errors; {int(a['pool'])} errors give {(int(a['pool']) - 1) / int(a['pool']):.4f}); "
                              "those items are ordered at the largest past error. A longer pool raises the ceiling.") if above else None})
    acc = accuracy(hist, F, LO, HI, ev)
    sim_sys = sims[sys_key]
    log = cycle_log(hist, F, LO, HI, ev, sim_sys, gstat)
    from . import level_shift
    k_ev = ev["keep"]
    ls_info = level_shift.describe(level_shift.check(hist.Y[k_ev], hist.category[k_ev], ev["start"], ev["end"]),
                                   lambda i: str(hist.weeks[i].date()))
    iss, gl, g_last = None, None, None
    if issued is not None and len(issued):
        Fi = forecast_tensor(issued, hist.items, hist.weeks, W)
        iss = Fi[ev["keep"], len(hist.weeks) - 1, :W]
        if guards:
            ia, fl = G.status(issued, hist.items, hist.weeks)
            last = len(hist.weeks) - 1
            mfi = forecast_tensor(issued, hist.items, hist.weeks, W, "model_forecast")[ev["keep"], last, :W].sum(axis=1)
            ls = issued.drop_duplicates("item").set_index("item").last_sale_week.to_dict()
            ids = [hist.items[i] for i in np.flatnonzero(ev["keep"])]
            g_last = (int(ia[ev["keep"], last].sum()), int(fl[ev["keep"], last].sum()))
            gl = {"inactive": ia[ev["keep"], last], "flagged": fl[ev["keep"], last], "model": mfi,
                  "last_sale": [ls.get(i) for i in ids], "factor": float(guards["plausibility_factor"])}
    props, pinfo = ([], {"note": "no issued forecast yet: issue a forecast to get order proposals"})
    if iss is not None:
        props, pinfo = proposals(hist, F, iss, ev, a, sim_sys, tau, unit, stock, gl)
    money = ev["money"]
    W0 = lambda i: str(hist.weeks[i].date())
    doc = {
        "version": VERSION, "unit": unit, "currency_note": "money in the file's own currency (no conversion)",
        "assumptions": {**{k: a[k] for k in ("lead_weeks", "review_weeks", "hold_rate", "price_weeks", "cost_markup", "pool",
                                             "eligibility", "service", "window_weeks")},
                        "order_covers_weeks": W, "orders": "whole cases" if hist.has_pack else "whole units (no case-size column)",
                        "lost_demand": "unfilled demand is lost (not back-ordered)", "holding": "hold_rate x unit cost / 52 per unit and week",
                        "lost_unit_cost": "unit price - unit cost", "fixed_order_cost": "none"},
        "money": {"mode": money["mode"], "source": money["source"]},
        "data": {"items": len(hist.items), "weeks": len(hist.weeks), "first_week": W0(0), "last_week": W0(len(hist.weeks) - 1),
                 "columns": hist.columns, "negative_item_weeks_set_to_zero": hist.negative},
        "windows": {"evaluation": {"from": W0(ev["start"]), "to": W0(ev["end"]), "weeks": ev["T"], "eligible": ev["eligible"],
                                   "items": n_ev, "dropped": ev["dropped"],
                                   "share_of_quantity": float(hist.Y[ev["keep"]][:, ev["start"]: ev["end"] + 1].sum() /
                                                              max(hist.Y[:, ev["start"]: ev["end"] + 1].sum(), 1e-12))},
                    "selection": None if sel is None else {"from": W0(sel["start"]), "to": W0(sel["end"]), "weeks": sel["T"],
                                                           "eligible": sel["eligible"], "items": int(sel["keep"].sum()), "dropped": sel["dropped"]}},
        "chosen": chosen, "service": tau_info, "results": results,
        "curve": curve.drop(columns=[c for c in ("bottles_demanded",) if c in curve]).to_dict("records"),
        "selection_curve": None if sel_curve is None else sel_curve.to_dict("records"),
        "accuracy": acc, "cycle_log": log, "level_shift_calibrated": ls_info,
        "cycle_summary": {"cycles": len(log), "alerts": int(sum(r["alerts"] for r in log)),
                          "missing_week_alerts": int(sum(r["check_missing_week"] for r in log)),
                          "cycles_with_level_shift": int(sum(r["level_shift_groups_flagged"] > 0 for r in log)),
                          "level_shift_check": "old: monitoring.drift_signal, fixed thresholds (kept for comparison)",
                          "alerts_calibrated": int(sum(r["alerts_calibrated"] for r in log)),
                          "cycles_with_level_shift_calibrated": int(sum(r["level_shift_calibrated_groups_flagged"] > 0 for r in log)),
                          "level_shift_calibrated_group_weeks": int(sum(r["level_shift_calibrated_groups_flagged"] for r in log)),
                          "cycles_with_coverage_outside_band": int(sum(r["check_coverage_outside_band"] for r in log)),
                          "median_items_reforecast": float(np.median([r["items_reforecast"] for r in log])) if log else None,
                          "mean_proposals": float(np.mean([r["proposals"] for r in log])) if log else None},
        "system_levels": sys_info, "proposals": props, "proposals_info": pinfo, "notes": notes,
        **({"guards": _guard_summary(guards, gstat, MF, ev, sel, W, hist, g_fc, g_last)} if guards else {}),
        "evidence": "simulated on the file's own demand with the stated assumptions; money is computed from the stated "
                    "cost and price, not from the company's books; demand that was never recorded is not seen",
    }
    return _round(doc)


def _guard_summary(g: dict, gstat, MF: np.ndarray, ev: dict, sel: dict | None, W: int, hist: History, info: dict,
                   last_counts: tuple[int, int] | None) -> dict:
    """D6.2 / D6.3 in the report: the rules, and per window the item-decisions that were inactive (with how many of
    them the model had forecast above zero, and how much) and the forecasts flagged by the plausibility check."""
    ina, flg = gstat

    def window(fr):
        k, s, e = fr["keep"], fr["start"], fr["end"]
        a = np.arange(s, e + 1)                               # the window's decisions: week s + t orders on its own forecast
        I, Fl, M = ina[k][:, a], flg[k][:, a], MF[k][:, a, :W].sum(axis=2)
        return {"from": str(hist.weeks[s].date()), "to": str(hist.weeks[e].date()), "item_decisions": int(I.size),
                "inactive_item_decisions": int(I.sum()), "inactive_items": int(I.any(axis=1).sum()),
                "inactive_item_decisions_model_forecast_above_0": int((I & (np.nan_to_num(M) > 0)).sum()),
                "inactive_model_forecast_units": round(float(np.nan_to_num(M)[I].sum()), 3),
                "flagged_item_decisions": int(Fl.sum()), "flagged_items": int(Fl.any(axis=1).sum())}
    last = len(hist.weeks) - 1
    return {"settings": g, "rule": {"inactive": f"no sales in the {g['inactive_weeks']} weeks up to and including the origin week: "
                                                "no forecast above zero, no order, listed with its last week of sales",
                                    "plausibility": f"forecast summed over horizons 1..k above {g['plausibility_factor']:g} x the "
                                                    "item's largest recorded k-week sum up to the origin: flagged, replaced by the "
                                                    "seasonal-naive value",
                                    "applies_to": "the system's forecasts only; the spreadsheet and the fixed rule are unchanged"},
            "evaluation": window(ev), "selection": None if sel is None else window(sel),
            # the last week: the issued forecast the proposals come from (else the out-of-sample forecasts there)
            "last_week": {"week": str(hist.weeks[last].date()),
                          "inactive_items": last_counts[0] if last_counts else int(ina[ev["keep"], last].sum()),
                          "flagged_forecasts": last_counts[1] if last_counts else int(flg[ev["keep"], last].sum())},
            "forecast_rows": {k: info[k] for k in ("rows", "rows_inactive", "rows_flagged", "inactive_rows_model_forecast_above_0")},
            "flagged_examples": info.get("flagged", [])[:20]}


# ------------------------------------------------------------------------------------------------ CSV
def proposals_csv(doc: dict) -> str:
    import csv
    import io
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow(["item", "vendor", "case_size", "quantity", "cases", "order_up_to", "position", "forecast", "range_80_lo",
                "range_80_hi", "service_level", "chance_short", "expected_short_money", "expected_money_held", "order_value", "reason"])
    for r in doc.get("proposals") or []:
        rk, mo = r["risk"], r["money"]
        w.writerow([r["item"], r["vendor"] or "", r["case_size"], r["quantity"], r["cases"], r["order_up_to"], r["position"],
                    r["forecast"], r["range_80"][0], r["range_80"][1], r["service_level"], rk["chance_short"],
                    rk["expected_short_money"], rk["expected_money_held"], mo["order_value"], r["reason"]])
    return s.getvalue()


def summary_csv(doc: dict) -> str:
    import csv
    import io
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    ev = doc["windows"]["evaluation"]
    w.writerow(["window", "method", "setting", "avg_stock_money", "holding", "lost_margin", "total_cost", "fill_rate",
                "avg_stock_units", "units_lost", "weeks_without_stockout", "measured_or_assumed"])
    for name, r in (doc.get("results") or {}).items():
        w.writerow([f"{ev['from']}..{ev['to']}", name, r.get("setting"), r.get("avg_stock_usd"), r.get("holding"), r.get("lost_margin"),
                    r.get("total"), r.get("fill_rate_used"), r.get("avg_stock_units"), r.get("units_lost"), r.get("weeks_without_stockout"),
                    "simulated on the file's demand; money from stated cost and price" if doc["money"]["mode"] != "none" else "simulated; no money"])
    return s.getvalue()

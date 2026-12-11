"""Deterministic periodic-review multi-item inventory simulator for RQ3 (package P3a).

Everything here is a STATED SIMULATION INPUT, not data: costs, lead times, pack sizes, budgets, storage and the
starting stock. The demand path is the real historical series; the simulator itself draws no random numbers.

Time. Periods are integer indices 0..T-1 (one day for M5). Within period t, in this order (tested):
  1. receive   pipeline quantities due at t are added to on-hand (backlog mode: backlog is served first, in step 3)
  2. observe   demand d_t is revealed
  3. fill      filled = min(on_hand, d_t + backlog); the rest is lost (lost-sales mode) or carried as backlog
  4. cost      holding  = h * on_hand at the end of t
               shortage = p * units short IN t (lost-sales: lost units; backlog: backlog carried out of t)
  5. decide    only when t is a review period (t % review_period == 0): policy.decide(state, info_at(t))
  6. order     constrained, rounded orders enter the pipeline due at t + lead_time (expedited: t + expedite_lead_time);
               ordering cost K per order line > 0, expedite premium per expedited unit
An order placed at the end of t arrives at the START of t + L, before that period's demand, so it must cover the
demand of t+1 .. t+L+R-1: the protection window has W = L + R - 1 periods (`window`).

Shared constraints (budget per review, storage) are allocated across items by ONE stated rule (`allocate`): if the
requested total exceeds the limit, every item's request is scaled by the same factor, floored to its pack size, and
dropped to 0 if below the minimum order; items are processed in index order (deterministic). Storage is enforced on
the GROSS position: sum_i (on_hand_i + pipeline_i + order_i) <= capacity. Demand only removes stock, so on-hand can
never exceed capacity later; the simulator still counts any period where it does (`violations`).

Units: quantities in units of the item; money in an abstract currency (holding cost 1 per unit-period by default).
The interfaces are per-resource arrays so a capacity resource (package P3b) can be added as another constraint in
`allocate` without changing the state or cost accounting.

Capacity (package P3b). An optional SHARED receiving/processing capacity of C units per period (`receive_capacity`)
with optional overtime of at most O units per period (`overtime_capacity`, a HARD cap) at `overtime_cost` per unit.
In step 1 every arrival (regular and expedited) first lands on the dock; the dock holds it together with units
deferred from earlier periods. Stated rule, per period: process min(waiting, C + O) units, the first C as regular
capacity and the rest as overtime; split the processed units across items pro rata to their waiting units (floor),
then hand any remainder out one unit at a time in item-index order (deterministic); unprocessed units stay deferred
to the next period. Only processed units are on hand and can be sold. Deferred units count in the inventory
position and the storage gross position (owned, not yet usable), so policies see them through the same `State`
interface and nothing else. "Shortage caused by capacity" in period t for item i = min(units short in t, units of
i still deferred when t's demand was filled): the shortage the deferred units would have covered.
Overtime cost per item = overtime_cost x overtime units x the item's share of the period's processed units.
Deferred units are owned stock: they pay the same holding cost per unit-period as shelf stock, booked as the separate
cost line `dock_holding` (P3b fix: in 73928c7 they paid nothing, so a binding dock acted as free storage and LOWERED
total cost).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from decimal import Decimal

import numpy as np

from ..planning import _round_up


@dataclass(frozen=True)
class Params:
    holding_cost: float = 1.0          # money per unit on hand at the end of a period
    shortage_cost: float = 5.0         # money per unit short (lost unit, or backlogged unit per period)
    order_cost: float = 0.0            # money per order line placed (quantity > 0)
    expedite_premium: float = 0.0      # extra money per expedited unit
    expedite_lead_time: int | None = None   # None = expediting not available
    lead_time: int = 7                 # periods from order to arrival (>= 1)
    review_period: int = 7             # periods between decisions
    min_order: int | tuple = 0         # units; an order below it is raised to it (in whole packs); P3b: or per item
    pack_size: int | tuple = 1         # units per pack; orders are whole packs; P3b: or one value per item
    budget_per_review: float | None = None   # money per review across all items (unit_cost * units)
    unit_cost: float = 1.0             # money per unit, used only for the budget
    storage_capacity: float | None = None    # units, gross position across all items
    target_service: float | None = None      # target cycle service level (reported against, not enforced)
    backlog: bool = False              # False = lost sales
    receive_capacity: float | None = None    # P3b: units per period the dock can process, shared by all items
    overtime_capacity: float = 0.0     # P3b: extra units per period above receive_capacity (hard cap)
    overtime_cost: float = 0.0         # P3b: money per overtime unit

    def __post_init__(self):
        if self.lead_time < 1 or self.review_period < 1:
            raise ValueError("lead_time and review_period must be >= 1")
        if self.expedite_lead_time is not None and not 1 <= self.expedite_lead_time <= self.lead_time:
            raise ValueError("expedite_lead_time must be in 1..lead_time")
        if self.receive_capacity is not None and (self.receive_capacity < 0 or self.overtime_capacity < 0):
            raise ValueError("receive_capacity and overtime_capacity must be >= 0")

    @property
    def window(self) -> int:
        return self.lead_time + self.review_period - 1

    @property
    def critical_ratio(self) -> float:
        return self.shortage_cost / (self.shortage_cost + self.holding_cost)


@dataclass
class State:
    on_hand: np.ndarray                # (n,)
    pipeline: np.ndarray               # (n, T + max lead) quantity due at each period index
    backlog: np.ndarray                # (n,)
    t: int = 0
    costs: dict = field(default_factory=dict)   # name -> (n,) cumulative
    deferred: np.ndarray | None = None          # (n,) P3b: arrived, waiting for dock capacity (None = no capacity)

    def _dock(self):
        return 0.0 if self.deferred is None else self.deferred

    def position(self) -> np.ndarray:
        """Inventory position: on hand + deferred on the dock + everything ordered and not yet received - backlog."""
        return self.on_hand + self._dock() + self.pipeline[:, self.t + 1:].sum(axis=1) - self.backlog

    def gross(self) -> np.ndarray:
        return self.on_hand + self._dock() + self.pipeline[:, self.t + 1:].sum(axis=1)


@dataclass(frozen=True)
class Orders:
    regular: np.ndarray                # (n,) units requested, before constraints
    expedite: np.ndarray | None = None


def _item(x, i):
    """A per-item parameter (tuple/array, P3b) at item i, or the shared scalar."""
    return x if np.isscalar(x) else x[i]


def round_order(q: float, P: Params, i: int | None = None) -> int:
    """The product planner's rounding (planning.plan): round UP to the pack, raise to the minimum, the minimum itself
    in whole packs; 0 stays 0. `i`: item index when pack/minimum are per item."""
    if q <= 0:
        return 0
    pack = Decimal(max(int(_item(P.pack_size, i)), 1))
    x = max(_round_up(Decimal(str(math.ceil(q - 1e-9))), pack), Decimal(int(_item(P.min_order, i))))
    return int(_round_up(x, pack))


def allocate(want: np.ndarray, P: Params, state: State, spent: float = 0.0) -> tuple[np.ndarray, dict]:
    """Shared-constraint rule (module docstring). `spent`: money already committed at this review. Returns the
    allowed orders and the units cut per constraint."""
    q = want.astype(float).copy()
    info = {"budget_cut": 0.0, "storage_cut": 0.0}
    limits = []
    if P.budget_per_review is not None:
        limits.append(("budget_cut", max(P.budget_per_review - spent, 0.0) / P.unit_cost if P.unit_cost > 0 else math.inf))
    if P.storage_capacity is not None:
        limits.append(("storage_cut", max(P.storage_capacity - float(state.gross().sum()), 0.0)))
    for name, cap in limits:
        tot = q.sum()
        if tot > cap + 1e-9:
            f = cap / tot
            pack = np.maximum(np.asarray(P.pack_size, float), 1.0)          # scalar or per item (P3b)
            new = np.floor(q * f / pack) * pack
            new[new < np.asarray(P.min_order, float)] = 0.0
            info[name] += float(tot - new.sum())
            q = new
    return q, info


COSTS = ("holding", "shortage", "ordering", "expedite")   # + "overtime", "dock_holding" only when capacity is set


def split_capacity(wait: np.ndarray, amount: float) -> np.ndarray:
    """The stated dock rule: `amount` processed units split pro rata to `wait`, floored, remainder one unit at a time
    in item-index order (never more than an item has waiting)."""
    tot = float(wait.sum())
    if amount >= tot - 1e-12:
        return wait.copy()
    out = np.floor(wait * (amount / tot))
    rem = amount - float(out.sum())
    for step in (1.0, math.inf):                      # whole units first, then any fractional leftover
        for i in range(len(wait)):
            if rem <= 1e-12:
                break
            add = min(wait[i] - out[i], step, rem)
            if add > 0:
                out[i] += add
                rem -= add
    return out


@dataclass
class Result:
    params: dict
    costs: dict                        # name -> (n,) totals
    cycle_costs: np.ndarray            # (n_cycles, n) total cost per review cycle
    demand: np.ndarray                 # (n,)
    filled: np.ndarray
    short: np.ndarray                  # lost units (lost sales) or backlog-periods (backlog)
    lost: np.ndarray                   # lost units (0 in backlog mode)
    received: np.ndarray
    ordered: np.ndarray
    on_hand_end: np.ndarray
    backlog_end: np.ndarray
    pipeline_end: np.ndarray
    avg_inventory: np.ndarray
    cycle_service: np.ndarray          # (n,) share of review cycles with no shortage
    violations: dict
    cuts: dict
    decisions: list                    # [(t, orders array)] after constraints
    arrived: np.ndarray | None = None  # P3b: units that reached the dock (= received + deferred_end)
    deferred_end: np.ndarray | None = None
    capacity: dict | None = None       # P3b: per-period utilization/overtime/deferred, capacity-caused shortage
    review_gross: np.ndarray | None = None   # P3b: total gross position across items right after each review's order

    def total(self) -> np.ndarray:
        return sum(self.costs[c] for c in self.costs)


def simulate(demand: np.ndarray, policy, info_at, P: Params, on_hand0: np.ndarray) -> Result:
    """demand (n, T) realised path; policy.decide(state, info) -> Orders; info_at(t) -> what is known at the end of t."""
    demand = np.asarray(demand, dtype=float)
    n, T = demand.shape
    pad = P.lead_time + 2
    cap_on = P.receive_capacity is not None
    st = State(on_hand=np.asarray(on_hand0, float).copy(), pipeline=np.zeros((n, T + pad)), backlog=np.zeros(n),
               costs={c: np.zeros(n) for c in COSTS + (("overtime", "dock_holding") if cap_on else ())},
               deferred=np.zeros(n) if cap_on else None)
    arr_t, cap_short_t = np.zeros(n), np.zeros(n)
    util, ot_units, deferred_units = np.zeros(T), np.zeros(T), np.zeros(T)
    n_cycles = math.ceil(T / P.review_period)
    cycle_costs = np.zeros((n_cycles, n))
    cycle_short = np.zeros((n_cycles, n), dtype=bool)
    filled_t, short_t, lost_t, recv_t, ord_t, inv_t = (np.zeros(n) for _ in range(6))
    viol = {"storage_periods": 0, "budget_reviews": 0, "negative_stock": 0, **({"capacity_periods": 0} if cap_on else {})}
    # P3b: units added by pack/minimum rounding (beyond whole units), units expedited, reviews where a limit bound
    cuts = {"budget_cut": 0.0, "storage_cut": 0.0, "pack_moq_added": 0.0, "expedited": 0.0,
            "budget_binding_reviews": 0, "storage_binding_reviews": 0}
    decisions, review_gross = [], []
    for t in range(T):
        st.t = t
        c = t // P.review_period
        before = {k: v.copy() for k, v in st.costs.items()}
        # 1 receive
        arr = st.pipeline[:, t].copy()
        arr_t += arr
        if cap_on:
            wait = st.deferred + arr
            C, O = float(P.receive_capacity), float(P.overtime_capacity)
            proc = split_capacity(wait, min(float(wait.sum()), C + O))
            done = float(proc.sum())
            if done > C + O + 1e-9:
                viol["capacity_periods"] += 1
            reg = min(done, C)
            util[t] = reg / C if C > 0 else 0.0
            ot_units[t] = done - reg
            if done - reg > 0:
                st.costs["overtime"] += P.overtime_cost * (done - reg) * proc / done
            st.deferred = wait - proc
            deferred_units[t] = float(st.deferred.sum())
            arr = proc
        st.on_hand += arr
        recv_t += arr
        if P.storage_capacity is not None and st.on_hand.sum() > P.storage_capacity + 1e-9:
            viol["storage_periods"] += 1
        # 2 observe, 3 fill
        d = demand[:, t]
        need = d + st.backlog
        fill = np.minimum(st.on_hand, need)
        st.on_hand -= fill
        unmet = need - fill
        filled_t += fill
        if cap_on:
            cap_short_t += np.minimum(unmet, st.deferred)
        if P.backlog:
            st.backlog = unmet
            short_now = unmet
        else:
            st.backlog = np.zeros(n)
            short_now = unmet
            lost_t += unmet
        short_t += short_now
        cycle_short[c] |= short_now > 0
        if (st.on_hand < -1e-9).any():
            viol["negative_stock"] += 1
        # 4 cost
        st.costs["holding"] += P.holding_cost * st.on_hand
        if cap_on:
            st.costs["dock_holding"] += P.holding_cost * st.deferred
        st.costs["shortage"] += P.shortage_cost * short_now
        inv_t += st.on_hand
        # 5 decide, 6 order
        if t % P.review_period == 0:
            o = policy.decide(st, info_at(t))
            cut0 = (cuts["budget_cut"], cuts["storage_cut"])
            want = _rounded(o.regular, P, cuts)
            q, cut = allocate(want, P, st)
            _count(cuts, cut)
            ex = np.zeros(n)
            if o.expedite is not None and P.expedite_lead_time is not None:
                ex = _rounded(o.expedite, P, cuts)
                ex, cut = allocate(ex, P, _with_order(st, q, P), spent=float(q.sum()) * P.unit_cost)
                _count(cuts, cut)
                cuts["expedited"] += float(ex.sum())
                st.pipeline[:, t + P.expedite_lead_time] += ex
                st.costs["expedite"] += P.expedite_premium * ex
            cuts["budget_binding_reviews"] += int(cuts["budget_cut"] > cut0[0] + 1e-9)
            cuts["storage_binding_reviews"] += int(cuts["storage_cut"] > cut0[1] + 1e-9)
            if P.budget_per_review is not None and (q.sum() + ex.sum()) * P.unit_cost > P.budget_per_review + 1e-6:
                viol["budget_reviews"] += 1
            st.pipeline[:, t + P.lead_time] += q
            st.costs["ordering"] += P.order_cost * ((q > 0).astype(float) + (ex > 0).astype(float))
            ord_t += q + ex
            decisions.append((t, q + ex))
            review_gross.append(float(st.gross().sum()))
        # every cost key, overtime included (P3b fix: 73928c7 summed only COSTS here, so per-cycle losses and the paired
        # comparisons built on them left out overtime; totals were unaffected)
        cycle_costs[c] += sum(st.costs[k] - before[k] for k in st.costs)
    cyc_ok = 1.0 - cycle_short.mean(axis=0)
    if P.target_service is not None:
        viol["items_below_target_service"] = int((cyc_ok < P.target_service - 1e-12).sum())
    return Result(params=asdict(P), costs={k: v.copy() for k, v in st.costs.items()}, cycle_costs=cycle_costs,
                  demand=demand.sum(axis=1), filled=filled_t, short=short_t, lost=lost_t, received=recv_t,
                  ordered=ord_t, on_hand_end=st.on_hand.copy(), backlog_end=st.backlog.copy(),
                  pipeline_end=st.pipeline[:, T:].sum(axis=1), avg_inventory=inv_t / T, cycle_service=cyc_ok,
                  violations=viol, cuts=cuts, decisions=decisions, arrived=arr_t,
                  deferred_end=st.deferred.copy() if cap_on else np.zeros(n),
                  capacity={"utilization": util, "overtime_units": ot_units, "deferred_units": deferred_units,
                            "capacity_shortage_units": cap_short_t} if cap_on else None,
                  review_gross=np.array(review_gross))


def _rounded(raw, P: Params, cuts: dict) -> np.ndarray:
    raw = np.asarray(raw, float)
    out = np.array([round_order(x, P, i) for i, x in enumerate(raw)], dtype=float)
    whole = np.where(raw > 0, np.ceil(raw - 1e-9), 0.0)
    cuts["pack_moq_added"] += float((out - whole).sum())
    return out


def _count(cuts: dict, cut: dict) -> None:
    for k in ("budget_cut", "storage_cut"):
        cuts[k] += cut[k]


def _with_order(st: State, q: np.ndarray, P: Params) -> State:
    """The state as the expedite allocation sees it: the regular order already counts against storage/budget."""
    pipe = st.pipeline.copy()
    pipe[:, st.t + P.lead_time] += q
    return State(st.on_hand, pipe, st.backlog, st.t, deferred=st.deferred)


# ------------------------------------------------------------------------------------------------ information
class InfoSource:
    """What a policy may know at the end of period t, and nothing else.

    demand (n, T_all) with absolute period indices; a demand value of period d is available from time d + lag
    (lag in periods; M5: sold on day d, published at the start of d+1, so lag = 1). The decision at the end of t
    happens at time t + 1. Forecasts are records {origin: payload}; a forecast made at origin o uses data through o
    and is available from o + lag. `at(t)` returns only the visible history and the LATEST visible forecast.
    `offset` maps simulation period 0 to its absolute index."""

    def __init__(self, demand: np.ndarray, lag: int, offset: int, forecasts: dict | None = None):
        self.demand, self.lag, self.offset = np.asarray(demand, float), int(lag), int(offset)
        self.forecasts = forecasts or {}

    def at(self, t: int) -> dict:
        now = self.offset + t + 1
        last = now - self.lag                       # last visible period index (inclusive)
        hist = self.demand[:, : last + 1].copy()
        vis = [o for o in self.forecasts if o + self.lag <= now]
        fc = self.forecasts[max(vis)] if vis else None
        return {"t": t, "now": now, "history": hist, "forecast": fc,
                "forecast_origin": max(vis) if vis else None}


# ------------------------------------------------------------------------------------------------ policies
class FixedRule:
    """(R, s, S) from a trailing mean/std of the visible history, NO forecast:
    s = mu*W + k*sigma*sqrt(W); S = s + mu*R; order S - position when position <= s."""
    name = "fixed_rule"

    def __init__(self, P: Params, k: float = 1.0, trail: int = 28):
        self.P, self.k, self.trail = P, k, trail

    def decide(self, state: State, info: dict) -> Orders:
        h = info["history"][:, -self.trail:]
        mu, sd, W = h.mean(axis=1), h.std(axis=1), self.P.window
        s = mu * W + self.k * sd * math.sqrt(W)
        S = s + mu * self.P.review_period
        pos = state.position()
        return Orders(np.where(pos <= s, S - pos, 0.0))


class PointPolicy:
    """Order-up-to the forecast's cumulative point demand over the window + a FIXED safety stock
    k * trailing-sigma * sqrt(W) (same k and trail as FixedRule, so only the mean estimate changes)."""
    name = "point"

    def __init__(self, P: Params, k: float = 1.0, trail: int = 28):
        self.P, self.k, self.trail = P, k, trail

    def decide(self, state: State, info: dict) -> Orders:
        fc = info["forecast"]
        W = self.P.window
        cum = np.maximum(fc["path"][:, :W], 0).sum(axis=1)
        sd = info["history"][:, -self.trail:].std(axis=1)
        S = cum + self.k * sd * math.sqrt(W)
        return Orders(np.maximum(S - state.position(), 0.0))


class QuantilePolicy:
    """Order-up-to the critical-fractile quantile p/(p+h) of LEAD-TIME (window) demand, taken from joint sample paths:
    path + each past joint error path, summed over the window, THEN the quantile (never a sum of per-period
    quantiles; P1 run rq2_hierarchy_m5-edc372fbc003 showed endpoint-adding 7.8x too wide). Clipped at 0."""
    name = "quantile"

    def __init__(self, P: Params, tau: float | None = None):
        self.P, self.tau = P, P.critical_ratio if tau is None else float(tau)

    def decide(self, state: State, info: dict) -> Orders:
        S = window_quantile(info["forecast"], self.P.window, self.tau)
        return Orders(np.maximum(S - state.position(), 0.0))


def window_quantile(fc: dict, W: int, tau: float) -> np.ndarray:
    cum = fc["path"][:, :W].sum(axis=1)                       # (n,)
    err = fc["errors"][:, :, :W].sum(axis=2)                  # (pool, n): joint cumulative errors
    samples = np.maximum(cum[None, :] + err, 0.0)
    return np.quantile(samples, tau, axis=0, method="inverted_cdf")


class Expediting:
    """P3b, one stated expediting rule applied identically on top of any policy (same information): at a review, the
    stock that must last until the order placed now arrives (on hand + deferred + pipeline due t+1..t+L) is compared
    with the policy's own demand estimate over t+1..t+L (the forecast path if the policy uses one, else the trailing
    `trail`-day mean x L); the shortfall is expedited (arrives t + expedite_lead_time) and taken off the regular order."""

    def __init__(self, base, P: Params, use_forecast: bool, trail: int = 28):
        self.base, self.P, self.use_forecast, self.trail = base, P, use_forecast, trail
        self.name = getattr(base, "name", "policy") + "+expedite"

    def decide(self, state: State, info: dict) -> Orders:
        o = self.base.decide(state, info)
        L, t = self.P.lead_time, state.t
        if self.use_forecast and info.get("forecast") is not None:
            est = np.maximum(info["forecast"]["path"][:, :L], 0).sum(axis=1)
        else:
            est = info["history"][:, -self.trail:].mean(axis=1) * L
        have = state.on_hand + state._dock() + state.pipeline[:, t + 1: t + L + 1].sum(axis=1)
        ex = np.maximum(est - have, 0.0)
        return Orders(np.maximum(np.asarray(o.regular, float) - ex, 0.0), ex)


class Oracle:
    """PERFECT-FORESIGHT REFERENCE, an upper bound on information only (not a proven cost optimum): order-up-to the
    REALISED demand of the window. Reads the future by construction; never a deployable policy."""
    name = "oracle"

    def __init__(self, P: Params, future: np.ndarray):
        self.P, self.future = P, np.asarray(future, float)    # (n, T + window) realised demand, sim indices

    def decide(self, state: State, info: dict) -> Orders:
        t, W = info["t"], self.P.window
        S = self.future[:, t + 1: t + 1 + W].sum(axis=1)
        return Orders(np.maximum(S - state.position(), 0.0))

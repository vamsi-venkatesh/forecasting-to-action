"""T1 thesis figures (PROTOCOL_T1.md section 3). Two steps, because the worker venv has no plotting library:

  1. `python -m forecast_worker.experiments.t1_figures csv DE_RUN US_RUN M5_RUN` (worker venv): reads the three
     verified run folders and writes the CSV behind every figure to docs/forecast/thesis/figures/t1/.
  2. `python forecast_worker/experiments/t1_figures.py png` (any Python with Pillow; standard library otherwise): draws
     each PNG from its CSV only. White background, black and grey only, markers / hatching instead of colour, no title
     inside the image, axis labels with units.
Every plotted number is a value of a run folder's metrics.csv / splits.csv / selection_topk.csv.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

FIG = Path(__file__).resolve().parents[2] / "docs/forecast/thesis/figures/t1"
A_METHODS = ["snaive", "naive", "ets", "arima", "dr:history", "dr:realtime", "dr:oracle", "lgbm:history", "lgbm:realtime"]
B_METHODS = ["seasonal_naive_7", "ets", "lgbm:H", "lgbm:H+E", "lgbm:H+S", "lgbm:H+E+S", "lgbm:H+E+S+P_last",
             "lgbm:H+E+S+P_real (planned-price scenario / oracle)", "lgbm:H+E+S~shift14"]
B_LABEL = {"seasonal_naive_7": "snaive7", "ets": "ETS", "lgbm:H": "H", "lgbm:H+E": "H+E", "lgbm:H+S": "H+S", "lgbm:H+E+S": "H+E+S",
           "lgbm:H+E+S+P_last": "+P_last", "lgbm:H+E+S+P_real (planned-price scenario / oracle)": "+P_real (oracle)",
           "lgbm:H+E+S~shift14": "shift14", "rand": "rand (median of 10)"}


# ----------------------------------------------------------------------------------------------- step 1
def make_csv(de: str, us: str, m5: str) -> None:
    import pandas as pd
    from . import datasets as D
    from .harness import verify
    runs = D.data_dir() / "runs"
    for r in (de, us, m5):
        p = verify(runs / r)
        if p:
            raise SystemExit(f"{r} does not verify: {p}")
    FIG.mkdir(parents=True, exist_ok=True)
    for tag, r in (("de", de), ("us", us)):
        m = pd.read_csv(runs / r / "metrics.csv")
        m = m[(m.regime == "all") & m.method.isin(A_METHODS) & (m.horizon != "all")]
        m = m.assign(run=r)[["run", "method", "horizon", "n", "mase", "skill_mase_vs_snaive"]]
        m.to_csv(FIG / f"fig{1 if tag == 'de' else 2}_{tag}_mase_by_method_horizon.csv", index=False, float_format="%.6f")
    m = pd.read_csv(runs / m5 / "metrics.csv")
    rand = m[m.method.str.contains("Erand")].groupby("band", as_index=False).agg(rmsse=("rmsse", "median"), n=("n", "first"))
    b = pd.concat([m[m.method.isin(B_METHODS)][["method", "band", "n", "rmsse"]], rand.assign(method="rand")], ignore_index=True)
    b.assign(run=m5)[["run", "method", "band", "n", "rmsse"]].to_csv(FIG / "fig3_m5_rmsse_by_variant_band.csv", index=False, float_format="%.6f")
    s = pd.read_csv(runs / m5 / "splits.csv")
    s = s[(s.split == "event_day") & s.method.isin(B_METHODS)].assign(run=m5)
    s[["run", "method", "group", "n", "series", "msse", "rmsse"]].to_csv(FIG / "fig4_m5_event_vs_other_days.csv", index=False, float_format="%.6f")
    rows = []
    for tag, r in (("de", de), ("us", us)):
        t = pd.read_csv(runs / r / "selection_topk.csv")
        real = t[t.variant == "realtime"].set_index("feature").top_share
        plac = t[t.variant.str.startswith("placebo")].groupby("feature").top_share.mean()
        for f in real.index:
            rows.append({"run": r, "panel": tag, "feature": f, "real": real[f], "control_mean": plac.get(f, math.nan)})
    t = pd.read_csv(runs / m5 / "selection_topk.csv")
    real = t[t.variant == "H+E+S"].set_index("feature").top_share
    plac = t[t.variant.str.contains("Erand")].groupby("feature").top_share.mean()
    for f in real.index:
        rows.append({"run": m5, "panel": "m5", "feature": f, "real": real[f], "control_mean": plac.get(f, math.nan)})
    pd.DataFrame(rows).to_csv(FIG / "fig5_selection_stability_top5_share.csv", index=False, float_format="%.6f")


# ----------------------------------------------------------------------------------------------- step 2
def _read(name):
    with open(FIG / name) as fh:
        return list(csv.DictReader(fh))


class Canvas:
    def __init__(self, w, h, left=110, right=30, top=30, bottom=110):
        from PIL import Image, ImageDraw, ImageFont
        self.img = Image.new("RGB", (w, h), "white")
        self.d = ImageDraw.Draw(self.img)
        font = "/System/Library/Fonts/Supplemental/Arial.ttf"
        self.f = ImageFont.truetype(font, 20)
        self.fs = ImageFont.truetype(font, 17)
        self.box = (left, top, w - right, h - bottom)

    def text(self, xy, s, font=None, anchor="la", fill="black"):
        self.d.text(xy, s, font=font or self.f, anchor=anchor, fill=fill)

    def yaxis(self, lo, hi, label, n=6):
        x0, y0, x1, y1 = self.box
        step = _nice((hi - lo) / n)
        lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
        self.lo, self.hi = lo, hi
        v = lo
        while v <= hi + 1e-12:
            y = self.y(v)
            self.d.line([(x0 - 6, y), (x0, y)], fill="black", width=2)
            self.d.line([(x0, y), (x1, y)], fill=(225, 225, 225), width=1)
            self.text((x0 - 10, y), f"{v:.{_dec(step)}f}", self.fs, "rm")
            v += step
        self.d.line([(x0, y0), (x0, y1), (x1, y1)], fill="black", width=2)
        from PIL import Image, ImageDraw
        lab = Image.new("RGB", (int(y1 - y0), 30), "white")
        ImageDraw.Draw(lab).text(((y1 - y0) / 2, 15), label, font=self.f, anchor="mm", fill="black")
        self.img.paste(lab.rotate(90, expand=True), (8, int(y0)))

    def y(self, v):
        x0, y0, x1, y1 = self.box
        return y1 - (v - self.lo) / (self.hi - self.lo) * (y1 - y0)

    def xlabel(self, s):
        x0, y0, x1, y1 = self.box
        self.text(((x0 + x1) / 2, self.img.height - 18), s, anchor="ms")

    def save(self, name):
        self.img.save(FIG / name, optimize=True)


def _nice(x):
    e = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if x <= m * e:
            return m * e
    return 10 * e


def _dec(step):
    return max(0, -int(math.floor(math.log10(step)))) + (1 if step / 10 ** math.floor(math.log10(step)) == 2.5 else 0)


MARKS = ["o", "s", "^", "v", "D", "x", "+", "*", "o", "s"]
GREYS = [(0, 0, 0), (90, 90, 90), (150, 150, 150)]
DASH = [None, (12, 6), (3, 5)]


def _marker(d, x, y, kind, fill):
    r = 7
    if kind == "o":
        d.ellipse([x - r, y - r, x + r, y + r], outline="black", fill=fill, width=2)
    elif kind == "s":
        d.rectangle([x - r, y - r, x + r, y + r], outline="black", fill=fill, width=2)
    elif kind in ("^", "v"):
        s = -1 if kind == "^" else 1
        d.polygon([(x, y + s * r), (x - r, y - s * r), (x + r, y - s * r)], outline="black", fill=fill)
    elif kind == "D":
        d.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], outline="black", fill=fill)
    elif kind == "x":
        d.line([(x - r, y - r), (x + r, y + r)], fill="black", width=3)
        d.line([(x - r, y + r), (x + r, y - r)], fill="black", width=3)
    elif kind == "+":
        d.line([(x - r, y), (x + r, y)], fill="black", width=3)
        d.line([(x, y - r), (x, y + r)], fill="black", width=3)
    else:
        d.regular_polygon((x, y, r + 1), 5, outline="black", fill=fill)


def _dashed(d, a, b, dash, fill):
    if dash is None:
        d.line([a, b], fill=fill, width=3)
        return
    (xa, ya), (xb, yb) = a, b
    L = math.hypot(xb - xa, yb - ya)
    on, off = dash
    t = 0.0
    while t < L:
        u, v = t / L, min(t + on, L) / L
        d.line([(xa + u * (xb - xa), ya + u * (yb - ya)), (xa + v * (xb - xa), ya + v * (yb - ya))], fill=fill, width=3)
        t += on + off


def line_chart(name, xs, series: dict, xlabel, ylabel):
    c = Canvas(1300, 760, right=330)
    vals = [v for s in series.values() for v in s if v is not None]
    c.yaxis(min(vals) * 0.95, max(vals) * 1.03, ylabel)
    x0, y0, x1, y1 = c.box
    px = [x0 + (i + 0.5) * (x1 - x0) / len(xs) for i in range(len(xs))]
    for i, x in enumerate(xs):
        c.text((px[i], y1 + 12), str(x), anchor="ma")
    for k, (lab, s) in enumerate(series.items()):
        col, dash, mk = GREYS[k % 3], DASH[(k // 3) % 3], MARKS[k % len(MARKS)]
        pts = [(px[i], c.y(v)) for i, v in enumerate(s) if v is not None]
        for a, b in zip(pts, pts[1:]):
            _dashed(c.d, a, b, dash, col)
        for p in pts:
            _marker(c.d, *p, mk, "white" if k % 2 else (200, 200, 200))
        ly = y0 + 10 + k * 34
        _dashed(c.d, (x1 + 25, ly), (x1 + 75, ly), dash, col)
        _marker(c.d, x1 + 50, ly, mk, "white" if k % 2 else (200, 200, 200))
        c.text((x1 + 88, ly), lab, c.fs, "lm")
    c.xlabel(xlabel)
    c.save(name)


HATCH = ["solid", "white", "diag", "dots", "grey", "cross", "rdiag", "hstripe", "black_dots", "vstripe"]


def _bar(d, box, kind):
    xa, ya, xb, yb = box
    fill = {"solid": (40, 40, 40), "grey": (160, 160, 160)}.get(kind, "white")
    d.rectangle(box, fill=fill, outline="black", width=2)
    if kind in ("diag", "cross", "rdiag"):
        for o in range(int(-(yb - ya)), int(xb - xa), 10):
            if kind in ("diag", "cross"):
                _clip_line(d, (xa + o, yb), (xa + o + (yb - ya), ya), box)
            if kind in ("rdiag", "cross"):
                _clip_line(d, (xa + o, ya), (xa + o + (yb - ya), yb), box)
    elif kind in ("dots", "black_dots"):
        for x in range(int(xa) + 4, int(xb) - 2, 8):
            for y in range(int(ya) + 4, int(yb) - 2, 8):
                d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill="black")
    elif kind == "hstripe":
        for y in range(int(ya) + 5, int(yb), 8):
            d.line([(xa, y), (xb, y)], fill="black", width=1)
    elif kind == "vstripe":
        for x in range(int(xa) + 5, int(xb), 8):
            d.line([(x, ya), (x, yb)], fill="black", width=1)


def _clip_line(d, a, b, box):
    xa, ya, xb, yb = box
    (x0, y0), (x1, y1) = a, b
    pts = []
    for i in range(41):
        u = i / 40
        x, y = x0 + u * (x1 - x0), y0 + u * (y1 - y0)
        if xa <= x <= xb and ya <= y <= yb:
            pts.append((x, y))
    if len(pts) > 1:
        d.line([pts[0], pts[-1]], fill="black", width=1)


def bar_chart(name, groups, series: dict, xlabel, ylabel, zero=True, width=1400):
    c = Canvas(width, 760, right=330)
    vals = [v for s in series.values() for v in s if v is not None]
    c.yaxis(0 if zero else min(vals) * 0.95, max(vals) * 1.05, ylabel)
    x0, y0, x1, y1 = c.box
    gw = (x1 - x0) / len(groups)
    bw = gw * 0.8 / len(series)
    for g, lab in enumerate(groups):
        c.d.multiline_text((x0 + (g + 0.5) * gw, y1 + 12), str(lab), font=c.f if len(groups) < 10 else c.fs, anchor="ma", align="center", fill="black")
        for k, s in enumerate(series.values()):
            v = s[g]
            if v is None:
                continue
            xa = x0 + g * gw + gw * 0.1 + k * bw
            _bar(c.d, (xa, c.y(v), xa + bw - 2, c.y(c.lo)), HATCH[k % len(HATCH)])
    for k, lab in enumerate(series):
        ly = y0 + 10 + k * 34
        _bar(c.d, (x1 + 25, ly - 11, x1 + 65, ly + 11), HATCH[k % len(HATCH)])
        c.text((x1 + 78, ly), lab, c.fs, "lm")
    c.xlabel(xlabel)
    c.save(name)


def make_png() -> None:
    for i, tag, ds in ((1, "de", "German manufacturing"), (2, "us", "US retail")):
        rows = _read(f"fig{i}_{tag}_mase_by_method_horizon.csv")
        hs = sorted({int(r["horizon"]) for r in rows})
        ser = {m: [next((float(r["mase"]) for r in rows if r["method"] == m and int(r["horizon"]) == h), None) for h in hs] for m in A_METHODS}
        line_chart(f"fig{i}_{tag}_mase_by_method_horizon.png", hs, ser, f"Horizon (months), {ds}, development period",
                   "MASE (seasonal scale, unitless)")
    rows = _read("fig3_m5_rmsse_by_variant_band.csv")
    bands = ["1-7", "8-14", "15-28", "all"]
    order = B_METHODS + ["rand"]
    ser = {B_LABEL[m]: [next((float(r["rmsse"]) for r in rows if r["method"] == m and r["band"] == b), None) for b in bands] for m in order}
    bar_chart("fig3_m5_rmsse_by_variant_band.png", [f"days {b}" if b != "all" else "all days" for b in bands], ser,
              "Forecast days ahead, M5 item-store, development period", "RMSSE (unitless)", zero=False)
    rows = _read("fig4_m5_event_vs_other_days.csv")
    ms = [m for m in B_METHODS if any(r["method"] == m for r in rows)]
    ser = {lab: [next((float(r["msse"]) for r in rows if r["method"] == m and r["group"] == g), None) for m in ms]
           for g, lab in (("event_day=1", "event days"), ("event_day=0", "other days"))}
    bar_chart("fig4_m5_event_vs_other_days.png", [B_LABEL[m] for m in ms], ser,
              "Variant, M5 item-store, development period", "Mean scaled squared error (unitless)", width=1700)
    rows = _read("fig5_selection_stability_top5_share.csv")
    for panel, lab in (("de", "German"), ("us", "US"), ("m5", "M5")):
        part = [r for r in rows if r["panel"] == panel]
        feats = [r["feature"] for r in part]
        ctrl = "placebo draws (mean of 10)" if panel != "m5" else "random-date events (mean of 10)"
        ser = {"real" if panel != "m5" else "H+E+S": [float(r["real"]) for r in part],
               ctrl: [float(r["control_mean"]) if r["control_mean"] not in ("", "nan") else None for r in part]}
        short = [f.replace("bbk-orders-", "orders ").replace("bbk-", "").replace("ev_type_", "type\n").replace("|", "\n") for f in feats]
        bar_chart(f"fig5_{panel}_selection_top5_share.png", short, ser, f"Feature ({lab}), development period",
                  "Share of origin-horizon cells in the top 5 (0-1)", width=max(1400, 120 * len(feats) + 450))


if __name__ == "__main__":
    if sys.argv[1] == "csv":
        make_csv(*sys.argv[2:5])
    else:
        make_png()

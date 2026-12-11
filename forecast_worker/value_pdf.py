"""A small, dependency-free PDF writer for the value report (A4, Helvetica, text, tables and one line chart).

Deterministic: the same report gives the same bytes (no creation date, fixed object order). Text is Latin-1; other
characters are replaced by '?'. Nothing here reads a file or runs code from the report; it only lays out numbers.
"""
from __future__ import annotations

W, H = 595.0, 842.0           # A4 in points
M = 42.0                      # margin


def _esc(s: str) -> str:
    s = str(s).encode("latin-1", "replace").decode("latin-1")
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _width(s: str, size: float) -> float:
    return len(str(s)) * size * 0.5          # Helvetica average; used for wrapping and right alignment only


class Doc:
    def __init__(self):
        self.pages: list[list[str]] = []
        self.y = 0.0
        self.new_page()

    def new_page(self):
        self.pages.append([])
        self.y = H - M

    def _need(self, h: float):
        if self.y - h < M:
            self.new_page()

    def text(self, x: float, y: float, s: str, size: float = 9, bold: bool = False, gray: float = 0.0):
        self.pages[-1].append(f"{gray:.2f} g BT /{'F2' if bold else 'F1'} {size:.1f} Tf {x:.1f} {y:.1f} Td ({_esc(s)}) Tj ET 0 g")

    def line(self, x1, y1, x2, y2, width=0.6, gray=0.0):
        self.pages[-1].append(f"{gray:.2f} G {width:.2f} w {x1:.1f} {y1:.1f} m {x2:.1f} {y2:.1f} l S 0 G")

    def para(self, s: str, size: float = 9, bold: bool = False, gap: float = 3, gray: float = 0.0):
        words, cur, lines = str(s).split(), "", []
        for w in words:
            t = (cur + " " + w).strip()
            if _width(t, size) > W - 2 * M and cur:
                lines.append(cur)
                cur = w
            else:
                cur = t
        if cur:
            lines.append(cur)
        for ln in lines or [""]:
            self._need(size + 2)
            self.y -= size + 2
            self.text(M, self.y, ln, size, bold, gray)
        self.y -= gap

    def heading(self, s: str, size: float = 13):
        self._need(size + 14)
        self.y -= 8
        self.para(s, size, True, 4)

    def table(self, head: list[str], rows: list[list], widths: list[float], size: float = 7.5):
        tot = sum(widths)
        xs = [M]
        for w_ in widths[:-1]:
            xs.append(xs[-1] + w_ / tot * (W - 2 * M))
        ws = [w_ / tot * (W - 2 * M) for w_ in widths]

        def row(cells, bold=False):
            self._need(size + 4)
            self.y -= size + 3
            for i, c in enumerate(cells):
                s = str(c)
                maxc = max(int(ws[i] / (size * 0.5)) - 1, 3)
                if len(s) > maxc:
                    s = s[: maxc - 1] + "~"
                self.text(xs[i] + 1, self.y, s, size, bold)
        row(head, True)
        self.line(M, self.y - 2, W - M, self.y - 2, 0.4, 0.5)
        for r in rows:
            row(r)
        self.y -= 4

    def chart(self, series: list[tuple[str, list[tuple[float, float]], float]], xlab: str, ylab: str, h: float = 200):
        """Line chart: series = [(name, [(x, y), ...], gray)]."""
        self._need(h + 30)
        x0, y0, x1, y1 = M + 40, self.y - h, W - M - 10, self.y - 10
        pts = [p for _, s, _ in series for p in s]
        if not pts:
            return
        xmin, xmax = min(p[0] for p in pts), max(p[0] for p in pts)
        ymin, ymax = 0.0, max(p[1] for p in pts) * 1.05 or 1.0
        if xmax == xmin:
            xmax = xmin + 1
        X = lambda v: x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)
        Y = lambda v: y0 + (v - ymin) / (ymax - ymin) * (y1 - y0)
        self.line(x0, y0, x1, y0, 0.5)
        self.line(x0, y0, x0, y1, 0.5)
        for k in range(5):
            v = ymin + (ymax - ymin) * k / 4
            self.text(M, Y(v) - 3, f"{v:,.0f}", 6.5, gray=0.3)
            xv = xmin + (xmax - xmin) * k / 4
            self.text(X(xv) - 10, y0 - 10, f"{xv:.3f}", 6.5, gray=0.3)
        dashes = ["[] 0 d", "[4 2] 0 d", "[1 2] 0 d", "[6 2 1 2] 0 d"]
        for j, (name, s, g) in enumerate(series):
            s = sorted(s)
            ops = [f"{g:.2f} G 1.2 w {dashes[j % 4]}"]
            for i, (a, b) in enumerate(s):
                ops.append(f"{X(a):.1f} {Y(b):.1f} {'m' if i == 0 else 'l'}")
            ops.append("S [] 0 d 0 G")
            self.pages[-1].append(" ".join(ops))
            self.text(x0 + 8 + j * 120, y1 - 2, name, 7, True, g)
            self.line(x0 + 8 + j * 120 - 2, y1 - 6, x0 + 8 + j * 120 + 60, y1 - 6, 1.2, g)
        self.text(x0 + (x1 - x0) / 2 - 20, y0 - 20, xlab, 7)
        self.text(M, y1 + 6, ylab, 7)
        self.y = y0 - 26

    def bytes(self) -> bytes:
        objs: list[bytes] = []

        def add(b: bytes) -> int:
            objs.append(b)
            return len(objs)
        add(b"")          # 1 catalog (filled later)
        add(b"")          # 2 pages
        f1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        f2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        kids = []
        n = len(self.pages)
        for i, ops in enumerate(self.pages):
            content = "\n".join(ops + [f"0.45 g BT /F1 7 Tf {M:.1f} 22 Td (Page {i + 1} of {n}) Tj ET"]).encode("latin-1", "replace")
            c = add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
            kids.append(add(("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> >> "
                             "/Contents %d 0 R >>" % (W, H, f1, f2, c)).encode()))
        objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        objs[1] = ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{k} 0 R" for k in kids), len(kids))).encode()
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offs = []
        for i, b in enumerate(objs, 1):
            offs.append(len(out))
            out += b"%d 0 obj\n" % i + b + b"\nendobj\n"
        x = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
        for o in offs:
            out += b"%010d 00000 n \n" % o
        out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, x)
        return bytes(out)


def _m(v, d=0):
    return "n/a" if v is None else f"{v:,.{d}f}"


def _p(v, d=1):
    return "n/a" if v is None else f"{v * 100:.{d}f} %"


def _e(v):
    return "n/a" if v is None else f"{v:.4f}"


def outside_factors(d: "Doc", of: dict) -> None:
    """D10: which outside factors were tested, which are used, and the two fixed sentences."""
    d.heading("Outside factors")
    used = ", ".join(of.get("used") or []) or "none"
    d.para(f"Tested on {len(of.get('origins') or [])} held-out origins ({', '.join(of.get('origins') or []) or 'none'}), "
           f"horizons {', '.join(str(h) for h in of.get('horizons') or [])}, {of.get('points', 0):,} points; step time "
           f"{(of.get('seconds') or {}).get('total', 0):,.0f} s, status: {of.get('status')}. Used in the issued forecast: {used}. "
           f"Calendar country: {(of.get('settings') or {}).get('country', 'US')} (the only value for now).", 8.5)
    rows = []
    for g in of.get("groups") or []:
        ctrl = g.get("controls") or {}
        low = min(ctrl, key=ctrl.get) if ctrl else None
        rows.append([g["id"], (g.get("name") or "")[:30], g["verdict"], _e(g.get("error_with")), _e(g.get("error_without")),
                     f"{_e(ctrl[low])}" if low else "n/a", g.get("origins", 0), f"{g.get('points', 0):,}"])
    d.table(["group", "name", "verdict", "error with", "error without", "lowest control", "origins", "points"], rows,
            [0.6, 2.0, 1.7, 0.8, 0.9, 0.9, 0.6, 0.8])
    s = of.get("sentences") or {}
    d.para(f"{s.get('power', '')} {s.get('causal', '')}", 8, gray=0.25)
    m = of.get("monthly")
    if m:                                                  # D12 point 2: report only, changes no forecast
        d.para(f"Monthly leading indicators (report only): status {m.get('status')}; tables "
               f"{', '.join(m.get('tables') or []) or 'none'}; horizons {', '.join(str(h) for h in m.get('horizons') or [])}; "
               f"last {m.get('targets')} months; {len(m.get('placebo_seeds') or [])} placebo sets; time {m.get('seconds', 0):,.0f} s.", 8.5)
        rows = []
        for x in (m.get("series") or [])[:40]:
            pl = x.get("placebos") or {}
            kept = ", ".join(f"{k} (leads {', '.join(sorted(v['leads'], key=int))})" for k, v in list((x.get("indicators_kept") or {}).items())[:2])
            rows.append([x["series"][:28], x["verdict"], _e(x.get("error_with")), _e(x.get("error_without")),
                         _e(min(pl.values())) if pl else "n/a", x.get("months", 0), kept[:40] or "-"])
        if rows:
            d.table(["series", "verdict", "error with", "error without", "lowest placebo", "months", "indicators kept"], rows,
                    [1.7, 1.6, 0.8, 0.9, 0.9, 0.6, 2.2])
        if len(m.get("series") or []) > 40:
            d.para(f"{len(m['series']) - 40} more series in the stored record.", 8, gray=0.25)
        d.para(m.get("sentence") or "", 8, gray=0.25)


def render(doc: dict, tiles: list[dict], title: str = "Value report") -> bytes:
    d = Doc()
    ev = doc["windows"]["evaluation"]
    sel = doc["windows"].get("selection")
    a = doc["assumptions"]
    money = doc["money"]["mode"]
    d.heading(title, 16)
    d.para(f"Evaluation window {ev['from']} to {ev['to']} ({ev['weeks']} weeks), {ev['items']} items of {doc['data']['items']} in the file. "
           + (f"Settings chosen on {sel['from']} to {sel['to']}." if sel else "No earlier window for choosing settings."), 9)
    d.para("Every number is simulated on the file's own demand with the stated assumptions (measured on your data, with "
           "assumed costs where stated). It is not the company's books.", 8, gray=0.35)
    d.heading("Operating assumptions")
    for k, v in (("Lead time", f"{a['lead_weeks']} week(s); each order covers {a['order_covers_weeks']} weeks"), ("Review", "weekly"),
                 ("Holding rate", f"{a['hold_rate']} of unit cost per year"), ("Orders", a["orders"]), ("Unfilled demand", a["lost_demand"]),
                 ("Price", doc["money"]["source"].get("price", "not available")), ("Cost", doc["money"]["source"].get("cost", "not available")),
                 ("Service level", f"{a['service']['mode']} (target fill {a['service'].get('target_fill')}, fixed {a['service'].get('fixed_level')})"),
                 ("Error pool", f"{a['pool']} past errors per item")):
        d.para(f"{k}: {v}", 8.5, gap=0)
    if doc["money"]["source"].get("note"):
        d.para(doc["money"]["source"]["note"], 8.5, True)
    d.heading("The eight reasons")
    for t in tiles:
        hl = t.get("headline") or {}
        d.para(f"{t['title']}  [{t['state']}]", 9.5, True, 0)
        txt = ", ".join(f"{k.replace('_', ' ')}: {v if not isinstance(v, float) else f'{v:,.4g}'}" for k, v in hl.items()
                        if not isinstance(v, (dict, list)))
        d.para((txt or "no figure yet") + f"  (period {t.get('period') or 'n/a'}; basis: {t['basis']})", 8, gap=4, gray=0.25)
    of = doc.get("outside_factors")
    if of:                                                 # D10 (only when the approved evaluation ran the step)
        outside_factors(d, of)
    d.heading("Stock, service and cost by way of ordering")
    rows = []
    for name in ("system", "spreadsheet", "fixed", "oracle"):
        r = doc["results"].get(name) or {}
        rows.append([{"oracle": "perfect foresight (reference)"}.get(name, name), r.get("setting"), _m(r.get("avg_stock_usd")),
                     _m(r.get("holding")), _m(r.get("lost_margin")), _m(r.get("total")), _p(r.get("fill_rate_used"), 2),
                     _m(r.get("units_lost")), _p(r.get("weeks_without_stockout"))])
    d.table(["method", "setting", "avg stock", "holding", "lost margin", "total cost", "fill rate", "lost units", "weeks no stock-out"],
            rows, [2.2, 0.9, 1.2, 1.0, 1.1, 1.1, 0.9, 1.0, 1.1])
    if money == "full":
        ser = []
        for kind, g in (("system", 0.0), ("spreadsheet", 0.45), ("fixed", 0.7)):
            pts = [(r["fill_rate_used"], r["total"]) for r in doc["curve"] if r["method"] == kind and r.get("total") is not None]
            ser.append((kind, pts, g))
        d.heading("Cost against service (every setting, evaluation window)")
        d.chart(ser, "fill rate (price weighted)", "total cost (holding + lost margin)")
    d.heading("Forecast accuracy (evaluation window)")
    d.table(["method", "weeks ahead", "points", "WAPE", "MASE", "bias", "80 % coverage"],
            [[r["method"], r["horizon"], r["points"], _m(r["wape"], 4), _m(r["mase"], 4), _m(r["bias_rel"], 4), _m(r["coverage_80"], 4)]
             for r in doc["accuracy"]], [1.5, 1, 1, 1, 1, 1, 1.2])
    pi = doc.get("proposals_info") or {}
    d.heading(f"Order proposals for the week of {pi.get('order_week', 'n/a')}")
    d.para(f"{pi.get('proposals', 0)} items to order, {_m(pi.get('units'))} {doc['unit']}, value {_m(pi.get('value'), 2)}. "
           f"Position: {pi.get('position_source', 'n/a')}.", 8.5)
    props = sorted(doc.get("proposals") or [], key=lambda r: -(r["money"]["order_value"] or r["quantity"]))
    d.table(["item", "vendor", "qty", "cases", "forecast", "level", "chance short", "order value"],
            [[r["item"], r["vendor"] or "", _m(r["quantity"]), r["cases"], _m(r["forecast"]), _p(r["service_level"]),
              _p(r["risk"]["chance_short"]), _m(r["money"]["order_value"], 2)] for r in props[:40]],
            [1.4, 1.0, 0.9, 0.7, 1.0, 0.8, 1.0, 1.1])
    if len(props) > 40:
        d.para(f"The 40 largest of {len(props)} are shown; the CSV download holds every line with its reason.", 8, gray=0.35)
    for r in props[:5]:
        d.para(f"{r['item']}: {r['reason']}", 8)
    g = doc.get("guards")
    if g:                                                  # D6.2 / D6.3 (only in a report built with the checks on)
        lw, ev = g["last_week"], g["evaluation"]
        d.heading("Forecast checks: inactive items and implausible forecasts")
        d.para(f"Settings: inactive after {g['settings']['inactive_weeks']} weeks without a sale; a forecast above "
               f"{g['settings']['plausibility_factor']:g} x the item's largest recorded demand over as many weeks is replaced by the "
               f"seasonal-naive value. Week of {lw['week']}: {lw['inactive_items']} inactive items (no forecast above zero, no "
               f"proposal), {lw['flagged_forecasts']} flagged forecasts. Evaluation window: {ev['inactive_item_decisions']} of "
               f"{ev['item_decisions']} item-decisions inactive (the model had forecast above zero for "
               f"{ev['inactive_item_decisions_model_forecast_above_0']}), {ev['flagged_item_decisions']} flagged.", 8.5)
        ina = pi.get("inactive") or []
        if ina:
            d.para("Inactive items (last week of sales): " + ", ".join(f"{x['item']} ({x['last_sale_week'] or 'never'})" for x in ina[:60])
                   + (f"; and {len(ina) - 60} more in the JSON report." if len(ina) > 60 else "."), 8)
    cs = doc.get("cycle_summary") or {}
    d.heading("Weekly cycle log")
    d.para(f"{cs.get('cycles')} weekly cycles, {cs.get('alerts')} alerts ({cs.get('missing_week_alerts')} missing week, "
           f"{cs.get('cycles_with_level_shift')} cycles with a level-shift flag, {cs.get('cycles_with_coverage_outside_band')} "
           f"with range coverage outside 0.65-0.92; old level-shift check); median items re-forecast {cs.get('median_items_reforecast')}.", 8.5)
    ls = doc.get("level_shift_calibrated")
    if ls:
        d.para(f"Calibrated level-shift check (beside the old one): {cs.get('cycles_with_level_shift_calibrated')} cycles with an "
               f"alert, {cs.get('level_shift_calibrated_group_weeks')} group-weeks, {cs.get('alerts_calibrated')} alerts in all. "
               f"Signal: {ls['signal']}. Threshold: {ls['threshold_rule']}. Alert: {ls['alert_rule']}.", 8)
    d.table(["week", "alerts", "level shift old", "calibrated", "coverage 13 w", "re-forecast", "proposals", "value"],
            [[r["cycle_week"], r["alerts"], r["level_shift_groups_flagged"], r.get("level_shift_calibrated_groups_flagged", ""),
              r["coverage_80_last_13_weeks"], r["items_reforecast"], r["proposals"], _m(r["proposal_value"])] for r in doc["cycle_log"]],
            [1.3, 0.6, 0.9, 0.8, 1.0, 0.9, 0.9, 1.1])
    for n in doc.get("notes") or []:
        d.para("Note: " + n, 8)
    d.para(doc["evidence"], 7.5, gray=0.35)
    return d.bytes()

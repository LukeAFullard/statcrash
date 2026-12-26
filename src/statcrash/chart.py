"""The chart of ``check_claim``: the claim, what the table says about it, and all the numbers around it.

It is written as SVG without any other package. Browsers, Word, PowerPoint and notebooks show it. PNG and PDF need matplotlib.
"""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

BLUE, INK, SOFT, LINE, FAINT, PAPER = "#257de0", "#191919", "#666666", "#a3a3a3", "#d2d2d2", "#ffffff"
GRID = "#ebebeb"
WIDTH, EDGE = 760, 20
# widths of the characters from space to ~ in Helvetica and Arial, in thousandths of the size
WIDTHS = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584,
          556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278,
          469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260,
          334, 584]


def _wide(text, size, bold=False):
    """How many pixels a text takes."""
    return sum(WIDTHS[ord(c) - 32] if 32 <= ord(c) < 127 else 600 if ord(c) < 0x2E80 else 1000 for c in text) * size / 1000 * (1.07 if bold else 1.0)


def _lines(text, size, width, bold=False):
    out = [""]
    for word in text.split():
        longer = f"{out[-1]} {word}".strip()
        if out[-1] and _wide(longer, size, bold) > width:
            out.append(word)
        else:
            out[-1] = longer
    return out


def _corner(zero, y, width):
    """A bar is rounded where the number ends and square at zero."""
    return min(4.0, width / 2, abs(y - zero)) if width >= 6 else 0.0, 1 if y < zero else -1


# --------------------------------------------------------------------------- the picture
@dataclass
class Chart:
    """A picture of lines, bars, dots and words. Notebooks show it; ``save("claim.svg")`` writes it to a file."""

    title: str
    about: str
    width: float = WIDTH
    height: float = 0
    items: list = field(default_factory=list, repr=False)
    boxes: list = field(default_factory=list, repr=False)  # the places that words take

    def line(self, points, color, width=2.0, dash=False, tip=None):
        if len(points) > 1:
            self.items.append(("line", [(float(x), float(y)) for x, y in points], color, width, dash, tip))

    def dot(self, x, y, color, r=4.5):
        self.items.append(("dot", float(x), float(y), r, color))

    def bar(self, x, zero, y, width, color):
        self.items.append(("bar", float(x), float(zero), float(y), float(width), color))

    def text(self, x, y, text, size=12, color=SOFT, anchor="start", bold=False, back=False):
        w = _wide(text, size, bold)
        left = x - (w if anchor == "end" else w / 2 if anchor == "middle" else 0)
        box = (left, y - 0.8 * size, left + w, y + 0.24 * size)
        if back:
            self.items.append(("back", box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1))
        self.items.append(("text", float(x), float(y), text, size, color, anchor, bold))
        self.boxes.append(box)

    def hover(self, x, y, r, tip):
        self.items.append(("hover", float(x), float(y), float(r), tip))

    def svg(self):
        """The picture as SVG."""
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width:g} {self.height:g}" width="{self.width:g}" height="{self.height:g}" '
               'role="img" font-family="Arial, Helvetica, sans-serif">',
               f"<title>{escape(self.title)}</title>", f"<desc>{escape(self.about)}</desc>", f'<rect width="{self.width:g}" height="{self.height:g}" fill="{PAPER}"/>']
        for kind, *v in self.items:
            if kind == "line":
                points, color, width, dash, tip = v
                d = f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" stroke="{color}" stroke-width="{width:g}"'
                d += ' stroke-linejoin="round" stroke-linecap="round"' if not dash else ' stroke-dasharray="6 4"'
                out.append(d + (f"><title>{escape(tip)}</title></polyline>" if tip else "/>"))
            elif kind == "dot":
                x, y, r, color = v
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:g}" fill="{color}" stroke="{PAPER}" stroke-width="2" paint-order="stroke"/>')
            elif kind == "bar":
                x, zero, y, width, color = v
                r, s = _corner(zero, y, width)
                out.append(f'<path d="M{x:.1f},{zero:.1f}V{y + s * r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}H{x + width - r:.1f}Q{x + width:.1f},{y:.1f} '
                           f'{x + width:.1f},{y + s * r:.1f}V{zero:.1f}Z" fill="{color}"/>')
            elif kind == "back":
                a, b, c, d = v
                out.append(f'<rect x="{a:.1f}" y="{b:.1f}" width="{c - a:.1f}" height="{d - b:.1f}" fill="{PAPER}" fill-opacity="0.85"/>')
            elif kind == "text":
                x, y, text, size, color, anchor, bold = v
                out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" fill="{color}"' + (f' text-anchor="{anchor}"' if anchor != "start" else "")
                           + (' font-weight="bold"' if bold else "") + f">{escape(text)}</text>")
            elif kind == "hover":
                x, y, r, tip = v
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="#000" fill-opacity="0"><title>{escape(tip)}</title></circle>')
        return "\n".join(out + ["</svg>"])

    _repr_svg_ = svg

    def __str__(self):
        return f"{self.title}\n(a chart: show it in a notebook, or write it to a file with .save('claim.svg'))"

    def save(self, path):
        """Write the picture to a file: .svg, or .png and .pdf if matplotlib is installed."""
        path = Path(path).expanduser()
        kind = path.suffix.lower()
        if kind == ".svg":
            path.write_text(self.svg(), encoding="utf-8")
        elif kind in (".png", ".pdf"):
            self._matplotlib().savefig(path, dpi=192)
        else:
            raise ValueError(f"cannot write a chart as {path.suffix or 'a file without an ending'}. Use .svg, .png or .pdf")
        return path

    def _matplotlib(self):
        try:
            from matplotlib import font_manager
            from matplotlib.figure import Figure
            from matplotlib.patches import Circle, PathPatch, Rectangle
            from matplotlib.path import Path as Outline
        except ImportError:
            raise ImportError("PNG and PDF need the package matplotlib (pip install matplotlib). SVG and HTML work without it") from None
        have = {f.name for f in font_manager.fontManager.ttflist}
        font = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans") if f in have), "DejaVu Sans")
        shrink = 0.86 if font == "DejaVu Sans" else 1.0  # its letters are wider
        fig = Figure(figsize=(self.width / 96, self.height / 96), facecolor=PAPER)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, self.width), ylim=(self.height, 0))
        ax.axis("off")
        for z, (kind, *v) in enumerate(self.items):
            if kind == "line":
                points, color, width, dash, _ = v
                ax.plot(*zip(*points), color=color, lw=width * 0.75, zorder=z, dashes=(6 / width, 4 / width) if dash else (None, None),
                        solid_capstyle="round", solid_joinstyle="round")
            elif kind == "dot":
                x, y, r, color = v
                ax.add_patch(Circle((x, y), r + 1, color=PAPER, lw=0, zorder=z))
                ax.add_patch(Circle((x, y), r, color=color, lw=0, zorder=z + 0.5))
            elif kind == "bar":
                x, zero, y, width, color = v
                r, s = _corner(zero, y, width)
                corners = [(x, zero), (x, y + s * r), (x, y), (x + r, y), (x + width - r, y), (x + width, y), (x + width, y + s * r), (x + width, zero), (x, zero)]
                ax.add_patch(PathPatch(Outline(corners, [1, 2, 3, 3, 2, 3, 3, 2, 79]), color=color, lw=0, zorder=z))
            elif kind == "back":
                a, b, c, d = v
                ax.add_patch(Rectangle((a, b), c - a, d - b, color=PAPER, alpha=0.85, lw=0, zorder=z))
            elif kind == "text":
                x, y, text, size, color, anchor, bold = v
                ax.text(x, y, text.replace("$", r"\$"), size=size * 0.75 * shrink, color=color, ha={"start": "left", "middle": "center", "end": "right"}[anchor],
                        va="baseline", weight="bold" if bold else "normal", family=font, zorder=z)
        return fig


# --------------------------------------------------------------------------- one panel
def _ticks(low, high, most=5):
    """Round numbers that cover the stretch."""
    if not high > low:
        high = low + 1
    raw = (high - low) / most
    step = 10.0 ** math.floor(math.log10(raw))
    step *= next(m for m in (1, 2, 5, 10) if m * step >= raw * (1 - 1e-9))
    return [float(f"{i * step:.12g}") for i in range(math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9) + 1)], step


def _tick_words(ticks, step, percent):
    top = max(map(abs, ticks), default=0)
    unit, word = next((u for u in ((1e12, "T"), (1e9, "B"), (1e6, "M")) if top >= u[0]), (1e3, "K") if top >= 1e4 else (1, ""))
    digits = max(0, -math.floor(math.log10(step / unit) + 1e-9)) if step < unit else 0
    return [(_minus(f"{t / unit:,.{digits}f}") + word if t else "0") + ("%" if percent else "") for t in ticks]


def _minus(text):
    """-3 with a real minus sign."""
    return re.sub(r"(?<![\w-])-(?=[\d.])", "\u2212", text)


class Panel:
    """A plot with one scale up and time across."""

    def __init__(self, chart, top, height, span, low, high, heading, percent=False, keys=(), months=False, zero=True):
        self.chart, self.top, self.bottom = chart, top, top + height
        c = chart
        c.text(EDGE, top - 14, heading, 13, INK, bold=True)
        x = EDGE + _wide(heading, 13, True) + 18
        for color, width, dash, words in keys:  # what the lines are
            if x + 30 + _wide(words, 12) > c.width - EDGE:
                break
            c.line([(x, top - 18), (x + 22, top - 18)], color, width, dash)
            c.text(x + 28, top - 14, words, 12)
            x += 28 + _wide(words, 12) + 16
        if high - low <= 1e-9 * max(abs(low), abs(high)):  # one number all the time
            low = high = (low + high) / 2
        pad = 0.08 * (high - low) or abs(high) * 0.1 or 1.0
        whole = low >= 0 and zero and low < 0.6 * high  # start at zero, unless that would flatten everything
        self.low = 0.0 if whole else low - pad
        self.high = high + max(pad, 26 / height * (high + pad - self.low))  # room for words above the highest point
        ticks, step = _ticks(self.low, self.high)
        words = _tick_words(ticks, step, percent)
        self.cut = low >= 0 and not whole and zero
        self.left, self.right = EDGE + max((_wide(w, 11) for w in words), default=20) + 8, c.width - EDGE - 6
        self.span = span if span[1] > span[0] else (span[0] - 0.5, span[1] + 0.5)
        for t, w in zip(ticks, words):
            y = self.y(t)
            c.line([(self.left, y), (self.right, y)], LINE if t == 0 else GRID, 1)
            c.text(self.left - 8, y + 4, w, 11, anchor="end")
        self._years(months)
        if self.cut:
            c.text(c.width - EDGE, self.bottom + 34, "The scale does not start at zero.", 11, anchor="end")

    def _years(self, months):
        a, b = self.span
        c = self.chart
        if months and b - a <= 2.6:
            from .reading import MONTHS

            first, last = math.ceil(12 * a - 1e-6), math.floor(12 * b + 1e-6)
            step = next(k for k in (1, 2, 3, 6, 12) if (last - first) / k * 62 <= self.right - self.left or k == 12)
            marks = [(k / 12, f"{MONTHS[k % 12].capitalize()[:3]} {k // 12}") for k in range(first, last + 1) if k % step == 0]
        else:
            most = max(1, int((self.right - self.left) / 52))
            step = next((k for k in (1, 2, 5, 10, 20, 50, 100, 200, 500) if (b - a) / k <= most), 1000)
            marks = [(k, str(k)) for k in range(math.ceil(a - 1e-6), math.floor(b + 1e-6) + 1) if k % step == 0]
        for t, w in marks:
            half = _wide(w, 11) / 2
            c.text(min(max(self.x(t), EDGE + half), c.width - 6 - half), self.bottom + 18, w, 11, anchor="middle")

    def x(self, t):
        return self.left + 8 + (t - self.span[0]) / (self.span[1] - self.span[0]) * (self.right - self.left - 16)

    def y(self, v):
        return self.bottom - (v - self.low) / (self.high - self.low) * (self.bottom - self.top)

    def series(self, t, y, color, width=2.0, dash=False, tip=None):
        """A line, dashed where years are missing and cut off at the edges of the panel."""
        at = [i for i, v in enumerate(y) if math.isfinite(v)]
        for i, j in zip(at, at[1:]):
            if j > i + 1 and not dash:
                self.series([t[i], t[j]], [y[i], y[j]], color, min(width, 1.5), True, tip)
        piece, last = [], None
        for a, v in zip(t, y):
            if not math.isfinite(v):
                self._piece(piece, color, width, dash, tip)
                piece, last = [], None
                continue
            if last is not None:
                p, q = last
                inside = [k for k in (0.0, *sorted((edge - q) / (v - q) for edge in (self.low, self.high) if v != q and 0 < (edge - q) / (v - q) < 1), 1.0)]
                for k, m in zip(inside, inside[1:]):  # the parts between the edges
                    middle = q + (k + m) / 2 * (v - q)
                    ends = [(p + s * (a - p), q + s * (v - q)) for s in (k, m)]
                    if self.low <= middle <= self.high:
                        piece += ends if not piece else ends[1:]
                    else:
                        self._piece(piece, color, width, dash, tip)
                        piece = []
            last = (a, v)
        self._piece(piece, color, width, dash, tip)

    def _piece(self, piece, color, width, dash, tip):
        self.chart.line([(self.x(a), self.y(v)) for a, v in piece], color, width, dash, tip)

    def level(self, v, a, b, color=SOFT, width=1.5):
        self.chart.line([(self.x(a), self.y(v)), (self.x(b), self.y(v))], color, width, True)

    def label(self, t, v, text, bold=False):
        """Words next to a point, where they cover the least."""
        c, size, text = self.chart, 12, _minus(text)
        x, y, w = self.x(t), min(max(self.y(v), self.top), self.bottom), _wide(text, size, bold)
        lines = [i for i in c.items if i[0] == "line" and i[3] >= 1.5]
        near = []
        for _, points, *_rest in lines:
            for (x0, y0), (x1, y1) in zip(points, points[1:]):
                if max(x0, x1) < x - w - 40 or min(x0, x1) > x + w + 40:
                    continue
                n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 4))
                near += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n + 1)]
        near = np.array(near) if near else np.zeros((0, 2))
        dots = np.array([(i[1], i[2]) for i in c.items if i[0] == "dot"] or np.zeros((0, 2)))
        bars = [(i[1] - 1, min(i[2], i[3]) - 1, i[1] + i[4] + 1, max(i[2], i[3]) + 1) for i in c.items if i[0] == "bar"]
        best = None
        for far in (0, 10, 22, 36, 52):
            for side in (-1, 1, 0):
                for shift in (0, -0.5, 0.5, -0.25, 0.25) if side else (-1, 1):
                    left, base = x - w / 2 + shift * (w + 4), y + (-10 - far if side < 0 else 19 + far)
                    if not side:  # at the same height
                        left, base = x - w - 10 - far if shift < 0 else x + 10 + far, y + 4
                    left = min(max(left, self.left + 2), c.width - 12 - w)
                    box = (left - 2, base - 0.8 * size - 1, left + w + 2, base + 0.24 * size + 1)
                    cost = 0.35 * far + 2 * abs(shift)
                    cost += sum(3.0 for p in near if box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]) if len(near) else 0
                    cost += sum(60.0 for p in dots if box[0] - 5 <= p[0] <= box[2] + 5 and box[1] - 5 <= p[1] <= box[3] + 5)
                    cost += sum(40.0 for o in bars if o[0] < box[2] and box[0] < o[2] and o[1] < box[3] and box[1] < o[3])
                    cost += sum(400.0 for o in c.boxes if o[0] < box[2] and box[0] < o[2] and o[1] < box[3] and box[1] < o[3])
                    cost += 300.0 * (box[1] < self.top - 9) + 300.0 * (box[3] > self.bottom + 2)
                    if best is None or cost < best[0]:
                        best = (cost, left, base)
        cost, left, base = best
        if cost >= 400 and not bold:
            return  # no room: the browser shows it when the pointer rests on the point
        c.text(left, base, text, size, INK, bold=bold, back=True)

    def bars(self, t, y, special, width):
        zero = self.y(0)
        for a, v in zip(t, y):
            if math.isfinite(v):
                self.chart.bar(self.x(a) - width / 2, zero, self.y(v), width, BLUE if a in special else FAINT if width < 3 else LINE)

    def tips(self, t, y, words):
        """What a browser shows when the pointer rests on a point."""
        n = len(t)
        if n <= 1200:
            r = max(3.0, min(14.0, (self.right - self.left) / max(1, n) / 2))
            for a, v, w in zip(t, y, words):
                if math.isfinite(v) and self.low <= v <= self.high:
                    self.chart.hover(self.x(a), self.y(v), r, w)


# --------------------------------------------------------------------------- the chart of a claim
def claim_chart(rep):
    """The series with the claim marked in it, and the other regions or groups if the table has them."""
    from . import claims_report as R

    c, s = rep.claim, rep.series
    result = R._result(rep)
    chart = Chart(f"The claim: {c.text}", result)
    y = 34.0
    for line in _lines(f"The claim: \u201c{c.text}\u201d", 14, WIDTH - 2 * EDGE):
        chart.text(EDGE, y, line, 14, SOFT)
        y += 20
    y += 5
    for line in _lines(result, 17, WIDTH - 2 * EDGE, True):  # larger than the claim: this is what a reader should remember
        chart.text(EDGE, y, line, 17, INK, bold=True)
        y += 23
    y += 24
    per = {"year": 1, "quarter": 4, "month": 12}[s.step]
    t = (s.first + s.every * np.arange(len(s.y))) / per
    changes = rep.values is not None and "lag" in rep.record and (c.kind == "record" and c.of == "change" or c.kind == "first" and c.level is None)
    y = (_change_panel if changes else _series_panel)(rep, chart, t, y, R)
    g = rep.group
    if g is not None and g.lines and c.kind in ("change", "flat", "level"):
        y = _group_panel(rep, chart, t, y + 48, R)
    chart.height = float(math.ceil(y + 14))
    return chart


def _series_panel(rep, chart, t, top, R):
    c, s = rep.claim, rep.series
    b, e = rep.start, rep.end
    later = [(int(k), v) for k, v in rep.later if k.isdigit()]
    y = np.asarray(s.y, float)
    marked = b is not None and e is not None and rep.values is not None and c.kind != "level"
    extra = [v for _, v in later] + ([c.level] if c.kind == "first" and c.level is not None else [])
    seen = np.r_[y[np.isfinite(y)], extra]
    span = (t[0], max(t[-1], later[-1][0] if later else t[-1]))
    keys = []
    part = marked and (b > 0 or e < len(y) - 1 or later)
    if part:
        keys.append((BLUE, 2.5, False, "the stretch in the claim"))
    around = rep.record.get("around") if marked and rep.start_year in ("decides", "helps", "hurts") and c.kind == "change" else None
    if around:
        keys.append((SOFT, 1.5, True, f"average of {around[0]} to {around[1]}"))
    if later:
        keys.append((FAINT, 2, False, "after the claim"))
    each = f", each {s.label(0).split()[0]}" if s.step != "year" and s.word == "year" and s.roll == 1 else ""  # one month of every year
    p = Panel(chart, top, 250, span, float(seen.min()), float(seen.max()), s.name[:1].upper() + s.name[1:] + each, percent=bool(c.percent), keys=keys, months=s.step != "year")
    full = np.isfinite(y)
    if part or not marked:
        p.series(t, y, LINE if marked or c.kind == "level" and rep.values else BLUE)
    if later:
        p.series([t[-1]] + [k for k, _ in later], [y[-1]] + [v for _, v in later], FAINT)
    if marked:
        p.series(t[b: e + 1], y[b: e + 1], BLUE, 2.5)
    alone = [i for i in np.flatnonzero(full) if not ((i > 0 and full[i - 1]) or (i + 1 < len(y) and full[i + 1]))]
    for i in alone:  # a year between two gaps
        chart.dot(p.x(t[i]), p.y(y[i]), BLUE if marked and b <= i <= e else LINE, 3)
    percent = "%" if c.percent else ""
    if c.kind == "first" and c.level is not None:
        p.level(c.level, span[0], span[1])
    if around:
        lo, hi = (next(i for i in range(len(y)) if s.label(i) == k) for k in around)
        p.level(float(y[lo: hi + 1].mean()), t[lo] - 0.4 * (t[1] - t[0]), t[hi] + 0.4 * (t[1] - t[0]))
    labels = []
    if rep.values is not None and e is not None:
        now = rep.values[1]
        text = f"{s.label(e)}: {R._n(now, rep.values[0])}{percent}"
        if c.kind in ("change", "flat") and rep.values[0] is not None:
            x = rep.values[0]
            unit = R._unit(rep)
            text += f", {R._change(100 * (now / x - 1) if unit == 'percent' and x > 0 else now - x, unit if x > 0 else 'number')}"
            labels.append((t[b], x, f"{s.label(b)}: {R._n(x, now)}{percent}", False))
        elif c.kind == "record" and rep.record.get("best"):
            when, best = rep.record["best"]
            i = next(i for i in range(len(y)) if s.label(i) == when)
            p.level(now, t[min(b, e)], t[e])
            labels.append((t[i], best, f"{when}: {R._n(best, now)}{percent}", False))
        elif c.kind == "run":
            x = float(y[b])
            labels.append((t[b], x, f"{s.label(b)}: {R._n(x, now)}{percent}", True))
        labels.insert(0, (t[e], now, text, True))
        against = rep.record.get("breaks", []) if c.kind == "run" and rep.number == "wrong" else rep.record.get("others", [])[-1:] if c.kind == "first" else []
        for i in [i for i in range(len(y)) if s.label(i) in against and i not in (b, e)][-1:]:  # what makes the claim wrong
            labels.append((t[i], float(y[i]), f"{s.label(i)}: {R._n(y[i], now)}{percent}", False))
        labels = [k for k in labels if math.isfinite(k[1])]
        for a, v, _, main in reversed(labels):
            chart.dot(p.x(a), p.y(v), BLUE if main or c.kind not in ("record", "run", "first") else SOFT)
        for a, v, words, main in labels:
            p.label(a, v, words, a == t[e])
        if c.kind == "first" and c.level is not None:
            p.label(t[0], c.level, f"{R._n(c.level)}{percent}")
    p.tips(t, y, [_minus(f"{s.label(i)}: {R._n(v)}{percent}") for i, v in enumerate(y)])
    return p.bottom + (34 if p.cut else 20)


def _change_panel(rep, chart, t, top, R):
    """The changes from one year to the next, for "the biggest fall since 2008"."""
    from .claims import _moves

    c, s, e = rep.claim, rep.series, rep.end
    lag = rep.record["lag"]
    move, share = _moves(s.y, lag)
    percent = share is not None and (rep.record.get("unit") == "percent" or c.kind == "first" and not c.percent)
    y = share if percent else move
    seen = y[np.isfinite(y)]
    unit = "percent" if percent else "points" if c.percent else "number"
    step = {1: s.word, s.in_year: "year"}.get(lag, f"{lag} {s.word}s")
    p = Panel(chart, top, 250, (t[lag], t[-1]), min(0.0, float(seen.min())), max(0.0, float(seen.max())),
              f"Change of {s.name} from one {step} to the next", percent=percent, months=s.step != "year", zero=False)
    width = max(0.7, min(24.0, 0.76 * (p.right - p.left) / max(1, len(y) - lag)))
    p.bars(t, y, {t[e]}, width)
    found = rep.record.get("found", {}).get("percent" if percent else "number")
    p.label(t[e], y[e], f"{s.label(e)}: {R._change(y[e], unit)}", True)
    if found and np.isfinite(found["best"][1]) and found["best"][1] * y[e] > 0:
        i = next(i for i in range(len(y)) if s.label(i) == found["best"][0])
        p.label(t[i], y[i], f"{found['best'][0]}: {R._change(y[i], unit)}")
    elif rep.record.get("others"):  # "the first rise since 2019", but there was one before
        i = next(i for i in range(len(y)) if s.label(i) == rep.record["others"][-1])
        p.label(t[i], y[i], f"{s.label(i)}: {R._change(y[i], unit)}")
    p.tips(t, y, [f"{s.label(i)}: {R._change(v, unit)}" if math.isfinite(v) else "" for i, v in enumerate(y)])
    return p.bottom + 20


def _group_panel(rep, chart, t, top, R, most=150):
    """All regions together: how far each one went since the start of the claim, or where they stand."""
    c, s, g = rep.claim, rep.series, rep.group
    b, e = (0, rep.end) if c.kind == "level" else (rep.start, rep.end)
    unit = R._unit(rep)
    since = c.kind != "level"
    percent = since and unit == "percent"
    Y = {k: np.asarray(v, float)[b: e + 1] for k, v in g.lines.items()}
    if since:
        with np.errstate(all="ignore"):
            Y = {k: 100 * (y / y[0] - 1) if percent else y - y[0] for k, y in Y.items() if not percent or y[0] > 0}
    if g.name not in Y:
        return top - 48
    at = t[b: e + 1]
    order = [r[0] for r in g.rows if r[0] in Y and r[0] != g.name]
    shown = order if len(order) <= most else [order[i] for i in np.unique(np.linspace(0, len(order) - 1, most).round().astype(int))]
    raw = np.array([np.asarray(v, float)[b: e + 1] for v in g.lines.values()])
    whole = np.isfinite(raw).all(axis=0)  # an average only where all have a number
    mean = np.where(whole, np.nan_to_num(raw).mean(axis=0), np.nan)
    if since:
        mean = 100 * (mean / mean[0] - 1) if percent else mean - mean[0]
    mine = Y[g.name]
    everything = np.concatenate([Y[k][np.isfinite(Y[k])] for k in shown] + [mine[np.isfinite(mine)]])
    low, high = np.quantile(everything, [0.01, 0.99])  # a tiny region that went up a hundredfold must not flatten the others
    must = np.r_[mine[np.isfinite(mine)], mean[np.isfinite(mean)]]
    room = 0.4 * (high - low)
    low = min(must.min(), everything.min() if everything.min() >= low - room else low)
    high = max(must.max(), everything.max() if everything.max() <= high + room else high)
    others = f"the {len(order)} other {g.words}" if len(order) > 1 else order[0] if order else ""
    if len(shown) < len(order):
        others = f"{len(shown)} of the {len(order)} other {g.words}"
    keys = [(BLUE, 2.5, False, g.name), (FAINT if len(shown) > 12 else LINE, 1.4, False, others)] + ([(SOFT, 1.5, True, f"average of all {g.n}")] if g.n > 2 else [])
    p = Panel(chart, top, 250, (at[0], at[-1]), float(low), float(high), f"Change since {s.label(b)}" if since else f"All {g.words}", percent=percent, keys=keys,
              months=s.step != "year")
    said = {r[0]: r for r in g.rows}
    for k in shown:
        words = f"{k}: {R._change(said[k][3], unit) if since else _minus(R._n(said[k][2]))}" if math.isfinite(said[k][3]) else k
        p.series(at, Y[k], FAINT if len(shown) > 12 else LINE, 1.0 if len(shown) > 12 else 1.4, tip=words)
    if g.n > 2:
        p.series(at, mean, SOFT, 1.5, dash=True)
    p.series(at, mine, BLUE, 2.5)
    chart.dot(p.x(at[-1]), p.y(mine[-1]), BLUE)
    p.label(at[-1], mine[-1], f"{g.name}: {R._change(mine[-1], unit) if since else R._n(mine[-1])}", True)
    if g.n > 2 and math.isfinite(mean[-1]):
        p.label(at[-1], mean[-1], f"average: {R._change(mean[-1], unit) if since else R._n(mean[-1])}")
    gone = sum(bool((Y[k][np.isfinite(Y[k])] > p.high).any() or (Y[k][np.isfinite(Y[k])] < p.low).any()) for k in shown)
    if gone:
        chart.text(EDGE, p.bottom + 34, f"{gone} {g.words if gone > 1 else g.word} {'go' if gone > 1 else 'goes'} beyond the edge of the chart.", 11)
    return p.bottom + (34 if p.cut or gone else 20)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ margin: 0; background: #fff; color: #191919; font-family: Arial, Helvetica, sans-serif; }}
main {{ max-width: 860px; margin: 0 auto; padding: 24px 16px; }}
svg {{ width: 100%; max-width: 760px; height: auto; }}
pre {{ font: 13px/1.5 Consolas, Menlo, "DejaVu Sans Mono", monospace; overflow-x: auto; border-top: 1px solid #ebebeb; padding-top: 16px; }}
</style>
</head>
<body>
<main>
{svg}
<pre>{text}</pre>
</main>
</body>
</html>
"""


def save_claim(rep, path):
    """The report as a page (.html) or as text (.txt), or only its chart (.svg, .png, .pdf)."""
    path = Path(path).expanduser()
    kind = path.suffix.lower()
    if kind in (".html", ".htm"):
        path.write_text(PAGE.format(title=escape(rep.claim.text), svg=claim_chart(rep).svg(), text=escape(rep.text())), encoding="utf-8")
    elif kind == ".txt":
        path.write_text(rep.text() + "\n", encoding="utf-8")
    elif kind in (".svg", ".png", ".pdf"):
        claim_chart(rep).save(path)
    else:
        raise ValueError(f"cannot write a report as {path.suffix or 'a file without an ending'}. Use .html for the whole report, or .svg, .png or .pdf for the chart")
    return path


__all__ = ["Chart", "claim_chart", "save_claim"]

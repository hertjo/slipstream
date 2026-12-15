"""The small figures beside the paper's text, drawn with Splinx at print size: paper/figures/render.sh [name ...]

Every figure is drawn at the width it is printed at (150 pt beside the text, 420 pt for the system diagram
that spans it), so a size written here is the size on paper. All of them follow the one design system below;
no figure function sets a type size, stroke weight or colour of its own.
Writes paper/figures/<name>.pdf; PREVIEW=<dir> also writes a PNG. Real numbers come from pq.json (record.py)
and from the paper's own formulas.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from splinx import draw as sx
from splinx import tex as sxtex

HERE = os.path.dirname(os.path.abspath(__file__))

# ================================================================ the design system
W = 150.0                      # figure width in points = printed width

# Type: Computer Modern, two sizes and nothing else.
S, SM = 7.0, 6.0               # labels; ticks, chips and secondary labels

# Strokes: three weights.
HAIR, LINE, BOLD = 0.4, 0.7, 1.2      # grids and ticks; outlines, links, axes; data curves and kept paths
DASHED = [2.0, 1.5]                   # the one dash pattern
DOTTED = [0.1, 1.8]                   # reference lines (round caps make the dots)
E = LINE / 2                          # boxes are inset by half their stroke so the page edge never clips them

# Geometry on a 2 pt grid.
R = 2.0                        # corner radius of every box
PAD = 4.0                      # inner padding of boxes
GAP = 2.0                      # gap between an arrow and the box it leaves or reaches
CHIP_H, CHIP_PAD = 10.0, 3.0   # token chips
LINK = 5.0                     # distance between chips in a row
DOT = 1.5                      # radius of a marker on a curve
SW_W, SW_H = 6.0, 5.0          # legend swatch
TICK = 2.0                     # tick length; tick labels sit 1.5 pt beyond it
YL = 26.0                      # left edge of every plot area (room for tick labels and a rotated axis label)

# Colour, by role. The same quantity has the same colour in every figure and in the README animation.
NAVY = "#0500B5"               # ink; kept mass min(p, q); kept tokens; the main curve
CHIP = "#6762D0"               # a drafted token; the draft's side
VIOLET = "#6B67EE"             # links and secondary outlines
BOX_FILL, BOX_EDGE = "#EDECFF", "#635FED"      # a box
CYAN_FILL, CYAN_EDGE = "#C5EEFF", "#1EAAF3"    # the target's side: its weights, its own token
MINT = "#7FE5C1"               # the residual (p - q)+
EXCESS = "#B9B5F8"             # the draft's excess (q - p)+; a rejected draft
TEAL = "#50B2D7"               # the second series where two are compared
SERIES = ["#6B67EE", "#93BDF8", "#50B2D7", "#7FE5C1"]
TXT = "#333333"
GRID, AXIS, REF = "#DEDEDE", "#262626", "#444444"
PAPER = "#FFFFFF"

sxtex.set_preamble(r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}\usepackage{amsmath,amssymb,graphicx}
\begin{document}
""")


# ---------------------------------------------------------------- text
def rm(s):
    return r"\textrm{" + s + "}"


def label(s, x, y, size=SM, color=TXT, anchor="left"):
    """Plain words; y is the baseline."""
    return sx.tex(rm(s), x, y, size, color, anchor=anchor)


def math_(s, x, y, size=SM, color=TXT, anchor="left"):
    return sx.tex("$" + s + "$", x, y, size, color, anchor=anchor)


def wid(s, size=SM, is_math=False):
    return sx.texw(("$" + s + "$") if is_math else rm(s), size)


def mid(yc, size=SM):
    """The baseline that centres a line of text on yc. Using the font's cap height, not each word's own box,
    keeps the baselines of 'sky' and 'appears' level."""
    return yc + 0.34 * size


def fade(color, t):
    return sx.lerp_color(color, PAPER, t)


# ---------------------------------------------------------------- shapes
def box(x, y, w, h, cyan=False):
    fill, edge = (CYAN_FILL, CYAN_EDGE) if cyan else (BOX_FILL, BOX_EDGE)
    sx.rect(x, y, w, h, radius=R, fill=fill, stroke=edge, width=LINE)


def panel(x, y, w, h, title):
    """A zoom level of a system diagram: a pale frame with its title inside."""
    sx.rect(x, y, w, h, radius=R, fill=fade(BOX_FILL, 0.55), stroke=BOX_EDGE, width=LINE)
    if title:
        label(title, x + PAD + 2, y + 11, S, NAVY)


def part(name, x, y, w, h, fill=BOX_FILL, edge=BOX_EDGE):
    """A component inside a panel, its name centred."""
    sx.rect(x, y, w, h, radius=R, fill=fill, stroke=edge, width=LINE)
    if name:
        label(name, x + w / 2, mid(y + h / 2), SM, NAVY, anchor="center")


def named_box(name, x, y, w, h, cyan=False, size=S, is_math=False):
    box(x, y, w, h, cyan)
    (math_ if is_math else label)(name, x + w / 2, mid(y + h / 2, size), size, NAVY, anchor="center")


def head_tag(x, yc, name="head", h=12.0):
    """The draft head, wherever it appears: a solid rounded tag. Returns its width."""
    w = wid(name, SM) + 2 * PAD
    sx.rect(x, yc - h / 2, w, h, radius=R, fill=CHIP, stroke=None)
    label(name, x + w / 2, mid(yc), SM, PAPER, anchor="center")
    return w


def target_pass(x, y, w, h, name="p", is_math=True):
    """One pass of the target, wherever it appears: a cyan box."""
    named_box(name, x + E, y, w - 2 * E, h, cyan=True, size=SM, is_math=is_math)


def chip_w(word):
    return wid(word, SM) + 2 * CHIP_PAD


def chip(word, x, yc, kind="draft"):
    """A token, left edge x, centred on yc. root: given; draft: proposed; kept: a draft the target kept;
    rejected: a draft it did not; target: the target's own token. Returns the width."""
    w = chip_w(word)
    top = yc - CHIP_H / 2
    if kind == "target":
        sx.rect(x + E, top + E, w - 2 * E, CHIP_H - 2 * E, fill=CYAN_FILL, stroke=CYAN_EDGE, width=LINE)
        ink = NAVY
    elif kind == "rejected":
        sx.rect(x, top, w, CHIP_H, fill=fade(EXCESS, 0.55), stroke=None)
        ink = CHIP
    else:
        sx.rect(x, top, w, CHIP_H, fill={"root": NAVY, "draft": CHIP, "kept": NAVY}[kind], stroke=None)
        ink = PAPER
    label(word, x + w / 2, mid(yc), SM, ink, anchor="center")
    return w


def arrow(x0, y0, x1, y1, color=NAVY, w=LINE, dash=None):
    """A straight arrow whose tip is exactly (x1, y1). The head grows with the stroke; the shaft stops inside
    the head so its square end never shows past the point."""
    L = 3.0 + 2.2 * w
    half = 0.36 * L
    d = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    bx, by = x1 - L * ux, y1 - L * uy
    sx.line(x0, y0, x1 - 0.8 * L * ux, y1 - 0.8 * L * uy, stroke=color, width=w, dash=dash)
    sx.poly([(x1, y1), (bx - half * uy, by + half * ux), (x1 - 0.8 * L * ux, y1 - 0.8 * L * uy),
             (bx + half * uy, by - half * ux)], closed=True, fill=color, stroke=None)


def link(x0, y0, x1, y1, color=VIOLET, w=LINE, dash=None):
    """A link between two tokens: leaves and arrives horizontally."""
    if abs(y1 - y0) < 0.01:
        sx.line(x0, y0, x1, y1, stroke=color, width=w, dash=dash)
        return
    xm = (x0 + x1) / 2
    ts = np.linspace(0, 1, 24)
    pts = [((1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * xm + 3 * (1 - t) * t ** 2 * xm + t ** 3 * x1,
            (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y0 + 3 * (1 - t) * t ** 2 * y1 + t ** 3 * y1) for t in ts]
    sx.poly(pts, stroke=color, width=w, fill=None, dash=dash)


def legend(items, x=0.0, y=0.0):
    """Swatches with math labels in one row, starting at the figure's left edge. items: (fill, latex)."""
    for fill, name in items:
        sx.rect(x, y, SW_W, SW_H, fill=fill, stroke=None)
        x += SW_W + 2.5 + math_(name, x + SW_W + 2.5, y + SW_H - 0.4, SM, TXT) + 8


def write(name, draw, width=W):
    """Draw on a tall page to find the content's height, then at exactly that height with the layout check."""
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        box_ = {}
        sx.single(name, width, 1000, lambda: box_.update(y=draw()))
        H = math.ceil(box_["y"])

        def final():
            draw()
            issues = sx.check(scale=1.0, min_pt=5.5)
            if issues:
                raise SystemExit(f"{name}: layout check failed\n  " + "\n  ".join(issues))

        sx.single(name, width, H, final)
        pdf = os.path.join(tmp, name + ".pdf")
        subprocess.run(["cp", pdf, os.path.join(HERE, name + ".pdf")], check=True)
        if os.environ.get("PREVIEW"):
            subprocess.run(["pdftoppm", "-r", "400", "-png", "-singlefile", pdf,
                            os.path.join(os.environ["PREVIEW"], name)], check=True)
    print("wrote paper/figures/" + name + ".pdf")


class Axes:
    """A small plot: hairline grid, an L-shaped frame, ticks outside. Every plot uses the same offsets."""

    def __init__(self, y, h, xlim, ylim, xticks, yticks, xlabel=None, ylabel=None, x=YL, right=4.0,
                 ylabel_upright=False, width=W):
        w = width - right - x
        self.x, self.y, self.w, self.h, self.xlim, self.ylim = x, y, w, h, xlim, ylim
        xticks = [t if isinstance(t, tuple) else (t, f"${t:g}$") for t in xticks]
        yticks = [t if isinstance(t, tuple) else (t, f"${t:g}$") for t in yticks]
        for v, _ in xticks:
            sx.line(self.X(v), y, self.X(v), y + h, stroke=GRID, width=HAIR)
        for v, _ in yticks:
            sx.line(x, self.Y(v), x + w, self.Y(v), stroke=GRID, width=HAIR)
        sx.line(x, y, x, y + h, stroke=AXIS, width=LINE)
        sx.line(x - E, y + h, x + w, y + h, stroke=AXIS, width=LINE)
        for v, s in xticks:
            sx.line(self.X(v), y + h, self.X(v), y + h + TICK, stroke=AXIS, width=HAIR)
            if s:                                                   # a group axis writes its own labels
                sx.tex(s, self.X(v), y + h + TICK + 1.5 + 0.68 * SM, SM, TXT, anchor="center")
        for v, s in yticks:
            sx.line(x - TICK, self.Y(v), x, self.Y(v), stroke=AXIS, width=HAIR)
            sx.tex(s, x - TICK - 1.5, mid(self.Y(v)), SM, TXT, anchor="right")
        if xlabel:
            sx.tex(xlabel, x + w / 2, self.bottom - 2.0, S, TXT, anchor="center")
        if ylabel and ylabel_upright:
            sx.tex(ylabel, 2, mid(y + h / 2, S), S, TXT)
        elif ylabel:
            sx.tex(r"\rotatebox{90}{" + ylabel + "}", 4.5, y + h / 2, S, TXT, anchor="center", valign="middle")

    @property
    def bottom(self):
        """The y where a plot with an x label ends."""
        return self.y + self.h + TICK + 1.5 + SM + 10.0

    def X(self, v):
        a, b = self.xlim
        return self.x + (v - a) / (b - a) * self.w

    def Y(self, v):
        a, b = self.ylim
        return self.y + self.h - (v - a) / (b - a) * self.h

    def curve(self, pts, color=NAVY):
        sx.poly([(self.X(a), self.Y(b)) for a, b in pts], stroke=color, width=BOLD, fill=None, cap="round")

    def hline(self, v):
        sx.line(self.x, self.Y(v), self.x + self.w, self.Y(v), stroke=REF, width=LINE, dash=DOTTED, cap="round")

    def vline(self, v):
        sx.line(self.X(v), self.y, self.X(v), self.y + self.h, stroke=REF, width=LINE, dash=DOTTED, cap="round")


def pq():
    return json.load(open(os.path.join(HERE, "pq.json")))


def pick(rows, tail):
    return next(r for r in rows if r["context"].endswith(tail))


# ================================================================ 1. how a model is served
FW = 420.0                     # the full text width, for the one figure that spans it


def fig_system():
    """Serving at three scales, each a zoom into the one before: the cluster, one node, one GPU during one
    decode step. Numbers are appendix A's for Qwen3-8B on an H100."""
    H = 138.0
    ax0, aw = E, 104.0                      # cluster
    bx0, bw_ = 124.0, 132.0                 # node
    cx0, cw = 276.0, FW - E - 276.0         # GPU

    # ---------------------------------------------------------- the cluster
    panel(ax0, E, aw, H - 2 * E, "serving cluster")
    ys = [41.0, 67.0, 93.0]
    for y in ys:                                                    # clients
        part("", ax0 + 6, y - 5, 12, 10, fill=PAPER)
        arrow(ax0 + 18 + GAP, y, ax0 + 30 - GAP, 67 + (y - 67) * 0.3)
    label("clients", ax0 + 6, 29, SM, TXT)
    part("router", ax0 + 30, 53, 28, 28)
    label("load balancing,", ax0 + 44, 93, SM, TXT, anchor="center")
    label("cache-aware", ax0 + 44, 100.5, SM, TXT, anchor="center")
    rx, rw, rh = ax0 + 74, 24.0, 18.0
    for y in ys:                                                    # replicas, each with its GPUs
        arrow(ax0 + 58 + GAP, 67 + (y - 67) * 0.3, rx - GAP, y)
        part("", rx, y - rh / 2, rw, rh, fill=PAPER)
        for k in range(2):
            sx.rect(rx + 4.5 + k * 8.5, y - 3.25, 6.5, 6.5, fill=CHIP, stroke=None)
    label("replicas", rx + rw, 29, SM, TXT, anchor="right")
    yb = 119.0                                                      # tokens stream back
    sx.poly([(rx + rw / 2, ys[2] + rh / 2 + GAP), (rx + rw / 2, yb), (ax0 + 12, yb), (ax0 + 12, ys[2] + 12)],
            stroke=CYAN_EDGE, width=LINE, fill=None, dash=DASHED)
    arrow(ax0 + 12, ys[2] + 13, ax0 + 12, ys[2] + 5 + GAP, color=CYAN_EDGE)
    label("tokens", ax0 + 50, yb + 8.5, SM, TXT, anchor="center")
    for k in range(3):
        sx.rect(ax0 + 40 + k * 8, yb - 2.5, 5, 5, fill=CYAN_FILL, stroke=CYAN_EDGE, width=HAIR)

    # ---------------------------------------------------------- one node
    panel(bx0, E, bw_, H - 2 * E, "one node")
    hx, hw = bx0 + 6, bw_ - 12
    part("", hx, 20, hw, 54, fill=PAPER)
    label("CPU host", hx + PAD, 29, SM, TXT)
    mw, mh = 36.0, 12.0
    part("tokenizer", hx + PAD, 34, mw, mh)
    part("scheduler", hx + hw - PAD - mw, 34, mw, mh)
    part("sampler", hx + PAD, 56, mw, mh)
    qx = hx + hw / 2 - 9                                            # the request queue
    for k in range(4):
        sx.rect(qx + k * 4.8, 36, 3.6, 8, fill=CHIP, stroke=None)
    label("queue", hx + hw / 2, 52.5, SM, TXT, anchor="center")
    arrow(hx + PAD + mw + GAP, 40, qx - GAP, 40)
    arrow(qx + 18 + GAP, 40, hx + hw - PAD - mw - GAP, 40)
    sxc = hx + hw - PAD - mw / 2                                    # the batch the scheduler forms
    arrow(sxc, 46 + GAP, sxc, 56 - GAP + 1)
    for k, frac in enumerate((1.0, 0.7, 0.85)):
        sx.rect(sxc - mw / 2, 56.5 + k * 4.2, mw * frac, 2.8, fill=CHIP, stroke=None)
    label("batch", sxc - mw / 2 - 4, mid(62), SM, TXT, anchor="right")
    gy, gh = 98.0, 34.0                                             # two GPUs on the PCIe bus
    gw = (hw - 6) / 2
    bus = 86.0
    sx.line(hx + gw / 2, bus, hx + hw - gw / 2, bus, stroke=NAVY, width=BOLD, cap="round")
    arrow(hx + hw / 2, bus, hx + hw / 2, 74 + GAP)
    label("PCIe", hx + hw / 2 + 5, bus - 3.5, SM, TXT)
    for k in range(2):
        gx = hx + k * (gw + 6)
        arrow(gx + gw / 2, bus, gx + gw / 2, gy - GAP)
        part("", gx, gy, gw, gh, fill=PAPER)
        label("GPU", gx + PAD, gy + 9, SM, TXT)
        sx.rect(gx + PAD, gy + 14, 18, 14, radius=1, fill=CYAN_FILL, stroke=CYAN_EDGE, width=HAIR)
        for c in range(4):
            for r in range(3):
                sx.rect(gx + PAD + 24 + c * 6.2, gy + 14 + r * 5, 4.4, 4, fill=CHIP if c == 0 else EXCESS,
                        stroke=None)
    zoom_from_b = (hx + gw + 6 + gw, gy, gh)

    # ---------------------------------------------------------- one GPU, one decode step
    panel(cx0, E, cw, H - 2 * E, "one GPU, one decode step")
    mx, mw_, my, mh_ = cx0 + 6, 43.0, 26.0, 86.0                    # memory
    part("", mx, my, mw_, mh_, fill=CYAN_FILL, edge=CYAN_EDGE)
    label("HBM", mx + PAD, my + 9, SM, NAVY)
    for k in range(5):
        sx.rect(mx + PAD, my + 14 + k * 5, mw_ - 2 * PAD, 3, fill=fade(CYAN_EDGE, 0.3), stroke=None)
    label("weights", mx + PAD, my + 44.5, SM, TXT)
    label("15.1 GB", mx + PAD, my + 52, SM, NAVY)
    for k, frac in enumerate((1.0, 1.0, 0.6)):
        sx.rect(mx + PAD, my + 58 + k * 5, (mw_ - 2 * PAD) * frac, 3, fill=fade(CYAN_EDGE, 0.3), stroke=None)
    sx.rect(mx + PAD + (mw_ - 2 * PAD) * 0.6 + 1.5, my + 68 + HAIR / 2, (mw_ - 2 * PAD) * 0.4 - 1.5 - HAIR / 2,
            3 - HAIR, fill=None, stroke=CYAN_EDGE, width=HAIR, dash=[1.2, 1.0])       # the cache grows
    label("KV cache", mx + PAD, my + 79.5, SM, TXT)
    sx_, sw, sy, sh = cx0 + cw - 6 - 54, 54.0, 26.0, 70.0          # compute
    part("", sx_, sy, sw, sh)
    label("SMs", sx_ + PAD, sy + 9, SM, NAVY)
    cols, rows_ = 7, 4
    cwid = (sw - 2 * PAD - (cols - 1) * 2.0) / cols
    for c in range(cols):
        for r in range(rows_):
            x, y = sx_ + PAD + c * (cwid + 2.0), sy + 14 + r * 6.5
            if c == 0:
                sx.rect(x, y, cwid, 4.5, fill=CHIP, stroke=None)
            else:
                sx.rect(x + HAIR / 2, y + HAIR / 2, cwid - HAIR, 4.5 - HAIR, fill=PAPER,
                        stroke=fade(BOX_EDGE, 0.45), width=HAIR)
    xi0, xi1 = sx_ + PAD + cwid + 2.0, sx_ + sw - PAD               # the idle columns at batch size one
    yk = sy + 14 + 4 * 6.5 + 0.5
    sx.poly([(xi0, yk), (xi0, yk + 2), (xi1, yk + 2), (xi1, yk)], stroke=TXT, width=HAIR, fill=None)
    label("idle at batch 1", (xi0 + xi1) / 2, yk + 9.5, SM, TXT, anchor="center")
    dw = wid("draft head", SM) + 2 * PAD                            # where this note intervenes
    head_tag(sx_ + sw - PAD - dw, sy + sh - PAD - 6, "draft head")
    ya = sy + 28                                                    # the bottleneck
    arrow(mx + mw_ + GAP, ya, sx_ - GAP, ya, color=CYAN_EDGE, w=BOLD)
    xm = (mx + mw_ + sx_) / 2
    math_(r"\beta", xm, ya - 5, S, NAVY, anchor="center")
    label("3.35 TB/s", xm, ya + 9.5, SM, TXT, anchor="center")
    math_(r"\varphi = 989\ \textrm{TFLOP/s}", sx_ + sw, sy - 4, SM, TXT, anchor="right")
    # logits out, sample, the next token back in: one pass per token
    yl = sy + sh + 15
    sxm = sx_ + sw / 2
    arrow(sxm, sy + sh + GAP, sxm, yl - 6 - GAP + 1)
    label("logits", sxm + 4, sy + sh + 7.5, SM, TXT)
    part("sample", sxm - 16, yl - 6, 32, 12)
    tw = chip_w("token")
    tx = xm - tw / 2
    arrow(sxm - 16 - GAP, yl, tx + tw + GAP, yl)
    chip("token", tx, yl, "target")
    yin = sy + 50
    sx.line(xm, yl - CHIP_H / 2 - GAP, xm, yin, stroke=NAVY, width=LINE)
    arrow(xm, yin, sx_ - GAP, yin)
    label("one pass per token:", sx_ + sw, yl + 14.5, SM, TXT, anchor="right")
    label("4.5 ms, 221 tok/s", sx_ + sw, yl + 22, SM, NAVY, anchor="right")

    # ---------------------------------------------------------- zoom lines
    for (x0, y0, x1, y1) in ((rx + rw, ys[1] - rh / 2, bx0, E + R), (rx + rw, ys[1] + rh / 2, bx0, H - E - R),
                             (zoom_from_b[0], zoom_from_b[1], cx0, E + R),
                             (zoom_from_b[0], zoom_from_b[1] + zoom_from_b[2], cx0, H - E - R)):
        sx.line(x0, y0, x1, y1, stroke=VIOLET, width=HAIR, dash=DASHED)
    return H


# ================================================================ 2. the roofline
def fig_roofline():
    """T(N) = max(2P/beta, 2PN/phi) for Qwen3-8B on an H100: flat until the ridge, where trees live."""
    bw, peak, P = 3.35e12, 989e12, 7.57e9            # appendix A
    t = lambda n: max(2 * P / bw, 2 * P * n / peak) * 1e3
    lg = math.log10
    ax = Axes(10, 62, (0, lg(2048)), (0, 32), [(0, "$1$"), (1, "$10$"), (2, "$10^2$"), (3, "$10^3$")],
              [0, 10, 20, 30], xlabel=r"\textrm{tokens per pass } $N$", ylabel=r"\textrm{ms per pass}")
    x0, x1 = ax.X(lg(8)), ax.X(lg(64))               # where trees live: tens of nodes
    sx.rect(x0, ax.y, x1 - x0, ax.h - E, fill=fade(CYAN_FILL, 0.25), stroke=None)
    label("trees", (x0 + x1) / 2, ax.y + 8, SM, CYAN_EDGE, anchor="center")
    ax.vline(lg(peak / bw))
    ax.curve([(lg(n), t(n)) for n in np.logspace(0, lg(2048), 200)])
    math_(r"N^\ast\!\approx 295", ax.X(lg(peak / bw)), ax.y - 3, SM, REF, anchor="center")
    math_(r"4.5\,\textrm{ms}", ax.X(0) + 3, ax.Y(t(1)) - 3.5, SM, NAVY)
    return ax.bottom


# ================================================================ 3. plain against speculative decoding
def fig_timeline():
    """The same four tokens on one time axis: a target pass each, against three cheap guesses and one pass."""
    words = ["sky", "appears", "blue", "because"]
    unit, gap = 34.0, 2.0                             # one target pass
    small = 4.0                                       # one draft step: c = 0.12 of a pass
    bh = 11.0

    label("plain", 0, 5.5, S, NAVY)
    y = 9
    for i, wd in enumerate(words):
        x = i * (unit + gap)
        target_pass(x, y, unit, bh)
        chip(wd, x + unit / 2 - chip_w(wd) / 2, y + bh + 3 + CHIP_H / 2, "target")
    y += bh + 3 + CHIP_H + 10
    label("speculative", 0, y + 5.5, S, NAVY)
    y += 15                                           # room for the draft steps' own label
    for i in range(3):
        sx.rect(i * (small + 1.5), y, small, bh, fill=CHIP, stroke=None)
    xq = 3 * small + 3.0
    label("draft head", 0, y - 2.5, SM, CHIP)
    target_pass(xq + gap, y, unit, bh)
    x = 0
    for i, wd in enumerate(words):
        x += chip(wd, x, y + bh + 3 + CHIP_H / 2, "kept" if i < 3 else "target") + gap
    yt = y + bh + 3 + CHIP_H + 7
    arrow(0, yt, W, yt, color=AXIS, w=HAIR + 0.1)
    label("time", W, yt + 7.5, SM, TXT, anchor="right")
    return yt + 10


# ================================================================ 4. Theorem 1 on real distributions
def fig_accept():
    """Target p and draft q after '... light interacts with'. Each bar is max(p, q): the overlap is kept, the
    target's excess is the residual, the draft's excess is what gets rejected."""
    r = pick(pq()["candidates_acceptance"], "interacts with")
    toks = [t.strip() for t in r["tokens"]]
    p, q = np.array(r["p"]), np.array(r["q"])
    legend([(NAVY, r"\min(p,q)"), (MINT, r"(p-q)_+"), (EXCESS, r"(q-p)_+")])
    x0 = max(wid(t) for t in toks) + 4
    top, pitch, bh = 12.0, 9.0, 5.0
    bottom = top + len(toks) * pitch
    X = lambda v: x0 + v / 0.6 * (W - 4 - x0)
    for v in (0.2, 0.4, 0.6):
        sx.line(X(v), top, X(v), bottom, stroke=GRID, width=HAIR)
    for i, (tk, a, b) in enumerate(zip(toks, p, q)):
        yc = top + (i + 0.5) * pitch
        label(tk, x0 - 4, mid(yc), SM, TXT, anchor="right")
        lo = min(a, b)
        sx.rect(X(0), yc - bh / 2, X(lo) - X(0), bh, fill=NAVY, stroke=None)
        if abs(a - b) / 0.6 * (W - 4 - x0) > 0.2:
            sx.rect(X(lo), yc - bh / 2, X(max(a, b)) - X(lo), bh, fill=MINT if a > b else EXCESS, stroke=None)
    sx.line(X(0), top, X(0), bottom, stroke=AXIS, width=LINE)
    sx.line(X(0) - E, bottom, W - 4, bottom, stroke=AXIS, width=LINE)
    for v in (0, 0.2, 0.4, 0.6):
        sx.line(X(v), bottom, X(v), bottom + TICK, stroke=AXIS, width=HAIR)
        math_(f"{v:g}", X(v), bottom + TICK + 1.5 + 0.68 * SM, SM, TXT, anchor="center")
    math_(rf"\alpha = {r['alpha']:.2f}", W - 4, bottom - 6, S, NAVY, anchor="right")
    return bottom + TICK + 1.5 + SM + 1


# ================================================================ 5. a round on a chain
def fig_chain():
    """Two rounds: a rejection replaced by a residual sample, and a round where every guess survives."""
    def round_(yc, root, guesses, kept, extra, tau, note):
        x = chip(root, 0, yc, "root")
        for i, g in enumerate(guesses):
            ok = i < kept
            sx.line(x, yc, x + LINK, yc, stroke=NAVY if ok else EXCESS, width=BOLD if ok else LINE,
                    dash=None if ok else DASHED)
            x += LINK + chip(g, x + LINK, yc, "kept" if ok else "rejected")
        sx.line(x, yc, x + LINK, yc, stroke=CYAN_EDGE, width=LINE)
        w = chip(extra, x + LINK, yc, "target")
        label(note, x + LINK + w / 2, yc + CHIP_H / 2 + 7.5, SM, TXT, anchor="center")
        math_(rf"\tau = {tau}", W, mid(yc), SM, NAVY, anchor="right")

    round_(CHIP_H / 2, "The", ["sky", "appears", "green"], 2, "blue", 3, "residual sample")
    round_(CHIP_H / 2 + 28, "of", ["the", "way", "light"], 3, "interacts", 4, "bonus from $p$")
    return 28 + CHIP_H + 10


# ================================================================ 6. Proposition 2
def fig_speedup():
    """S(gamma) for a few acceptance rates at c = 0.12; the best chain at alpha = 0.8 is gamma = 5."""
    c = 0.12
    S_ = lambda a, g: (1 - a ** (g + 1)) / ((1 - a) * (1 + g * c))
    ax = Axes(10, 56, (0, 12), (0.5, 3.5), [0, 5, 10], [1, 2, 3],
              xlabel=r"\textrm{guesses per round } $\gamma$", ylabel=r"\textrm{speedup } $S$", right=20)
    ax.hline(1)
    gs = np.linspace(0, 12, 121)
    for a, col in zip([0.6, 0.7, 0.8, 0.9], SERIES[::-1]):
        ax.curve([(g, S_(a, g)) for g in gs], col)
        gi = max(range(13), key=lambda g: S_(a, g))
        sx.circle(ax.X(gi), ax.Y(S_(a, gi)), DOT, fill=col, stroke=None)
        math_(rf"{a:g}", ax.X(12) + 4, mid(ax.Y(S_(a, 12))), SM, sx.lerp_color(col, NAVY, 0.25))
    math_(r"\alpha", ax.X(12) + 4, ax.y - 3, SM, TXT)
    math_(rf"\gamma^\ast\!=5,\ S={S_(0.8, 5):.1f}", ax.X(5) + 3, ax.Y(S_(0.8, 5)) - 4.5, SM, NAVY)
    label("break-even", ax.X(5) + 3, ax.Y(1) + 7.5, SM, REF)
    return ax.bottom


# ================================================================ 7. a tree and its mask
def fig_treemask():
    """Each node sees the prefix and its own ancestors, so siblings are scored as if alone."""
    nodes = ["blue", "because", "as", "of", "the", "light"]   # 0 is the root
    parent = [-1, 0, 0, 1, 3, 2]
    left = max(wid(n) for n in nodes) + 4              # the mask's left edge; the tree's second column too
    ya, yb = CHIP_H / 2, CHIP_H / 2 + 16
    xs = {0: 0.0, 1: left, 2: left}
    xs[3] = xs[1] + chip_w(nodes[1]) + 2 * LINK
    xs[4] = xs[3] + chip_w(nodes[3]) + 2 * LINK
    xs[5] = xs[2] + chip_w(nodes[2]) + 2 * LINK
    ys = {0: (ya + yb) / 2, 1: ya, 2: yb, 3: ya, 4: ya, 5: yb}
    for i in range(1, len(nodes)):
        j = parent[i]
        link(xs[j] + chip_w(nodes[j]), ys[j], xs[i], ys[i])
    for i, wd in enumerate(nodes):
        chip(wd, xs[i], ys[i], "root" if i == 0 else "draft")
    # the mask: three prefix columns, then one column per node
    cell, gap, n_prefix = 9.0, 1.5, 3
    top = yb + CHIP_H / 2 + 16
    x_tree = left + n_prefix * (cell + gap) + 3
    label("prefix", left + (n_prefix * (cell + gap) - gap) / 2, top - 3.5, SM, CYAN_EDGE, anchor="center")
    label("tree", x_tree + (len(nodes) * (cell + gap) - gap) / 2, top - 3.5, SM, CHIP, anchor="center")

    def sees(i, j):
        while i != -1:
            if i == j:
                return True
            i = parent[i]
        return False

    for i, wd in enumerate(nodes):
        y = top + i * (cell + gap)
        label(wd, 0, mid(y + cell / 2), SM, NAVY if i == 0 else TXT)
        for j in range(n_prefix):
            sx.rect(left + j * (cell + gap), y, cell, cell, fill=CYAN_FILL, stroke=None)
        for j in range(len(nodes)):
            sx.rect(x_tree + j * (cell + gap), y, cell, cell, fill=CHIP if sees(i, j) else BOX_FILL, stroke=None)
    return top + len(nodes) * (cell + gap) - gap + 1


# ================================================================ 8. the two rules on one node
def fig_rules():
    """Draw and match samples once and looks for it among the children; rejection tries the children in turn,
    shrinking the residual each time."""
    kids = ["the", "a", "how"]
    pitch, y0 = 13.0, 15.0 + CHIP_H / 2
    rows = [y0 + i * pitch for i in range(3)]
    split = 74.0
    # left: draw and match
    label("draw and match", 0, 5.5, S, NAVY)
    root_w = chip_w("of")
    xk = root_w + 2 * LINK
    for k, y in zip(kids, rows):
        link(root_w, rows[1], xk, y, color=NAVY if k == "the" else VIOLET, w=BOLD if k == "the" else LINE)
    chip("of", 0, rows[1], "root")
    for k, y in zip(kids, rows):
        chip(k, xk, y, "kept" if k == "the" else "draft")
    xt = split - 6 - chip_w("the")                     # the target's draw, found among the children
    chip("the", xt, rows[0], "target")
    arrow(xt - GAP, rows[0], xk + chip_w("the") + GAP, rows[0], color=CYAN_EDGE)
    math_(r"y \sim p", xt + chip_w("the") / 2, rows[0] + CHIP_H / 2 + 7.5, SM, TXT, anchor="center")
    sx.line(split, 0, split, rows[2] + CHIP_H / 2 + 12, stroke=GRID, width=HAIR)
    # right: recursive rejection, the residual shrinking with every try
    x0 = split + 6
    label("recursive rejection", x0, 5.5, S, NAVY)
    xb = x0 + chip_w("how") + LINK
    full = W - xb - wid("r_2", SM, True) - 3
    for i, (k, kind, frac) in enumerate([("a", "rejected", 1.0), ("the", "kept", 0.62), ("how", "draft", None)]):
        chip(k, x0, rows[i], kind)
        if frac:
            sx.rect(xb, rows[i] - 2.5, full * frac, 5, fill=MINT, stroke=None)
            math_(rf"r_{i + 1}", xb + full * frac + 3, mid(rows[i]), SM, TXT)
    math_(r"r_{i+1} \propto (r_i - q)_+", x0, rows[2] + CHIP_H / 2 + 9, SM, TXT)
    return rows[2] + CHIP_H / 2 + 12


# ================================================================ 9. the head beside its target
def fig_arch():
    """Where the draft head sits (Qwen3-8B, 36 blocks), following slipstream/model.py, head.py and drafters.py.

    The target is embedding, blocks on a residual stream, RMSNorm, lm head. The taps are the stream after
    blocks 1, N/2 and N-3. The head stands beside the stack and never changes the target's pass: a linear map
    fuses the taps, a second one joins the result with the next token's embedding, then one block of the
    target's kind, its own RMSNorm, and the target's lm head. While drafting, the block's output is the next
    step's feature. Trained parts (277 M parameters here) are lavender, the target's frozen parts cyan.
    """
    H = 240.0
    spine, bw_, bh = 136.0, 40.0, 9.0                               # the residual stream; compact blocks on it
    panel(E, E, 164 - E, H - 2 * E, "target: Qwen3-8B, 36 blocks")

    def on_spine(name, yc, h=bh, is_math=False):
        named_box(name, spine - bw_ / 2, yc - h / 2, bw_, h, cyan=True, size=SM, is_math=is_math)

    # ---------------------------------------------------------- the stack, bottom to top
    for y_from, y_to in ((210, 204.5), (195.5, 192.5), (183.5, 158.5), (149.5, 126.5), (117.5, 106.5),
                         (97.5, 94.5), (85.5, 80), (70, 66)):       # the stream, between the boxes it runs through
        sx.line(spine, y_from, spine, y_to, stroke=NAVY, width=LINE)
    arrow(spine, 231, spine, 222 + GAP)
    label("committed text", spine, 236.5, SM, TXT, anchor="center")
    on_spine("embedding", 216, 12)
    centres = {0: 200.0, 1: 188.0, 18: 154.0, 33: 122.0, 34: 102.0, 35: 90.0}
    for k, yc in centres.items():
        on_spine(f"block {k}", yc)
    for yc in (168.0, 136.0):                                       # the blocks not drawn
        for d in (-3, 0, 3):
            sx.circle(spine - 12, yc + d, 0.6, fill=NAVY, stroke=None)
    on_spine("RMSNorm", 75, 10)
    on_spine("lm head", 60, 12)
    arrow(spine, 54 - GAP, spine, 43)
    math_("p", spine, 38, S, NAVY, anchor="center")
    taps = {"low": 180.0, "mid": 146.0, "high": 114.0}              # the stream after blocks 1, 18 and 33
    bus = 170.0
    for name, y in taps.items():
        sx.circle(spine, y, DOT, fill=NAVY, stroke=None)
        sx.line(spine, y, bus, y, stroke=NAVY, width=LINE)
        label(name, spine + 4, y - 2, SM, NAVY)

    # ---------------------------------------------------------- inside one block
    ix0, ix1, iy0, iy1 = 6.0, 106.0, 84.0, 204.0
    sx.rect(ix0, iy0, ix1 - ix0, iy1 - iy0, radius=R, fill=PAPER, stroke=CYAN_EDGE, width=LINE, dash=DASHED)
    for y in (centres[18] - bh / 2, centres[18] + bh / 2):
        sx.line(spine - bw_ / 2, y, ix1, iy0 + R if y < centres[18] else iy1 - R, stroke=VIOLET, width=HAIR,
                dash=DASHED)
    label("one block", ix1 - PAD, iy1 - 3.5, SM, TXT, anchor="right")
    xs_, xb = ix0 + 14, 64.0                                        # the stream inside; the branch's centre line
    sub_w = 68.0
    sx.tex(r"\rotatebox{90}{\textrm{residual stream}}", xs_ - 7, (iy0 + iy1) / 2 + 22, SM, TXT, anchor="center",
           valign="middle")

    def sublayer(y_dot, lines, y_from):
        """Branch off the stream at y_dot: RMSNorm, the sublayer, and back into the stream with a plus."""
        h = 6.0 + 7.5 * len(lines)
        y_norm, y_sub = y_dot - 10, y_dot - 20 - h / 2               # centres
        y_plus = y_sub - h / 2 - 8
        sx.line(xs_, y_from, xs_, y_plus + 4, stroke=NAVY, width=LINE)                # the stream up to the plus
        sx.circle(xs_, y_dot, DOT, fill=NAVY, stroke=None)
        sx.poly([(xs_, y_dot), (xb, y_dot), (xb, y_norm + 4.5)], stroke=NAVY, width=LINE, fill=None)
        sx.line(xb, y_norm - 4.5, xb, y_sub + h / 2, stroke=NAVY, width=LINE)
        sx.line(xb, y_sub - h / 2, xb, y_plus, stroke=NAVY, width=LINE)
        arrow(xb, y_plus, xs_ + 4 + GAP - 1, y_plus)
        named_box("RMSNorm", xb - 20, y_norm - 4.5, 40, 9, cyan=True, size=SM)
        box(xb - sub_w / 2, y_sub - h / 2, sub_w, h, cyan=True)
        for k, line in enumerate(lines):
            label(line, xb, y_sub - h / 2 + 3 + 0.68 * SM + 7.5 * k + 0.6, SM, NAVY, anchor="center")
        sx.circle(xs_, y_plus, 4, fill=PAPER, stroke=NAVY, width=LINE)
        sx.line(xs_ - 2, y_plus, xs_ + 2, y_plus, stroke=NAVY, width=LINE)             # the plus, drawn
        sx.line(xs_, y_plus - 2, xs_, y_plus + 2, stroke=NAVY, width=LINE)
        return y_plus

    y = sublayer(iy1 - 7, ["grouped-query attention", "QK-norm, rotary"], iy1)
    y = sublayer(y - 11, ["SwiGLU MLP"], y - 4)
    sx.line(xs_, y - 4, xs_, iy0, stroke=NAVY, width=LINE)

    # ---------------------------------------------------------- the head: beside the stack
    hx0, hy1 = 178.0, 100.0
    panel(hx0, E, FW - E - hx0, hy1 - E, "")
    head_tag(hx0 + PAD + 2, 10.5, "draft head")
    kx = FW - PAD - 2                                               # the key, right to left
    for fill, edge, name in ((CYAN_FILL, CYAN_EDGE, "the target's, frozen"), (BOX_FILL, BOX_EDGE, "trained, 277 M")):
        kx -= wid(name, SM)
        label(name, kx, 12.5, SM, TXT)
        kx -= SW_W + 3
        sx.rect(kx, 7.5, SW_W, SW_H, fill=fill, stroke=edge, width=HAIR)
        kx -= 8
    yc, hh = 54.0, 14.0
    sx.line(bus, taps["low"], bus, yc, stroke=NAVY, width=LINE, cap="round")
    arrow(bus, yc, 196 - GAP + 1, yc)
    named_box("fuse", 196, yc - hh / 2, 24, hh)
    xj, rj = 238.0, 5.0                                             # join: one linear map over [feature ; embedding]
    arrow(220 + GAP, yc, xj - rj - GAP + 1, yc)
    sx.circle(xj, yc, rj, fill=BOX_FILL, stroke=BOX_EDGE, width=LINE)
    math_(";", xj, mid(yc) - 0.6, SM, NAVY, anchor="center")
    named_box(r"e(x_{t+1})", xj - 19, 23, 38, 12, cyan=True, size=SM, is_math=True)
    arrow(xj, 35 + GAP, xj, yc - rj - GAP + 1, color=CYAN_EDGE)
    arrow(xj + rj + GAP, yc, 254 - GAP + 1, yc)
    named_box("block", 254, yc - hh / 2, 26, hh)
    arrow(280 + GAP, yc, 298 - GAP + 1, yc)
    named_box("RMSNorm", 298, yc - hh / 2, 36, hh, size=SM)
    arrow(334 + GAP, yc, 346 - GAP + 1, yc)
    named_box("lm head", 346, yc - hh / 2, 34, hh, cyan=True, size=SM)
    arrow(380 + GAP, yc, 393, yc)
    math_(r"q_\theta", 396, mid(yc, S), S, NAVY)
    xf, yf = 289.0, yc + hh / 2 + 10                                # the block's output is the next step's feature
    sx.poly([(xf, yc), (xf, yf), (xj, yf), (xj, yc + rj + 6)], stroke=VIOLET, width=LINE, fill=None, dash=DASHED)
    arrow(xj, yc + rj + 7, xj, yc + rj + GAP - 1, color=VIOLET)
    math_(r"\hat h_{t+1}", (xf + xj) / 2, yf + 8, SM, VIOLET, anchor="center")
    for k, line in enumerate(("head: 0.9 B read per step", "target: 7.6 B read per pass")):
        label(line, FW - PAD - 2, 79 + k * 7.5, SM, TXT, anchor="right")
    math_(r"c \approx 0.12", FW - PAD - 2, 94, SM, NAVY, anchor="right")

    # ---------------------------------------------------------- one round: draft, verify, hand back
    py0 = 106.0
    panel(hx0, py0, FW - E - hx0, H - E - py0, "one round")
    yh, yt, yr = py0 + 46, py0 + 76, py0 + 100                       # heads; tokens; the way back
    words = ["The", "sky", "appears", "blue"]
    hw = wid("head", SM) + 2 * PAD
    hxs = [204.0 + k * 40 for k in range(3)]
    cx = [hx + hw / 2 for hx in hxs]
    x_last = hxs[2] + hw + 12                                       # the last guess sits past the third head
    cx.append(x_last + chip_w(words[3]) / 2)
    for k in range(3):
        head_tag(hxs[k], yh)
        w = chip_w(words[k])
        chip(words[k], cx[k] - w / 2, yt, "root" if k == 0 else "draft")
        arrow(cx[k], yt - CHIP_H / 2 - GAP, cx[k], yh + 6 + GAP - 1)                # the token it reads
        nxt_left = cx[k + 1] - chip_w(words[k + 1]) / 2
        arrow(hxs[k] + hw + 1, yh + 6 + 1, nxt_left - 1, yt - CHIP_H / 2 - 1)        # the token it guesses
        if k:
            arrow(hxs[k - 1] + hw + GAP, yh, hxs[k] - GAP + 1, yh, color=VIOLET, dash=DASHED)
            math_(r"\hat h", (hxs[k - 1] + hw + hxs[k]) / 2, yh - 4, SM, VIOLET, anchor="center")
    chip(words[3], x_last, yt, "draft")
    tx0, tw_ = 345.0, 28.0                                          # the target checks all of them in one pass
    target_pass(tx0, yh - 8, tw_, yt + 7 - (yh - 8), "target", is_math=False)
    arrow(x_last + chip_w(words[3]) + GAP, yt, tx0 - GAP + 1, yt)
    ox = tx0 + tw_
    arrow(ox + GAP, yh, ox + 11, yh, color=CYAN_EDGE)               # out: its own next token
    chip("because", ox + 12, yh, "target")
    arrow(ox + GAP, yt, ox + 11, yt)                                # out: training pairs for the online loop
    label("free labels", ox + 13, yt - 0.5, SM, TXT)
    math_(r"(g,\ p)", ox + 13, yt + 7, SM, TXT)
    xg = 190.0                                                      # back: true features for the next round
    sx.poly([(tx0 + tw_ / 2, yt + 7 + GAP), (tx0 + tw_ / 2, yr), (xg, yr), (xg, yh)], stroke=CYAN_EDGE, width=LINE,
            fill=None)
    arrow(xg, yh, hxs[0] - GAP + 1, yh, color=CYAN_EDGE)
    math_("g_t", xg + 2, yh - 4, SM, CYAN_EDGE)
    label(r"the target's features replace $\hat h$", (xg + tx0 + tw_ / 2) / 2, yr + 8.5, SM, TXT, anchor="center")
    return H


# ================================================================ 10. the two gradients
def fig_grads():
    """Gradients in the head's logits at two real positions. Where the draft misses the target's token, the
    divergence pushes on it and total variation is flat on every token: its size is 2 q(O) q(U), and the draft
    has no mass on what it underrates. Where the draft holds mass on both sides, both losses push."""
    data = pq()
    cases = [("the draft misses a token", pick(data["candidates_gradient"], "Short")),
             ("the draft has mass on both sides", pick(data["candidates_acceptance"], "interacts with"))]
    legend([(CHIP, r"\nabla_z \mathrm{KL}"), (TEAL, r"\nabla_z \mathrm{TV}")])
    n = 4                                                               # tokens shown per case
    x0 = max(wid(t.strip()) for _, r in cases for t in r["tokens"][:n]) + 4
    lo, hi = -0.9, 0.45
    X = lambda v: x0 + (v - lo) / (hi - lo) * (W - 4 - x0)
    pitch, bh = 8.0, 2.6
    y = 12.0
    blocks = []
    for title, r in cases:
        label(title, 0, y + 6, S, NAVY)
        norm = 2 * r["q_over"] * r["q_under"]                           # appendix D
        math_(rf"\|\nabla \mathrm{{TV}}\|_1\!=\!{norm:.2f}", W, y + 6, SM, sx.lerp_color(TEAL, NAVY, 0.25),
              anchor="right")
        top = y + 10
        blocks.append((top, top + n * pitch))
        for v in (-0.8, 0.4):
            sx.line(X(v), top, X(v), top + n * pitch, stroke=GRID, width=HAIR)
        for k in range(n):
            yc = top + (k + 0.5) * pitch
            label(r["tokens"][k].strip(), x0 - 4, mid(yc), SM, TXT, anchor="right")
            for v, col, yy in ((r["kl_grad"][k], CHIP, yc - bh - 0.2), (r["tv_grad"][k], TEAL, yc + 0.2)):
                sx.rect(min(X(0), X(v)), yy, max(abs(X(v) - X(0)), 0.5), bh, fill=col, stroke=None)
        sx.line(X(0), top, X(0), top + n * pitch, stroke=AXIS, width=LINE)          # the zero line
        y = top + n * pitch + 6
    r = cases[0][1]                                                     # the token the draft is missing
    math_(rf"p={r['p'][0]:.2f},\ q={r['q'][0]:.2f}", X(0) - 4, blocks[0][0] + pitch + 6.5, SM, NAVY, anchor="right")
    bottom = blocks[1][1]
    sx.line(x0, bottom, W - 4, bottom, stroke=AXIS, width=LINE)
    for v in (-0.8, 0.0, 0.4):
        sx.line(X(v), bottom, X(v), bottom + TICK, stroke=AXIS, width=HAIR)
        math_(f"{v:g}", X(v), bottom + TICK + 1.5 + 0.68 * SM, SM, TXT, anchor="center")
    return bottom + TICK + 1.5 + SM + 1


# ================================================================ 11. the online loop
def fig_online():
    """Serve, verify, keep the free labels, update the head between steps; the weight on old traffic falls to
    the replay rate over one buffer."""
    bw_, bh = 56.0, 14.0
    xl, xr, y1, y2 = E, W - E - bw_, 0.5, 0.5 + bh + 14
    named_box("serve", xl, y1, bw_, bh)
    named_box("verify", xr, y1, bw_, bh, cyan=True)                 # a target pass
    named_box("buffer", xr, y2, bw_, bh)
    box(xl, y2, bw_, bh)                                            # update: the head is what changes
    tw = wid("head", SM) + 2 * PAD
    x_u = xl + (bw_ - wid("update", S) - 4 - tw) / 2
    label("update", x_u, mid(y2 + bh / 2, S), S, NAVY)
    head_tag(x_u + wid("update", S) + 4, y2 + bh / 2, "head", h=10.0)
    arrow(xl + bw_ + GAP, y1 + bh / 2, xr - GAP, y1 + bh / 2)
    arrow(xr + bw_ / 2, y1 + bh + GAP, xr + bw_ / 2, y2 - GAP)
    arrow(xr - GAP, y2 + bh / 2, xl + bw_ + GAP, y2 + bh / 2)
    arrow(xl + bw_ / 2, y2 - GAP, xl + bw_ / 2, y1 + bh + GAP)
    math_(r"h_v,\ p(\cdot\,|\,h_v)", xr + bw_ / 2 - 4, mid((y1 + bh + y2) / 2), SM, TXT, anchor="right")
    math_(r"B,\ \lambda", xr + bw_ / 2, y2 + bh + 8, SM, TXT, anchor="center")
    # the weight on the old traffic
    lam, B = 0.25, 100
    ax = Axes(y2 + bh + 16, 30, (0, 160), (0, 1.08), [(0, "$0$"), (B, "$B$")], [(lam, r"$\lambda$"), (1, "$1$")],
              xlabel=r"\textrm{requests since the switch } $n$", ylabel="$w$", ylabel_upright=True)
    ax.hline(lam)
    ax.curve([(n, lam + (1 - lam) * max(0.0, 1 - n / B)) for n in (0, B, 160)])
    return ax.bottom


# ================================================================ 12. the budget of a round
RESULTS = os.path.join(HERE, "..", "..", "docs", "results")


def head_rows(path, cell):
    """The head's chain and tree rows of one benchmark cell, keyed by shape."""
    return {r["name"].split(", ")[-1]: r for r in json.load(open(os.path.join(RESULTS, path)))["domains"][cell]
            if r["name"].startswith("head")}


def fig_budget():
    """S = tau / R: one line per cost of a round, and where the measured runs sit. Points are read from
    docs/results/8b/e1.json and docs/results/preflight/head-0.6b.json (held-out chat, greedy, one L4) and
    from demo/fixture.json (the laptop, one prompt). A ring is a chain, a disc a tree."""
    big, small = head_rows("8b/e1.json", "mtbench, T=0"), head_rows("preflight/head-0.6b.json", "chat, T=0")
    mac = json.load(open(os.path.join(HERE, "..", "..", "demo", "fixture.json")))["messages"][1]
    groups = [("8B, L4", NAVY, [(big["chain"]["tau"], big["chain"]["speedup"], True),
                                (big["tree"]["tau"], big["tree"]["speedup"], False)]),
              ("0.6B, L4", TEAL, [(small["chain"]["tau"], small["chain"]["speedup"], True),
                                  (small["tree"]["tau"], small["tree"]["speedup"], False)]),
              ("0.6B, M5", MINT, [(mac["runs"][1]["stats"]["tau"], mac["compare"]["speedup"], False)])]
    x = 0.0                                                         # the key: one marker per machine
    for name, col, _ in groups:
        sx.circle(x + DOT + 0.3, 3, DOT + 0.3, fill=col, stroke=col, width=LINE)
        x += 2 * DOT + 3.5 + label(name, x + 2 * DOT + 3.5, 5.2, SM, TXT) + 7
    ax = Axes(20, 70, (1, 5), (0, 3.2), [1, 2, 3, 4, 5], [1, 2, 3],
              xlabel=r"\textrm{tokens per pass } $\tau$", ylabel=r"\textrm{speedup } $S$", right=16)
    ax.hline(1)
    for R_, col in zip((1.2, 1.6, 2.4, 4.0), SERIES):
        t_end = min(5.0, 3.2 * R_)
        ax.curve([(1, 1 / R_), (t_end, t_end / R_)], col)
        ink = sx.lerp_color(col, NAVY, 0.25)
        if t_end < 5:                                               # the line leaves through the top
            math_(rf"R = {R_:g}", ax.X(t_end), ax.y - 3, SM, ink, anchor="center")
        else:
            math_(rf"{R_:g}", ax.X(5) + 4, mid(ax.Y(5 / R_)), SM, ink)
    for _, col, pts in groups:
        for tau, sp, ring in pts:
            sx.circle(ax.X(tau), ax.Y(sp), DOT + 0.3, fill=PAPER if ring else col, stroke=col, width=LINE)
    return ax.bottom


# ================================================================ 13. the measurements
DRIFT_W = 262.0                # the drift figures are wider: 600 requests need the room
FROZEN = "#9A9A9A"             # the head that does not learn
POLICIES = [("frozen", r"\textrm{frozen}", FROZEN), ("recent", r"\textrm{learning}", TEAL),
            ("replay", r"\textrm{learning, with replay}", NAVY)]


def fig_e1():
    """Speedup over plain decoding with its 95% interval, per prompt set: chain and tree, greedy and sampled.
    Read from docs/results/8b/e1.json (Qwen3-8B target on an L4, 40 prompts per cell)."""
    sets = [("mtbench", "chat"), ("code", "code"), ("math", "math"), ("medical", "medical")]
    x = 0.0                                                         # the key: shape by marker, temperature by colour
    for name, ring, col in (("chain", True, NAVY), ("tree", False, NAVY)):
        sx.circle(x + DOT + 0.3, 3, DOT + 0.3, fill=PAPER if ring else col, stroke=col, width=LINE)
        x += 2 * DOT + 3.5 + label(name, x + 2 * DOT + 3.5, 5.2, SM, TXT) + 7
    for name, col in (("$T = 0$", NAVY), ("$T = 1$", TEAL)):
        sx.line(x, 3, x + 6, 3, stroke=col, width=BOLD, cap="round")
        x += 6 + 3 + sx.tex(name, x + 9, 5.2, SM, TXT) + 7
    ax = Axes(14, 70, (0.4, 4.6), (0.9, 1.6), [(i + 1, "") for i in range(4)], [1, 1.2, 1.4, 1.6],
              ylabel=r"\textrm{speedup } $S$")
    ax.hline(1)
    for i, (key, name) in enumerate(sets):
        for temp, col, side in ((0, NAVY, -1), (1, TEAL, 1)):
            rows = head_rows("8b/e1.json", f"{key}, T={temp}")
            for shape, dx, ring in (("chain", 0.09, True), ("tree", 0.27, False)):
                r = rows[shape]
                cx = ax.X(i + 1 + side * dx)
                sx.line(cx, ax.Y(r["ci95"][0]), cx, ax.Y(r["ci95"][1]), stroke=col, width=LINE, cap="round")
                sx.circle(cx, ax.Y(r["speedup"]), DOT, fill=PAPER if ring else col, stroke=col, width=LINE)
        sx.tex(rm(name), ax.X(i + 1), ax.y + ax.h + TICK + 1.5 + 0.68 * SM, SM, TXT, anchor="center")
    return ax.y + ax.h + TICK + 1.5 + SM + 4.0


def pooled_tau(reqs):
    return sum(q["tokens"] for q in reqs) / sum(q["passes"] for q in reqs)


def drift_plot(path, xticks, ylim, yticks):
    """Tokens per target pass over a stream whose traffic changes, for the three policies. Bold: a 40-request
    window inside each phase, pooled over the seeds. Faint: blocks of ten requests, one dot per seed."""
    runs = {}
    for r in json.load(open(os.path.join(RESULTS, path)))["runs"]:
        runs.setdefault(r["policy"], []).append(r["requests"])
    first = runs["frozen"][0]
    n = len(first)
    bounds = [i for i in range(1, n) if first[i]["phase"] != first[i - 1]["phase"]]
    edges = [0] + bounds + [n]
    x = 0.0
    for _, name, col in POLICIES:
        sx.line(x, 3, x + 8, 3, stroke=col, width=BOLD, cap="round")
        x += 8 + 3 + sx.tex(name, x + 11, 5.2, SM, TXT) + 9
    ax = Axes(22, 78, (0, n), ylim, xticks, yticks, xlabel=r"\textrm{request}",
              ylabel=r"\textrm{tokens per pass } $\tau$", width=DRIFT_W, right=8.0)
    for b_ in bounds:
        ax.vline(b_)
    for lo, hi in zip(edges, edges[1:]):                            # each phase carries its name
        name = "German" if first[lo]["domain"] == "german" else first[lo]["domain"]
        sx.tex(rm(name), ax.X((lo + hi) / 2), ax.y - 3.0, SM, REF, anchor="center")
    block, window = 10, 40
    for key, _, col in POLICIES:
        for reqs in runs[key]:
            pts = [(i + block / 2, pooled_tau(reqs[i:i + block])) for i in range(0, n, block)]
            sx.dots([(ax.X(a), ax.Y(min(max(b_, ylim[0]), ylim[1]))) for a, b_ in pts], 0.5, fade(col, 0.6))
    for key, _, col in POLICIES:
        for lo, hi in zip(edges, edges[1:]):
            pts = [(i + 0.5, pooled_tau([q for reqs in runs[key] for q in reqs[max(lo, i - window + 1):i + 1]]))
                   for i in range(lo + 7, hi)]
            ax.curve(pts, col)
    return ax.bottom


def fig_drift():
    """Chat, 400 German requests, chat. docs/results/8b/e4-german.json (Qwen3-8B on an L4, two seeds)."""
    return drift_plot("8b/e4-german.json", [0, 100, 300, 500, 600], (1.0, 3.0), [1, 1.5, 2, 2.5, 3])


def fig_drift2():
    """Chat, code, medical, chat. docs/results/8b/e4-planned.json (Qwen3-8B on an L4, one seed)."""
    return drift_plot("8b/e4-planned.json", [0, 150, 300, 450, 600], (2.0, 3.5), [2, 2.5, 3, 3.5])


FIGURES = {"system": fig_system, "roofline": fig_roofline, "timeline": fig_timeline, "accept": fig_accept,
           "chain": fig_chain, "speedup": fig_speedup, "treemask": fig_treemask, "rules": fig_rules,
           "arch": fig_arch, "grads": fig_grads, "online": fig_online, "budget": fig_budget,
           "e1": fig_e1, "drift": fig_drift, "drift2": fig_drift2}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        write(name, FIGURES[name], FW if name in ("system", "arch") else DRIFT_W if name.startswith("drift") else W)

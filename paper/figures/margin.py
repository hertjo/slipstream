"""The small figures beside the paper's text, drawn with Splinx at print size: SPLINX_CLI=<splinx>/target/release/splinx-cli PYTHONPATH=<splinx>/clients/python <splinx>/clients/python/.venv/bin/python paper/figures/margin.py [name ...]

Each figure explains one idea at a glance and is set 150 pt wide, the width of the wrap it sits in, so its
labels print at the sizes drawn here (6-7.5 pt). Writes paper/figures/<name>.pdf; PREVIEW=<dir> also writes a
PNG there to look at. Real numbers come from pq.json (record.py) and from the paper's own formulas.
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
W = 150.0                                   # the wrap's width in points

# ---------------------------------------------------------------- the look (the transport papers' figures)
NAVY = "#0500B5"
BOX_FILL, BOX_EDGE = "#EDECFF", "#635FED"
CYAN_FILL, CYAN_EDGE = "#C5EEFF", "#1EAAF3"
CHIP = "#6762D0"
KEPT = "#2A22C8"
VIOLET = "#6B67EE"
DASH = "#8F89F2"
SERIES = ["#6B67EE", "#93BDF8", "#50B2D7", "#7FE5C1"]
TXT = "#333333"
GRID, AXIS, REF = "#DEDEDE", "#262626", "#444444"
PAPER = "#FFFFFF"

sxtex.set_preamble(r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}\usepackage{amsmath,amssymb,graphicx}
\begin{document}
""")

S = 6.6        # label size
SM = 5.8       # tick and small-label size


def rm(s):
    return r"\textrm{" + s + "}"


def label(s, x, y, size=S, color=TXT, anchor="left", valign="baseline"):
    """Plain words in Computer Modern."""
    return sx.tex(rm(s), x, y, size, color, anchor=anchor, valign=valign)


def math_(s, x, y, size=S, color=NAVY, anchor="left", valign="baseline"):
    return sx.tex("$" + s + "$", x, y, size, color, anchor=anchor, valign=valign)


def wid(s, size=S, is_math=False):
    return sx.texw(("$" + s + "$") if is_math else rm(s), size)


def fade(color, t):
    return sx.lerp_color(color, PAPER, t)


def box(x, y, w, h, cyan=False, r=3.0, lw=0.7):
    fill, edge = (CYAN_FILL, CYAN_EDGE) if cyan else (BOX_FILL, BOX_EDGE)
    sx.rect(x, y, w, h, radius=r, fill=fill, stroke=edge, width=lw)


CHIP_H, CHIP_PAD, CHIP_S = 9.5, 2.6, 6.0


def chip_w(word):
    return wid(word, CHIP_S) + 2 * CHIP_PAD


def chip(word, x, y, kind="draft"):
    """A token tag, left edge x, centred on y. kind: root, draft, kept, rejected, target (cyan). Returns width."""
    w = chip_w(word)
    top = y - CHIP_H / 2
    if kind == "target":
        sx.rect(x, top, w, CHIP_H, fill=CYAN_FILL, stroke=CYAN_EDGE, width=0.6)
        ink = NAVY
    elif kind == "rejected":
        sx.rect(x, top, w, CHIP_H, fill=PAPER, stroke=DASH, width=0.6, dash=[1.6, 1.2])
        ink = DASH
    elif kind == "faded":
        sx.rect(x, top, w, CHIP_H, fill=fade(CHIP, 0.75), stroke=None)
        ink = PAPER
    else:
        sx.rect(x, top, w, CHIP_H, fill={"root": NAVY, "draft": CHIP, "kept": KEPT}[kind], stroke=None)
        ink = PAPER
    label(word, x + w / 2, y, CHIP_S, ink, anchor="center", valign="middle")
    return w


def arrow(x0, y0, x1, y1, color=NAVY, w=0.7, head=3.2, dash=None, bend=0.0):
    sx.arrow((x0, y0), (x1, y1), col=color, w=w, head=head, dash=dash, bend=bend)


def write(name, draw, width=W):
    """Draw on a tall page to find the content's height, then at exactly that height with the layout check."""
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        box_ = {}
        sx.single(name, width, 1000, lambda: box_.update(y=draw()))
        H = math.ceil(box_["y"] + 2)

        def final():
            draw()
            issues = sx.check(scale=1.0, min_pt=5.0)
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
    """A small plot: CM ticks, a light grid, a dark L-shaped frame."""

    def __init__(self, x, y, w, h, xlim, ylim, xticks, yticks, xlabel=None, ylabel=None):
        self.x, self.y, self.w, self.h, self.xlim, self.ylim = x, y, w, h, xlim, ylim
        xticks = [t if isinstance(t, tuple) else (t, f"${t:g}$") for t in xticks]
        yticks = [t if isinstance(t, tuple) else (t, f"${t:g}$") for t in yticks]
        for v, _ in xticks:
            sx.line(self.X(v), y, self.X(v), y + h, stroke=GRID, width=0.4)
        for v, _ in yticks:
            sx.line(x, self.Y(v), x + w, self.Y(v), stroke=GRID, width=0.4)
        sx.line(x, y, x, y + h, stroke=AXIS, width=0.6)
        sx.line(x, y + h, x + w, y + h, stroke=AXIS, width=0.6)
        for v, s in xticks:
            sx.line(self.X(v), y + h, self.X(v), y + h + 2, stroke=AXIS, width=0.4)
            sx.tex(s, self.X(v), y + h + 3.2, SM, TXT, anchor="center", valign="top")
        for v, s in yticks:
            sx.line(x - 2, self.Y(v), x, self.Y(v), stroke=AXIS, width=0.4)
            sx.tex(s, x - 3.5, self.Y(v), SM, TXT, anchor="right", valign="middle")
        if xlabel:
            sx.tex(xlabel, x + w / 2, y + h + 17, S, TXT, anchor="center")
        if ylabel:
            sx.tex(r"\rotatebox{90}{" + ylabel + "}", x - 19, y + h / 2, S, TXT, anchor="center", valign="middle")

    def X(self, v):
        a, b = self.xlim
        return self.x + (v - a) / (b - a) * self.w

    def Y(self, v):
        a, b = self.ylim
        return self.y + self.h - (v - a) / (b - a) * self.h


def pq():
    return json.load(open(os.path.join(HERE, "pq.json")))


def pick(rows, tail):
    return next(r for r in rows if r["context"].endswith(tail))


# ================================================================ 1. one decoding step on the hardware
def fig_hbm():
    """Weights stream from memory once per step; scoring more tokens only adds arithmetic."""
    def row(y, n, title):
        sx.tex(title, 0, y + 4, S, NAVY)
        top = y + 9
        # memory: stacked weight slabs
        box(0, top, 40, 34, cyan=True)
        for i in range(5):
            sx.rect(5, top + 5 + i * 5.2, 30, 3.4, fill=fade(CYAN_EDGE, 0.35), stroke=None)
        label("HBM", 20, top + 34 + 7.5, SM, TXT, anchor="center")
        # the stream: the same thickness in both rows
        arrow(43, top + 17, 74, top + 17, color=CYAN_EDGE, w=3.0, head=5)
        math_(r"2P\ \textrm{bytes}", 58.5, top + 10, SM, TXT, anchor="center")
        # compute units: a grid of cores, n columns busy
        box(78, top, 72, 34)
        cols, rows_ = 8, 4
        for c in range(cols):
            for r in range(rows_):
                busy = c < n
                sx.rect(83 + c * 7.9, top + 5 + r * 6.4, 6.0, 4.6,
                        fill=VIOLET if busy else PAPER, stroke=None if busy else fade(BOX_EDGE, 0.5), width=0.4)
        label("SMs", 114, top + 34 + 7.5, SM, TXT, anchor="center")
        flops = r"2P" if n == 1 else r"2PN"
        math_(flops + r"\ \textrm{flops}", 114, top - 2.5, SM, TXT, anchor="center")
        return top + 34 + 10

    y = row(4, 1, r"\textrm{one token}")
    y = row(y + 6, 6, r"$N$\textrm{ tokens, one pass}")
    return y


# ================================================================ 2. the roofline
def fig_roofline():
    """T(N) = max(2P/beta, 2PN/phi) for Qwen3-8B on an H100: flat until the ridge, where trees live."""
    bw, peak, P = 3.35e12, 989e12, 7.57e9            # appendix A
    t = lambda n: max(2 * P / bw, 2 * P * n / peak) * 1e3
    ax = Axes(22, 14, 124, 66, (0, math.log10(2048)), (0, 32),
              [(0, "$1$"), (1, "$10$"), (2, "$10^2$"), (3, "$10^3$")], [0, 10, 20, 30],
              xlabel=r"\textrm{tokens per pass } $N$", ylabel=r"\textrm{ms per pass}")
    # where trees live: tens of nodes
    x0, x1 = ax.X(math.log10(8)), ax.X(math.log10(64))
    sx.rect(x0, ax.y, x1 - x0, ax.h, fill=fade(CYAN_FILL, 0.15), stroke=None)
    label("trees", (x0 + x1) / 2, ax.y + 8, SM, CYAN_EDGE, anchor="center")
    ns = np.logspace(0, math.log10(2048), 200)
    sx.poly([(ax.X(math.log10(n)), ax.Y(t(n))) for n in ns], stroke=NAVY, width=1.1, fill=None, cap="round")
    ridge = peak / bw
    xr = ax.X(math.log10(ridge))
    sx.line(xr, ax.y, xr, ax.y + ax.h, stroke=REF, width=0.6, dash=[0.1, 1.8], cap="round")
    math_(r"N^\ast\!\approx 295", xr, ax.y - 3, SM, REF, anchor="center")
    math_(r"4.5\,\textrm{ms}", ax.X(0) + 3, ax.Y(t(1)) - 3, SM, NAVY)
    return ax.y + ax.h + 20


# ================================================================ 3. plain against speculative decoding
def fig_timeline():
    """On one time axis: one pass per token, against cheap guesses then one pass that keeps several."""
    words = ["The", "sky", "appears", "blue", "because"]
    unit = 26.0                                       # one target pass
    small = 3.2                                       # one draft step

    def lane(y, title, key):
        x = label(title, 0, y, S, NAVY) + 5
        for fill, edge, name in key:
            sx.rect(x, y - 4, 4.5, 4.5, fill=fill, stroke=edge, width=0.5)
            x += 6 + math_(name, x + 6, y, SM, TXT) + 5
        return y + 6

    y = lane(6, "plain", [(BOX_FILL, BOX_EDGE, "p")])
    for i in range(4):
        sx.rect(i * (unit + 2), y, unit, 9, radius=1.5, fill=BOX_FILL, stroke=BOX_EDGE, width=0.6)
        label("pass", i * (unit + 2) + unit / 2, y + 4.5, SM, NAVY, anchor="center", valign="middle")
        chip(words[i], i * (unit + 2) + unit / 2 - chip_w(words[i]) / 2, y + 17, "kept")
    y += 32
    y = lane(y + 4, "speculative", [(CYAN_FILL, CYAN_EDGE, "q"), (BOX_FILL, BOX_EDGE, "p")])
    for i in range(4):
        sx.rect(i * (small + 1.2), y, small, 9, fill=CYAN_FILL, stroke=CYAN_EDGE, width=0.5)
    x = 4 * (small + 1.2) + 1
    sx.rect(x, y, unit, 9, radius=1.5, fill=BOX_FILL, stroke=BOX_EDGE, width=0.6)
    label("pass", x + unit / 2, y + 4.5, SM, NAVY, anchor="center", valign="middle")
    cx = 0
    for i, wd in enumerate(words):
        cx += chip(wd, cx, y + 17, "kept" if i < 4 else "target") + 1.5
    # the time it took
    yt = y + 30
    arrow(0, yt, W - 2, yt, color=AXIS, w=0.5, head=2.6)
    label("time", W - 4, yt + 7, SM, TXT, anchor="right")
    return yt + 8


# ================================================================ 4. Theorem 1 on real distributions
def fig_accept():
    """Target p and draft q after '... light interacts with': the overlap is kept, the target's excess is the
    residual, the draft's excess is what gets rejected."""
    r = pick(pq()["candidates_acceptance"], "interacts with")
    toks = [t.strip() for t in r["tokens"]]
    p, q = np.array(r["p"]), np.array(r["q"])
    top, h, base = 14, 62, 76
    ymax = 0.6
    xs = [16 + i * 22.5 for i in range(len(toks))]
    bw = 14
    Y = lambda v: base - v / ymax * h
    for v in (0.2, 0.4, 0.6):
        sx.line(0, Y(v), W, Y(v), stroke=GRID, width=0.4)
        math_(f"{v:g}", 0, Y(v) - 1.5, SM - 0.4, TXT, anchor="left")
    for x, a, b in zip(xs, p, q):
        lo = min(a, b)
        sx.rect(x, Y(lo), bw, base - Y(lo), fill=VIOLET, stroke=None)                  # kept: min(p, q)
        if a > b:
            sx.rect(x, Y(a), bw, Y(lo) - Y(a), fill=CYAN_FILL, stroke=CYAN_EDGE, width=0.5)  # residual (p - q)+
        elif b > a:
            sx.rect(x, Y(b), bw, Y(lo) - Y(b), fill=PAPER, stroke=DASH, width=0.6, dash=[1.4, 1.1])  # (q - p)+
    sx.line(0, base, W, base, stroke=AXIS, width=0.6)
    for x, tk in zip(xs, toks):
        sx.tex(r"\rotatebox{55}{\textrm{" + tk + "}}", x + bw / 2 + 2, base + 3, SM, TXT, anchor="right",
               valign="top")
    # key
    kx = 8
    sx.rect(kx, 0, 6, 5, fill=VIOLET, stroke=None)
    math_(r"\min(p,q)", kx + 8, 4.6, SM, TXT)
    kx += 46
    sx.rect(kx, 0, 6, 5, fill=CYAN_FILL, stroke=CYAN_EDGE, width=0.5)
    math_(r"(p-q)_+", kx + 8, 4.6, SM, TXT)
    kx += 40
    sx.rect(kx, 0, 6, 5, fill=PAPER, stroke=DASH, width=0.6, dash=[1.4, 1.1])
    math_(r"(q-p)_+", kx + 8, 4.6, SM, TXT)
    math_(rf"\alpha = {r['alpha']:.2f}", W - 2, top + 6, S, NAVY, anchor="right")
    return base + 28


# ================================================================ 5. a round on a chain
def fig_chain():
    """Two rounds: a rejection replaced by a residual sample, and a round where every guess survives."""
    def round_(y, root, guesses, outcome, extra, tau):
        x = 0
        x += chip(root, x, y, "root") + 6
        for g, o in zip(guesses, outcome):
            if o == "x":
                sx.line(x - 6, y, x, y, stroke=DASH, width=0.6, dash=[1.4, 1.0])
            else:
                sx.line(x - 6, y, x, y, stroke=NAVY, width=0.8)
            x += chip(g, x, y, {"k": "kept", "x": "rejected", "-": "faded"}[o]) + 6
        sx.line(x - 6, y, x, y, stroke=CYAN_EDGE, width=0.8)
        w = chip(extra, x, y, "target")
        math_(rf"\tau = {tau}", W, y + 2.2, SM, NAVY, anchor="right")
        return x + w

    label("guesses from $q$, checked left to right", 0, 5, SM, TXT)
    y = 16
    xr = round_(y, "The", ["sky", "appears", "green"], ["k", "k", "x"], "blue", 3)
    label("residual sample", xr - chip_w("blue") / 2, y + 12, SM, CYAN_EDGE, anchor="center")
    y += 30
    xb = round_(y, "of", ["the", "way", "light"], ["k", "k", "k"], "interacts", 4)
    label("bonus from $p$", xb - chip_w("interacts") / 2, y + 12, SM, CYAN_EDGE, anchor="center")
    return y + 15


# ================================================================ 6. Proposition 2
def fig_speedup():
    """S(gamma) for a few acceptance rates at c = 0.12; the best chain at alpha = 0.8 is gamma = 5."""
    c = 0.12
    S_ = lambda a, g: (1 - a ** (g + 1)) / ((1 - a) * (1 + g * c))
    ax = Axes(24, 12, 110, 66, (0, 12), (0.5, 3.5), [0, 4, 8, 12], [1, 2, 3],
              xlabel=r"\textrm{guesses per round } $\gamma$", ylabel=r"\textrm{speedup } $S$")
    sx.line(ax.X(0), ax.Y(1), ax.X(12), ax.Y(1), stroke=REF, width=0.6, dash=[0.1, 1.8], cap="round")
    gs = np.linspace(0, 12, 121)
    for a, col in zip([0.6, 0.7, 0.8, 0.9], SERIES[::-1]):
        sx.poly([(ax.X(g), ax.Y(S_(a, g))) for g in gs], stroke=col, width=1.1, fill=None, cap="round")
        gi = max(range(13), key=lambda g: S_(a, g))
        sx.circle(ax.X(gi), ax.Y(S_(a, gi)), 1.5, fill=col, stroke=None)
        math_(rf"{a:g}", ax.X(12) + 2, ax.Y(S_(a, 12)), SM, col, valign="middle")
    math_(r"\alpha", ax.X(12) + 2, ax.y - 3, SM, TXT)
    g8 = 5
    s8 = S_(0.8, g8)
    math_(rf"\gamma^\ast\!=5,\ S\!=\!{s8:.1f}", ax.X(4) + 1.5, ax.Y(s8) - 5, SM - 0.6, NAVY)
    label("break-even", ax.X(12) - 2, ax.Y(1) + 7, SM, REF, anchor="right")
    return ax.y + ax.h + 20


# ================================================================ 7. a tree and its mask
def fig_treemask():
    """Each node sees the prefix and its own ancestors, so siblings are scored as if alone."""
    nodes = ["blue", "because", "as", "of", "the", "light"]   # 0 root
    parent = [-1, 0, 0, 1, 3, 2]
    # tree
    pos = {0: (0, 22), 1: (36, 12), 2: (36, 34), 3: (78, 12), 4: (106, 12), 5: (66, 34)}
    for i in range(1, len(nodes)):
        (x0, y0), (x1, y1) = pos[parent[i]], pos[i]
        sx.poly([(x0 + chip_w(nodes[parent[i]]), y0), (x1, y1)], stroke=VIOLET, width=0.6, fill=None)
    for i, wd in enumerate(nodes):
        chip(wd, pos[i][0], pos[i][1], "root" if i == 0 else "draft")
    # mask: 3 prefix columns, then the tree block
    top, cell, gap = 52, 8.0, 1.2
    left = 34
    nP = 3
    label("prefix", left + nP * (cell + gap) / 2, top - 3, SM, CYAN_EDGE, anchor="center")
    label("tree", left + nP * (cell + gap) + 4 + len(nodes) * (cell + gap) / 2, top - 3, SM, VIOLET, anchor="center")

    def anc(i, j):
        while i != -1:
            if i == j:
                return True
            i = parent[i]
        return False

    for i, wd in enumerate(nodes):
        y = top + i * (cell + gap)
        label(wd, left - 3, y + cell / 2, SM, NAVY if i == 0 else TXT, anchor="right", valign="middle")
        for j in range(nP):
            sx.rect(left + j * (cell + gap), y, cell, cell, fill=CYAN_FILL, stroke=None)
        for j in range(len(nodes)):
            x = left + nP * (cell + gap) + 4 + j * (cell + gap)
            on = anc(i, j)
            sx.rect(x, y, cell, cell, fill=VIOLET if on else fade(BOX_FILL, 0.2), stroke=None)
    return top + len(nodes) * (cell + gap) + 2


# ================================================================ 8. the two rules on one node
def fig_rules():
    """Draw and match samples once and looks for it among the children; rejection tries the children in turn,
    shrinking the residual each time."""
    half = 72
    # left: draw and match
    label("draw and match", 0, 5, SM, NAVY)
    chip("of", 0, 30, "root")
    kids = ["the", "a", "how"]
    for i, k in enumerate(kids):
        y = 16 + i * 14
        sx.poly([(chip_w("of"), 30), (30, y)], stroke=VIOLET, width=0.6, fill=None)
        chip(k, 30, y, "kept" if k == "the" else "draft")
    math_(r"y \sim p", 54, 12, SM, CYAN_EDGE)
    arrow(58, 14.5, 30 + chip_w("the") + 1.5, 16, color=CYAN_EDGE, w=0.6, head=2.6, bend=0.25)
    # right: recursive rejection
    x0 = half + 6
    label("recursive rejection", x0, 5, SM, NAVY)
    for i in range(3):
        y = 16 + i * 14
        chip(["a", "the", "how"][i], x0, y, ["rejected", "kept", "faded"][i])     # the third is never tried
        # the residual before this try, as a shrinking bar
        bl = 40 - 13 * i
        sx.rect(x0 + 24, y - 2.4, bl, 4.8, fill=CYAN_FILL, stroke=CYAN_EDGE, width=0.4)
        math_(rf"r_{i + 1}", x0 + 24 + bl + 2.5, y, SM, TXT, valign="middle")
    math_(r"r_{i+1} \propto (r_i - q)_+", x0, 63, SM, NAVY)
    sx.line(half, 0, half, 66, stroke=GRID, width=0.5)
    return 66


# ================================================================ 9. the head
def fig_head():
    """Fused taps of the target and the next token's embedding go through one block; the target's own norm and
    output layer read it out, and the prediction feeds back for the next guess."""
    # the target, as a stack of blocks with three taps
    tx, ty, tw = 16, 4, 18
    n = 9
    for i in range(n):
        y = ty + i * 7.2
        sx.rect(tx, y, tw, 5.6, fill=fade(CYAN_EDGE, 0.55), stroke=None)
    label("target", tx + tw / 2, ty + n * 7.2 + 6, SM, TXT, anchor="center")
    taps = {"high": 1, "mid": 4, "low": 7}
    for name_, i in taps.items():
        y = ty + i * 7.2 + 2.8
        sx.circle(tx + tw, y, 1.3, fill=NAVY, stroke=None)
        arrow(tx + tw + 1.5, y, 46, ty + 4 * 7.2 + 2.8, color=NAVY, w=0.5, head=2.2)
        label(name_, tx - 2.5, y, SM - 0.4, TXT, anchor="right", valign="middle")
    # fuse, join, block, read-out
    yc = ty + 4 * 7.2 + 2.8
    box(46, yc - 7, 22, 14)
    label("fuse", 57, yc, SM, NAVY, anchor="center", valign="middle")
    math_(r"e(x_{t+1})", 82, yc - 17, SM, TXT, anchor="center")
    arrow(82, yc - 13, 82, yc - 7.5, color=TXT, w=0.5, head=2.2)
    arrow(68, yc, 74, yc, color=NAVY, w=0.6, head=2.4)
    box(74, yc - 7, 16, 14, cyan=True)
    math_(r"[\,;\,]", 82, yc, SM, NAVY, anchor="center", valign="middle")
    arrow(90, yc, 96, yc, color=NAVY, w=0.6, head=2.4)
    box(96, yc - 7, 24, 14)
    label("block", 108, yc, SM, NAVY, anchor="center", valign="middle")
    arrow(120, yc, 126, yc, color=NAVY, w=0.6, head=2.4)
    sx.rect(126, yc - 7, 24, 14, radius=3, fill=fade(CYAN_EDGE, 0.55), stroke=None)
    math_(r"q_\theta", 138, yc, S, NAVY, anchor="center", valign="middle")
    label("target's lm head", W, yc - 12, SM - 0.4, TXT, anchor="right")
    # feedback for the next guess
    sx.poly([(108, yc + 7), (108, yc + 22), (57, yc + 22), (57, yc + 12)], stroke=VIOLET, width=0.6, fill=None,
            dash=[1.6, 1.2])
    arrow(57, yc + 12, 57, yc + 7.5, color=VIOLET, w=0.6, head=2.4)
    math_(r"\hat h_{t+1}", 82.5, yc + 30, SM, VIOLET, anchor="center")
    return ty + n * 7.2 + 10


# ================================================================ 10. the two gradients
def fig_grads():
    """Gradients in the head's logits after 'Short': the divergence pushes up 'wavelengths', which the draft
    gives almost nothing; total variation barely moves it."""
    r = pick(pq()["candidates_gradient"], "Short")
    toks = [t.strip() for t in r["tokens"]]
    p, q = np.array(r["p"]), np.array(r["q"])
    pr, qr = max(0.0, 1 - p.sum()), max(0.0, 1 - q.sum())      # the rest of the vocabulary as one bucket
    s_all = np.sign(np.append(q, qr) - np.append(p, pr))
    e_s = float((s_all * np.append(q, qr)).sum())
    kl = q - p
    tv = 0.5 * q * (np.sign(q - p) - e_s)
    mid, h = 42, 30
    scale = h / 0.85
    xs = [22 + i * 21.5 for i in range(len(toks))]
    for v in (-0.8, -0.4, 0.4):
        sx.line(0, mid - v * scale, W, mid - v * scale, stroke=GRID, width=0.4)
        math_(f"{v:g}", 0, mid - v * scale - 1.5, SM - 0.4, TXT)
    for x, a, b in zip(xs, kl, tv):
        y0 = mid
        sx.rect(x, min(y0, y0 - a * scale), 7, abs(a) * scale, fill=VIOLET, stroke=None)
        sx.rect(x + 8, min(y0, y0 - b * scale), 7, max(abs(b) * scale, 0.4), fill=SERIES[2], stroke=None)
    sx.line(0, mid, W, mid, stroke=AXIS, width=0.6)
    for x, tk in zip(xs, toks):
        sx.tex(r"\rotatebox{55}{\textrm{" + tk + "}}", x + 9, mid + h + 3, SM, TXT, anchor="right", valign="top")
    sx.rect(6, 0, 6, 5, fill=VIOLET, stroke=None)
    math_(r"\nabla_z \mathrm{KL}", 14, 4.6, SM, TXT)
    sx.rect(60, 0, 6, 5, fill=SERIES[2], stroke=None)
    math_(r"\nabla_z \mathrm{TV}", 68, 4.6, SM, TXT)
    i = int(np.argmax(p - q))
    math_(rf"p={p[i]:.2f},\ q={q[i]:.2f}", xs[i] + 17, mid + kl[i] * -scale - 2, SM, NAVY)
    return mid + h + 30


# ================================================================ 11. the online loop
def fig_online():
    """Serve, verify, keep the free labels, update the head between steps; the weight on old traffic falls to
    the replay rate over one buffer."""
    steps = [("serve", 0, 10), ("verify", 78, 10), ("update", 0, 40), ("buffer", 78, 40)]
    for name_, x, y in steps:
        box(x, y, 64, 16, cyan=(name_ == "buffer"))
        label(name_, x + 32, y + 8, S, NAVY, anchor="center", valign="middle")
    arrow(65, 18, 77, 18)
    arrow(110, 27, 110, 39)
    arrow(77, 48, 65, 48)
    arrow(32, 39, 32, 27)
    math_(r"h_v,\ p(\cdot\,|\,h_v)", 112, 33.5, SM - 0.4, TXT)
    math_(r"B,\ \lambda", 110, 63, SM, TXT, anchor="center")
    # w(n)
    lam, B = 0.25, 100
    ax = Axes(24, 74, 120, 40, (0, 160), (0, 1.05), [(0, "$0$"), (B, "$B$")],
              [(lam, r"$\lambda$"), (1, "$1$")], xlabel=r"\textrm{requests since the switch } $n$",
              ylabel=r"$w$")
    pts = [(ax.X(n), ax.Y(lam + (1 - lam) * max(0.0, 1 - n / B))) for n in np.linspace(0, 160, 50)]
    sx.poly(pts, stroke=NAVY, width=1.1, fill=None, cap="round")
    sx.line(ax.X(0), ax.Y(lam), ax.X(160), ax.Y(lam), stroke=REF, width=0.6, dash=[0.1, 1.8], cap="round")
    return ax.y + ax.h + 20


FIGURES = {"hbm": fig_hbm, "roofline": fig_roofline, "timeline": fig_timeline, "accept": fig_accept,
           "chain": fig_chain, "speedup": fig_speedup, "treemask": fig_treemask, "rules": fig_rules,
           "head": fig_head, "grads": fig_grads, "online": fig_online}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        write(name, FIGURES[name])

"""Figures for the README and the paper, drawn with Splinx from the json files in docs/results/.

    SPLINX_CLI=<splinx>/target/release/splinx-cli PYTHONPATH=<splinx>/clients/python \\
        <splinx>/clients/python/.venv/bin/python docs/figures/figures.py [name ...]

Writes docs/figures/<name>.pdf for the paper and <name>.png for the README (the hero is a GIF and an MP4).
Needs pdftoppm. A result figure whose json does not exist yet is skipped.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from splinx import draw as sx
from splinx import tex as sxtex

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "docs", "results")
OUT = os.path.join(ROOT, "docs", "figures")

# ---------------------------------------------------------------- the design system
# Every figure is built from the values in this block and nothing else.
#
# Type: every glyph is LaTeX in Computer Modern, labels as \textrm, math as math, one typeface for both.
T_HEAD, T_TITLE, T_LABEL, T_SMALL, T_NUM = 12.0, 9.0, 8.0, 7.0, 30.0   # figure title, box titles, labels, ticks, readouts
# Space: one unit. Gutters between boxes 2U, padding inside a box 1.5U, small gaps 1U or U/2.
U = 8.0
PAD, GUTTER = 1.5 * U, 2 * U
HEAD = 3.5 * U                       # a box's title band: content starts this far below its top
TITLE_BASE = PAD + 7.5               # baseline of a box title below the box's top, the same in every box
RADIUS = 0.75 * U                    # corners of boxes; token tags are square, as words on a page are
# Strokes.
S_HAIR, S_THIN, S_EDGE, S_BOLD = 0.5, 0.75, 1.0, 1.5    # grids, draft edges and axes, box outlines, kept path and curves
DASHED, DOTTED = [2.4, 1.8], [0.1, 2.2]
DOT_R, MARK_R, RING_R = 1.8, 2.8, 5.0                   # joints on the kept path; a marker and the ring around it
BAR_H = 6.0                                             # probability bars and legend swatches
# Colour, by role.
NAVY = "#0500B5"                            # ink; what the target kept: the path, min(p, q)
BOX_FILL, BOX_EDGE = "#EDECFF", "#635FED"   # main boxes
CYAN_FILL, CYAN_EDGE = "#C5EEFF", "#1EAAF3" # the target's side: its own token, the text, readouts, equations
CHIP = "#6762D0"                            # draft tokens
VIOLET = "#6B67EE"                          # draft edges, curves
DASH = "#8F89F2"                            # rejected drafts
RESID, RESID_INK = "#7FE5C1", "#1F9C7C"     # the residual (p - q)+ a rejected draft is resampled from
EXCESS = "#BDB9F7"                          # the draft's excess (q - p)+
SERIES = ["#6B67EE", "#93BDF8", "#50B2D7", "#7FE5C1"]
TXT, MUTED = "#333333", "#8A8AA8"
GRID, AXIS, REF = "#DEDEDE", "#262626", "#444444"
PAPER = "#FFFFFF"

sxtex.set_preamble(r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}\usepackage{amsmath,amssymb,graphicx}
\usepackage{xcolor}
\begin{document}
""")


GROUND = [PAPER]     # what fading things fade into: the paper, or the fill of the box they sit in


def fade(color, amount):
    """`color` with `amount` of the ground mixed in (0 = as is, 1 = gone). Stands in for opacity, which LaTeX
    labels don't take."""
    return sx.lerp_color(color, GROUND[0], max(0.0, min(1.0, amount)))


class ground:
    """with ground(BOX_FILL): fades inside a box fade into its fill."""

    def __init__(self, color):
        self.color = color

    def __enter__(self):
        GROUND.insert(0, self.color)

    def __exit__(self, *exc):
        GROUND.pop(0)


def esc(s):
    """Plain text made safe for \\textrm."""
    rep = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%",
           "_": r"\_", "^": r"\^{}", "~": r"\~{}", "<": r"\textless{}", ">": r"\textgreater{}", "'": "'",
           "\n": r"\textbackslash n"}
    return "".join(rep.get(c, c) for c in s)


def rm(s):
    return r"\textrm{" + esc(s) + "}"


def label(s, x, y, size=T_LABEL, color=TXT, anchor="left", valign="baseline", math=False):
    """Text or math in Computer Modern; y is the baseline unless valign says otherwise. Returns the width."""
    return sx.tex(s if math else rm(s), x, y, size, color, anchor=anchor, valign=valign)


def width(s, size=T_LABEL, math=False):
    return sx.texw(s if math else rm(s), size)


def space(size):
    """The width of one interword space at this size (a lone space typesets as nothing)."""
    return width("a a", size) - width("aa", size)


def group(x, y, w, h, title=None, cyan=False, readout=None, color=NAVY):
    """A rounded box holding one group: lavender for the main groups, cyan for the target's side (readouts,
    equations). `title` (LaTeX) sits at the left of the title band and `readout` at its right, on one baseline
    shared by every box. Returns the y where the content starts."""
    fill, edge = (CYAN_FILL, CYAN_EDGE) if cyan else (BOX_FILL, BOX_EDGE)
    sx.rect(x, y, w, h, radius=RADIUS, fill=fill, stroke=edge, width=S_EDGE)
    if title:
        sx.tex(title, x + PAD, y + TITLE_BASE, T_TITLE, color)
    if readout:
        sx.tex(readout, x + w - PAD, y + TITLE_BASE, T_TITLE, color, anchor="right")
    return y + HEAD


def swatch(x, y, color, text, size=T_SMALL):
    """A legend entry: a bar of the colour, then its name, centred on y. Returns the x after it."""
    sx.rect(x, y - BAR_H / 2, 2 * U, BAR_H, fill=color, stroke=None)
    return x + 2.5 * U + sx.tex(text, x + 2.5 * U, y, size, TXT, valign="middle")


def marker(x, y, gone=0.0):
    """The point the eye should follow: a navy dot in a cyan ring."""
    sx.circle(x, y, MARK_R, fill=fade(NAVY, gone), stroke=None)
    sx.circle(x, y, RING_R, fill=None, stroke=fade(CYAN_EDGE, gone), width=S_EDGE)


def write(name, W, draw, margin=GUTTER):
    """Draw twice: once on a tall page to learn where the content ends, then at exactly that height, with the
    layout check. `draw()` returns the y where its content ends. Writes <name>.pdf and a 300 dpi <name>.png."""
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        box = {}
        sx.single(name, W, 2000, lambda: box.update(y=draw()))
        H = int(np.ceil(box["y"] + margin))

        def final():
            draw()
            issues = sx.check()
            if issues:
                raise SystemExit(f"{name}: layout check failed\n  " + "\n  ".join(issues))

        sx.single(name, W, H, final)
        pdf = os.path.join(tmp, name + ".pdf")
        subprocess.run(["cp", pdf, os.path.join(OUT, name + ".pdf")], check=True)
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", pdf, os.path.join(OUT, name)], check=True)
    print(f"wrote docs/figures/{name}.pdf and .png")


def load(name):
    """docs/results/<name>.json, or None before the run that writes it has finished."""
    p = os.path.join(RES, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------------------------------------------------------- plots (for the result figures)
class Axes:
    """A plot in the house style: CM tick labels, a light grid, a dark L-shaped frame."""

    def __init__(self, x, y, w, h, xlim, ylim, xticks, yticks, xlabel=None, ylabel=None):
        """Ticks are values, or (value, LaTeX label) pairs for scales the numbers don't show (log axes).
        Axis labels are LaTeX; the y label is turned to read upwards."""
        self.x, self.y, self.w, self.h, self.xlim, self.ylim = x, y, w, h, xlim, ylim
        xticks = [t if isinstance(t, tuple) else (t, f"${t:g}$") for t in xticks]
        yticks = [t if isinstance(t, tuple) else (t, f"${t:g}$") for t in yticks]
        for v, _ in xticks:
            sx.line(self.X(v), y, self.X(v), y + h, stroke=GRID, width=S_HAIR)
        for v, _ in yticks:
            sx.line(x, self.Y(v), x + w, self.Y(v), stroke=GRID, width=S_HAIR)
        sx.line(x, y, x, y + h, stroke=AXIS, width=S_THIN)
        sx.line(x, y + h, x + w, y + h, stroke=AXIS, width=S_THIN)
        for v, s_ in xticks:
            sx.line(self.X(v), y + h, self.X(v), y + h + 3, stroke=AXIS, width=S_THIN)
            sx.tex(s_, self.X(v), y + h + U, T_SMALL, TXT, anchor="center", valign="middle")
        for v, s_ in yticks:
            sx.line(x - 3, self.Y(v), x, self.Y(v), stroke=AXIS, width=S_THIN)
            sx.tex(s_, x - 0.75 * U, self.Y(v), T_SMALL, TXT, anchor="right", valign="middle")
        if xlabel:
            sx.tex(xlabel, x + w / 2, y + h + 2.75 * U, T_LABEL, TXT, anchor="center", valign="middle")
        if ylabel:
            sx.tex(r"\rotatebox{90}{" + ylabel + "}", x - 3.75 * U, y + h / 2, T_LABEL, TXT, anchor="center",
                   valign="middle")

    def X(self, v):
        a, b = self.xlim
        return self.x + (v - a) / (b - a) * self.w

    def Y(self, v):
        a, b = self.ylim
        return self.y + self.h - (v - a) / (b - a) * self.h

    def series(self, xs, ys, color, scatter=None):
        """A solid line with round markers; `scatter` = (xs, ys) of per-prompt points drawn faintly behind."""
        if scatter is not None:
            for px, py in zip(*scatter):
                sx.circle(self.X(px), self.Y(py), 1.1, fill=fade(color, 0.6), stroke=None)
        pts = [(self.X(a), self.Y(b)) for a, b in zip(xs, ys)]
        sx.poly(pts, stroke=color, width=S_BOLD, fill=None, cap="round")
        for px, py in pts:
            sx.circle(px, py, DOT_R, fill=color, stroke=None)

    def vref(self, v, color=REF):
        """A dotted vertical reference line."""
        sx.line(self.X(v), self.y, self.X(v), self.y + self.h, stroke=color, width=S_EDGE, dash=DOTTED,
                cap="round")


def legend_top(items, cx, y):
    """A one-line legend centred at cx: a short line with a marker, then the name, for each (name, colour)."""
    gap = GUTTER
    widths = [2.5 * U + sx.texw(n, T_SMALL) for n, _ in items]
    x = cx - (sum(widths) + gap * (len(items) - 1)) / 2
    for (name, color), w in zip(items, widths):
        sx.line(x, y, x + 2 * U, y, stroke=color, width=S_BOLD, cap="round")
        sx.circle(x + U, y, DOT_R, fill=color, stroke=None)
        sx.tex(name, x + 2.5 * U, y, T_SMALL, TXT, valign="middle")
        x += w + gap


# ---------------------------------------------------------------- tokens and trees
def show(token):
    """A token as it reads on a tag: no surrounding spaces, a visible newline."""
    s = token.strip(" ")
    return s.replace("\n", "\u21b5") if s else "\u2423"


TAG_H, TAG_PAD = 14.0, 5.0            # token tags: height, and the padding left and right of the word


def tag_w(token):
    return width(show(token), T_LABEL) + 2 * TAG_PAD


def tag(token, x, y, kind="draft", gone=0.0, word=True):
    """A token tag, left edge at x, centred on y. Returns its width.

    kind: "kept" (navy: the root and what the target agreed with), "draft" (periwinkle), "rejected" (pale),
    "bonus" (the target's own token, in a cyan box). `gone` fades it into the ground; `word=False` draws the
    plate without its word.
    """
    w = tag_w(token)
    top = y - TAG_H / 2
    if kind == "bonus":
        sx.rect(x, top, w, TAG_H, fill=fade(CYAN_FILL, gone), stroke=fade(CYAN_EDGE, gone), width=S_EDGE)
        ink = fade(NAVY, gone)
    else:
        pale = 0.6 if kind == "rejected" else 0.0
        fill = fade(NAVY if kind == "kept" else CHIP, pale + (1 - pale) * gone)
        sx.rect(x, top, w, TAG_H, fill=fill, stroke=None)
        ink = sx.lerp_color(PAPER, fill, gone)
    if word:
        label(show(token), x + w / 2, y, T_LABEL, ink, anchor="center", valign="middle")
    return w


def edge(x0, y0, x1, y1, kind="draft", gone=0.0, upto=1.0):
    """Parent right edge to child left edge. It leaves and arrives level: a short straight run at both ends
    with a smooth bend between, so every edge meets its tags at a right angle. `upto` draws only the first
    part of it (for growing edges)."""
    run = min(U, (x1 - x0) / 4)
    pts = [(x0, y0)]
    for i in range(33):
        u = i / 32
        pts.append((x0 + run + (x1 - x0 - 2 * run) * u, y0 + (y1 - y0) * u * u * (3 - 2 * u)))
    pts.append((x1, y1))
    if upto < 1:
        pts = pts[: max(2, int(len(pts) * upto))]
    if kind == "kept":
        sx.poly(pts, stroke=fade(NAVY, gone), width=S_BOLD, fill=None, cap="round")
    elif kind == "rejected":
        sx.poly(pts, stroke=fade(DASH, gone), width=S_THIN, fill=None, dash=DASHED)
    else:
        sx.poly(pts, stroke=fade(VIOLET, 0.3 + 0.7 * gone), width=S_THIN, fill=None)


def tree_layout(nodes):
    """Depth to the right; leaves on consecutive rows in depth-first order, parents centred on their
    children. Returns ([(depth, row)], children)."""
    kids = [[] for _ in nodes]
    for i, n in enumerate(nodes):
        if n["parent"] >= 0:
            kids[n["parent"]].append(i)
    row, nxt = [0.0] * len(nodes), [0]

    def visit(i):
        if not kids[i]:
            row[i], nxt[0] = nxt[0], nxt[0] + 1
            return
        for c in kids[i]:
            visit(c)
        row[i] = (row[kids[i][0]] + row[kids[i][-1]]) / 2

    visit(0)
    return [(n["depth"], row[i]) for i, n in enumerate(nodes)], kids


BONUS_GAP = 3 * U                     # from the last kept tag to the target's own token


def fit_tree(rnd, w, h, max_gap=7 * U, max_row=3.5 * U):
    """Lay a round's tree out to fill a w x h area: columns as wide as their widest tag, the gap between
    columns and the row pitch stretched to the area (up to a limit), the result centred in it.
    Returns (left-edge x and centre y of every tag relative to the area, tag widths, x of the bonus tag)."""
    nodes = rnd["nodes"]
    pos, _ = tree_layout(nodes)
    ws = [tag_w(n["text"]) for n in nodes]
    depth = max(p[0] for p in pos)
    rows = max(p[1] for p in pos)
    col_w = [max(ws[i] for i in range(len(nodes)) if pos[i][0] == d) for d in range(depth + 1)]
    last = rnd["path"][-1]

    def extent(gap):
        colx = [sum(col_w[:d]) + gap * d for d in range(depth + 1)]
        bonus = colx[pos[last][0]] + ws[last] + BONUS_GAP
        return colx, bonus, max(colx[-1] + col_w[-1], bonus + tag_w(rnd["bonus"]))

    slack = w - extent(0)[2]
    gap = max(2 * U, min(max_gap, slack / depth))
    rowh = min(max_row, (h - TAG_H) / max(rows, 1))
    colx, bonus, right = extent(gap)
    ox, oy = (w - right) / 2, (h - rows * rowh) / 2
    return [(ox + colx[d], oy + r * rowh) for d, r in pos], ws, ox + bonus


def draw_tree(rnd, place, ws, state=None, gone=None, grow=None, words=True):
    """state: node -> "draft" | "kept" | "rejected". gone: node -> fade. grow: node -> 0..1 how far it has
    appeared (edge drawn first, then the tag). words=False leaves the root's and the kept tags' words out (they
    are in flight)."""
    nodes = rnd["nodes"]
    state, gone, grow = state or {}, gone or {}, grow or {}
    edges = []
    for i, n in enumerate(nodes):
        p = n["parent"]
        g = grow.get(i, 1.0)
        if p < 0 or g <= 0 or gone.get(i, 0.0) >= 0.97:
            continue
        edges.append((state.get(i, "draft") == "kept", place[p][0] + ws[p], place[p][1], place[i][0], place[i][1],
                      state.get(i, "draft"), gone.get(i, 0.0), min(1.0, g * 2)))
    for _, *e in sorted(edges, key=lambda e: e[0]):     # the kept path on top of the drafts beside it
        edge(*e)
    for i, n in enumerate(nodes):
        g = grow.get(i, 1.0)
        if (g <= 0.5 and i) or gone.get(i, 0.0) >= 0.97:
            continue
        a = 0.0 if i == 0 else 1 - min(1.0, (g - 0.5) * 2)
        kind = "kept" if i == 0 else state.get(i, "draft")
        tag(n["text"], place[i][0], place[i][1], kind, max(a, gone.get(i, 0.0)),
            word=words or state.get(i) != "kept")
    # Joints where the kept path leaves one tag and enters the next, centred on the tags' edges.
    for i in range(1, len(nodes)):
        if state.get(i) == "kept" and grow.get(i, 1.0) >= 1:
            p = nodes[i]["parent"]
            c = fade(NAVY, gone.get(i, 0.0))
            sx.circle(place[p][0] + ws[p], place[p][1], DOT_R, fill=c, stroke=None)
            sx.circle(place[i][0], place[i][1], DOT_R, fill=c, stroke=None)


def bonus_tag(rnd, place, ws, bx, shown=1.0):
    """The target's own token after the last kept tag, joined to it like the rest of the kept path."""
    last = rnd["path"][-1]
    x0, y = place[last][0] + ws[last], place[last][1]
    edge(x0, y, bx, y, "kept", upto=shown)
    tag(rnd["bonus"], bx, y, "bonus", 1 - shown)
    sx.circle(x0, y, DOT_R, fill=NAVY, stroke=None)
    if shown >= 1:
        sx.circle(bx, y, DOT_R, fill=NAVY, stroke=None)


def verdict(rnd):
    keep = set(rnd["path"])
    return {i: ("kept" if i in keep else "rejected") for i in range(1, len(rnd["nodes"]))}


def best_round(ex):
    return max(ex["rounds"], key=lambda r: (len(r["path"]), len(r["nodes"])))


def written(x, y, size, context, kept, bonus):
    """The text a round wrote: the context in grey, the kept drafts underlined in navy, the target's own token
    underlined in cyan."""
    x += label(context.strip(), x, y, size, MUTED) + space(size)
    toks = kept + [bonus]
    for k, tok in enumerate(toks):
        if k:
            x += space(size) * (len(tok) - len(tok.lstrip(" ")))
        mine = k == len(toks) - 1
        w = label(tok.strip(" "), x, y, size, NAVY)
        sx.line(x, y + 3, x + w, y + 3, stroke=CYAN_EDGE if mine else NAVY, width=S_EDGE)
        x += w
    return x


# ---------------------------------------------------------------- figure: the method
def fig_method():
    ex = load("example_tree")
    if ex is None:
        print("skip method: no docs/results/example_tree.json (run docs/figures/example.py)")
        return
    rnd = best_round(ex)
    nodes, path = rnd["nodes"], rnd["path"]
    N = len(nodes)
    # Two columns on the 8 pt grid, the same split in both rows.
    W = 560
    X0 = GUTTER
    LEFT = 40 * U
    RX = X0 + LEFT + GUTTER
    RIGHT = W - GUTTER - RX
    ROW1 = 23 * U

    def draw():
        y0 = GUTTER

        # ---- (a) the draft tree, each draft with the probability q gave it
        top = group(X0, y0, LEFT, ROW1, r"\textrm{(a) draft tree from } $q$", readout=r"\textrm{" + esc(ex["draft"].split("/")[-1]) + "}")
        area_h = ROW1 - HEAD - PAD - U                       # U at the bottom for the last row's probability
        place, ws, bx = fit_tree(rnd, LEFT - 2 * PAD, area_h)
        place = [(X0 + PAD + px, top + py) for px, py in place]
        with ground(BOX_FILL):
            draw_tree(rnd, place, ws, verdict(rnd))
            for i in range(1, N):
                x, y = place[i]
                q = nodes[i]["q"]
                label("1" if q >= 0.995 else f".{round(q * 100):02d}", x, y + TAG_H / 2 + U, T_SMALL,
                      NAVY if i in path else fade(VIOLET, 0.35))
            bonus_tag(rnd, place, ws, X0 + PAD + bx)
            by = place[path[-1]][1]
            label("target's own", X0 + PAD + bx, by + TAG_H / 2 + U, T_SMALL, CYAN_EDGE)

        # ---- the rule that keeps the output exact, beside (a)
        group(RX, y0, RIGHT, ROW1, r"\textrm{exact for } $p$", cyan=True)
        cx = RX + RIGHT / 2
        body = ROW1 - HEAD - PAD
        eqs = [r"$x \sim q:\ \ \textrm{keep with prob. } \min\!\Bigl(1, \dfrac{p(x)}{q(x)}\Bigr)$",
               r"$\textrm{else}\ \ y \sim \dfrac{(p - q)_+}{\lVert (p - q)_+ \rVert_1}$",
               r"$\alpha = \sum_x \min(p, q) = 1 - \mathrm{TV}(p, q)$"]
        for k, e in enumerate(eqs):
            sx.tex(e, cx, y0 + HEAD + body * (k + 0.5) / 3, T_TITLE + 0.5, NAVY, anchor="center", valign="middle",
                   maxw=RIGHT - 2 * PAD)

        # ---- (b) the attention mask of the one target pass
        by0 = y0 + ROW1 + GUTTER
        pre = 4
        lab_w = max(width(show(n["text"]), T_LABEL) for n in nodes) + U
        cell = (LEFT - 2 * PAD - lab_w - U) / (pre + N)
        ROW2 = HEAD + 1.5 * U + N * cell + PAD
        top = group(X0, by0, LEFT, ROW2, r"\textrm{(b) one target pass: who attends to whom}")
        grid_top = top + 1.5 * U
        mx = X0 + PAD + lab_w
        label("prefix", mx + pre * cell / 2, grid_top - U / 2, T_SMALL, CYAN_EDGE, anchor="center")
        label("tree", mx + pre * cell + U + N * cell / 2, grid_top - U / 2, T_SMALL, VIOLET, anchor="center")
        anc = []
        for i in range(N):
            a, j = set(), i
            while j >= 0:
                a.add(j)
                j = nodes[j]["parent"]
            anc.append(a)
        on = set(path)
        inset = 0.75
        for i in range(N):
            y = grid_top + i * cell
            label(show(nodes[i]["text"]), mx - U, y + cell / 2, T_LABEL, NAVY if i in on else TXT, anchor="right",
                  valign="middle")
            for c in range(pre):
                sx.rect(mx + c * cell + inset, y + inset, cell - 2 * inset, cell - 2 * inset, fill=CYAN_FILL,
                        stroke=None)
            for j in range(N):
                x = mx + pre * cell + U + j * cell
                col = (NAVY if (i in on and j in on) else CHIP) if j in anc[i] else PAPER
                sx.rect(x + inset, y + inset, cell - 2 * inset, cell - 2 * inset, fill=col, stroke=None)

        # ---- (c) what the round wrote; under it what a round is worth, in a cyan box of its own
        CH = 11 * U
        top = group(RX, by0, RIGHT, CH, r"\textrm{(c) one pass wrote}")
        ty = top + 1.5 * U
        written(RX + PAD, ty, T_TITLE + 1, rnd["context"], [nodes[i]["text"] for i in path[1:]], rnd["bonus"])
        ny = by0 + CH - PAD
        nw = sx.tex(rf"$\tau = {len(path)}$", RX + PAD, ny, 16, NAVY)
        label("tokens per target pass", RX + PAD + nw + U, ny, T_LABEL, TXT)

        fy = by0 + CH + GUTTER
        fh = by0 + ROW2 - fy
        group(RX, fy, RIGHT, fh, r"\textrm{a chain of } $\gamma$ \textrm{ drafts}", cyan=True)
        body = fh - HEAD - PAD
        eqs = [r"$\mathbb{E}[\tau] = \dfrac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$",
               r"$S = \dfrac{\mathbb{E}[\tau]}{1 + \gamma c}$"]
        for k, e in enumerate(eqs):
            sx.tex(e, cx, fy + HEAD + body * (k + 0.5) / 2, T_TITLE + 0.5, NAVY, anchor="center", valign="middle")
        return by0 + ROW2

    write("method", W, draw)


# ---------------------------------------------------------------- figure: the README animation
def hero_parts():
    """The recorded run, the rounds the animation plays, and the text generated before them."""
    ex = load("example_tree")
    # The first round's root is the chat template's newline; start where the drafts read as words.
    first = next(i for i, r in enumerate(ex["rounds"]) if r["context"].strip() or len(r["path"]) > 1)
    lead = "".join(r["nodes"][i]["text"] for r in ex["rounds"][:first] for i in r["path"][1:])
    lead += "".join(r["bonus"] for r in ex["rounds"][:first])
    return ex, ex["rounds"][first:], lead


# The roofline of one target pass, from the numbers derived in the write-up: Qwen3-8B in bf16 reads
# 2P = 15.1 GB of weights per pass, an H100 streams beta = 3.35 TB/s and computes phi = 989 TFLOP/s.
ROOF_BYTES, ROOF_BW, ROOF_FLOPS = 15.1e9, 3.35e12, 989e12


def pass_ms(n):
    """Time of one forward pass that scores n tokens: max(2P / beta, 2PN / phi), with P = bytes / 2."""
    return 1e3 * np.maximum(ROOF_BYTES / ROOF_BW, ROOF_BYTES * n / ROOF_FLOPS)


RIDGE = ROOF_FLOPS / ROOF_BW          # tokens per pass where the two limits meet, about 295
DRAFT_COST = 0.12                     # c: a draft step's cost relative to a target pass, as in the write-up


def speedup(a, g, c=DRAFT_COST):
    """Expected speedup of a chain of g drafts accepted with probability a each."""
    return (1 - a ** (g + 1)) / ((1 - a) * (1 + g * c))


def smooth(v):
    """Smootherstep on [0, 1]: no velocity and no acceleration at either end."""
    v = max(0.0, min(1.0, v))
    return v * v * v * (v * (6 * v - 15) + 10)


def roofline_panel(x, y, w, h, n):
    """Time per target pass against tokens scored in it; a marker at the tree being verified (n, a float while
    the tree grows)."""
    top = group(x, y, w, h, r"\textrm{why a tree is free}",
                readout=rf"$N = {max(1, round(n))}$\textrm{{: {pass_ms(max(1, round(n))):.1f} ms}}")
    sx.tex(r"$T(N) = \max\bigl(2P/\beta,\ 2PN/\varphi\bigr)$", x + PAD, top + U / 2, T_LABEL, TXT, valign="middle")
    sx.tex(r"\textrm{Qwen3-8B, H100}", x + w - PAD, top + U / 2, T_SMALL, MUTED, anchor="right", valign="middle")
    ax_x, ax_y = x + PAD + 4.5 * U, top + 2.5 * U
    ax_w, ax_h = x + w - PAD - U / 2 - ax_x, y + h - PAD - 3.5 * U - ax_y
    with ground(BOX_FILL):
        ax = Axes(ax_x, ax_y, ax_w, ax_h, (0, np.log10(4096)), (np.log10(2), 2),
                  [(np.log10(v), f"${v}$") for v in (1, 16, 256, 4096)],
                  [(np.log10(v), f"${v}$") for v in (3, 10, 30, 100)],
                  xlabel=r"\textrm{tokens per pass } $N$", ylabel=r"\textrm{ms per pass}")
        ax.vref(np.log10(RIDGE))
        sx.tex(rf"$N^\star \approx {RIDGE:.0f}$", ax.X(np.log10(RIDGE)) - U / 2, ax_y + U, T_SMALL, REF,
               anchor="right", valign="middle")
        ns = np.logspace(0, np.log10(4096), 120)
        sx.poly([(ax.X(np.log10(v)), ax.Y(np.log10(pass_ms(v)))) for v in ns], stroke=VIOLET, width=S_BOLD,
                fill=None, cap="round")
        flat = ax.Y(np.log10(pass_ms(1)))
        sx.tex(r"\textrm{memory-bound}", ax.X(np.log10(2.2)), flat - 1.25 * U, T_SMALL, VIOLET, valign="middle")
        # Plain decoding scores one token; this round's pass scores the whole tree, at the same cost.
        sx.circle(ax.X(0), flat, DOT_R, fill=MUTED, stroke=None)
        marker(ax.X(np.log10(max(1.0, n))), ax.Y(np.log10(pass_ms(max(1.0, n)))))


def pq_panel(x, y, w, h, node, kept_child, appear, show_p):
    """The node being checked: target p against draft q over the next token, as a small table, and beside it
    their overlap alpha. `appear` grows the bars and fades the numbers in; before the target's pass
    (`show_p` false) the draft's proposals stand alone."""
    name = show(node["text"])
    top = group(x, y, w, h, r"\textrm{after ``" + esc(name) + r"'': target } $p$ \textrm{ against draft } $q$")
    aw = 16 * U                                        # the alpha box on the right
    ax0 = x + w - PAD - aw
    # Columns: token | bar | p | q.
    lab_r = x + PAD + 7.5 * U
    bx = lab_r + U
    q_r = ax0 - GUTTER
    p_r = q_r - 4.5 * U
    bw = p_r - 4.5 * U - bx
    rows = node["next"][:6]
    rh = 2 * U
    drafted = node["alpha"] is not None             # the draft ran here (not at the last level's leaves)
    head_y = top + U / 2
    with ground(BOX_FILL):
        ink = fade(TXT, 1 - appear)
        sx.tex(r"\textrm{next token}", lab_r, head_y, T_SMALL, MUTED, anchor="right", valign="middle")
        if drafted:
            sx.tex(r"$q$", q_r, head_y, T_LABEL, CHIP, anchor="right", valign="middle")
        if show_p or not drafted:
            sx.tex(r"$p$", p_r, head_y, T_LABEL, NAVY, anchor="right", valign="middle")
        for j, r in enumerate(rows):
            cy = top + 1.5 * U + j * rh + rh / 2
            p_, q_ = r["p"] * appear, (r["q"] or 0) * appear
            mine = r["text"] == kept_child and (show_p or not drafted)
            label(show(r["text"]), lab_r, cy, T_LABEL, NAVY if mine else TXT, anchor="right", valign="middle")
            sx.rect(bx, cy - BAR_H / 2, bw, BAR_H, fill=PAPER, stroke=None)
            if not drafted:                             # a leaf of the tree: the target alone
                sx.rect(bx, cy - BAR_H / 2, bw * p_, BAR_H, fill=CYAN_EDGE, stroke=None)
            elif not show_p:                            # while the tree grows: the draft's proposals alone
                sx.rect(bx, cy - BAR_H / 2, bw * q_, BAR_H, fill=CHIP, stroke=None)
            else:
                m = min(p_, q_)
                sx.rect(bx, cy - BAR_H / 2, bw * m, BAR_H, fill=NAVY, stroke=None)
                if abs(p_ - q_) * bw > 0.2:
                    sx.rect(bx + bw * m, cy - BAR_H / 2, bw * abs(p_ - q_), BAR_H,
                            fill=RESID if p_ > q_ else EXCESS, stroke=None)
            if show_p or not drafted:
                sx.tex(rf"${r['p']:.2f}$", p_r, cy, T_SMALL, ink, anchor="right", valign="middle")
            if drafted:
                sx.tex(rf"${r['q']:.2f}$", q_r, cy, T_SMALL, ink, anchor="right", valign="middle")
        ky, kx = y + h - PAD - BAR_H / 2, x + PAD
        if not drafted:
            swatch(kx, ky, CYAN_EDGE, r"\textrm{the target alone: no draft at the last level}")
        elif not show_p:
            swatch(kx, ky, CHIP, r"\textrm{what the draft proposes}")
        else:
            kx = swatch(kx, ky, NAVY, r"$\min(p, q)$\textrm{ kept}") + GUTTER
            kx = swatch(kx, ky, RESID, r"$(p - q)_+$\textrm{ resampled}") + GUTTER
            swatch(kx, ky, EXCESS, r"$(q - p)_+$\textrm{ excess}")

    # The overlap, in its own cyan box: formula, value, what it means, on fixed lines.
    ay0, ah = top, y + h - PAD - top
    group(ax0, ay0, aw, ah, cyan=True)
    cx = ax0 + aw / 2
    sx.tex(r"$\begin{aligned}\alpha &= \textstyle\sum_x \min(p, q)\\ &= 1 - \mathrm{TV}(p, q)\end{aligned}$", cx,
           ay0 + PAD + 1.5 * U, T_TITLE, NAVY, anchor="center", valign="middle")
    vy, cy = ay0 + ah - PAD - 4.5 * U, ay0 + ah - PAD - U / 2
    with ground(CYAN_FILL):
        if drafted and show_p:
            sx.tex(rf"${node['alpha']:.2f}$", cx, vy, T_NUM, fade(NAVY, 1 - appear), anchor="center",
                   valign="middle")
            sx.tex(r"\textrm{chance a draft is kept}", cx, cy, T_SMALL, TXT, anchor="center", valign="middle")
        elif not drafted:
            tag(node["argmax"], cx - tag_w(node["argmax"]) / 2, vy, "bonus", 1 - appear)
            sx.tex(r"\textrm{the target's own token}", cx, cy, T_SMALL, TXT, anchor="center", valign="middle")
        else:
            sx.tex(r"\textrm{--}", cx, vy, T_NUM, fade(NAVY, 0.6), anchor="center", valign="middle")
            sx.tex(r"\textrm{known after the pass}", cx, cy, T_SMALL, TXT, anchor="center", valign="middle")


SURF_AZ = 122


def surface_panel(x, y, w, h, alpha_hat, shown, gamma, time):
    """The expected speedup over (alpha, gamma) with the run's mean alpha so far on it (`shown` fades the
    point in); a slow camera swing."""
    s_ = speedup(alpha_hat, gamma) if alpha_hat else None
    top = group(x, y, w, h, r"\textrm{expected speedup } $S(\alpha, \gamma)$",
                readout=rf"$\hat\alpha = {alpha_hat:.2f}$\textrm{{: }}$S = {s_:.2f}$" if shown >= 0.5 else None)
    box = ((0.1, 0.9), (1, 8), (0, 3.5))
    (a0, a1), (g0, g1), (z0, z1) = box
    az = SURF_AZ + 12 * np.sin(2 * np.pi * time)
    foot = 2.5 * U                                     # the legend line under the scene
    sc = sx.Scene3D(w - 2 * PAD, h - HEAD - PAD - foot, az=az, el=22, box=box, aspect=(1, 1, 0.6), margin=4,
                    zoom=1.2, ox=x + PAD, oy=top)
    A, G = np.meshgrid(np.linspace(a0, a1, 40), np.linspace(g0, g1, 32), indexing="ij")
    Z = np.minimum(speedup(A, G), z1)
    sc.surface(A, G, Z, stops=[(0, "#CFE0FC"), (0.3, SERIES[1]), (0.7, VIOLET), (1, NAVY)], zlim=(z0, z1),
               shade=0.3)
    sc.surface(A, G, np.ones_like(Z), stops=[(0, RESID), (1, RESID)], alpha=70, shade=0.0)
    sc.place()
    def at(a_, g_, z_):
        P = sc.proj(np.array([a_]), np.array([g_]), np.array([z_]))
        return float(np.ravel(P[0])[0]), float(np.ravel(P[1])[0])

    # The floor, an S axis at its left-most corner, and the axis names on the two edges nearest the viewer.
    frame = "#B9B6E8"
    sc.lines([([a0, a1, a1, a0, a0], [g0, g0, g1, g1, g0], [0] * 5)], col=frame, w=S_HAIR, hidden=True)
    ca, cg = min(((a_, g_) for a_ in (a0, a1) for g_ in (g0, g1)), key=lambda c: at(c[0], c[1], 0)[0])
    sc.lines([([ca, ca], [cg, cg], [0, z1])], col=frame, w=S_HAIR, hidden=False)
    gs = np.linspace(g0, g1, 60)
    even = []                                          # where S = 1 on the surface: alpha by bisection
    for g in gs:
        lo, hi = 0.0, a1
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if speedup(mid, g) < 1 else (lo, mid)
        even.append(lo)
    even = np.array(even)
    keep = even >= a0
    if keep.sum() > 1:
        sc.lines([(even[keep], gs[keep], np.ones(keep.sum()))], col=RESID_INK, w=S_EDGE)
    am, gm = 0.5 * (a0 + a1), 0.5 * (g0 + g1)
    ax_, ay_ = max((at(am, g_, 0) for g_ in (g0, g1)), key=lambda p_: p_[1])
    gx_, gy_ = max((at(a_, gm, 0) for a_ in (a0, a1)), key=lambda p_: p_[1])
    mid_x = at(am, gm, 0)[0]
    for text, px, py in ((r"$\alpha$", ax_, ay_), (r"$\gamma$", gx_, gy_)):
        sx.tex(text, px + (U if px > mid_x else -U), py + U, T_LABEL, TXT, anchor="center", valign="middle")
    px, py = at(ca, cg, z1)
    sx.tex(r"$S$", px - U, py + U / 2, T_LABEL, TXT, anchor="center", valign="middle")
    if alpha_hat and shown > 0:
        # The point rises from the floor to the surface as it appears (and sinks back as the loop closes).
        sc.lines([([alpha_hat] * 2, [gamma] * 2, [0, s_ * shown])], col=NAVY, w=S_THIN, dash=DASHED, hidden=False)
        sx.circle(*at(alpha_hat, gamma, 0), DOT_R * 0.8, fill=NAVY, stroke=None)
        marker(*at(alpha_hat, gamma, s_ * shown))
    ky = y + h - PAD - BAR_H / 2
    swatch(x + PAD, ky, sx.lerp_color(RESID, BOX_FILL, 0.5), r"\textrm{break-even } $S = 1$")
    sx.tex(rf"$\gamma = {gamma},\ c = {DRAFT_COST}$", x + w - PAD, ky, T_SMALL, TXT, anchor="right",
           valign="middle")


def tau_panel(x, y, w, h, taus, count, mean=None, gamma=3):
    """Tokens per target pass: the count of the round in play (or the mean once all are done), and a bar per
    round. taus: tau of each round, None for those not played yet."""
    group(x, y, w, h, r"\textrm{tokens per pass}", cyan=True)
    cx = x + w / 2
    n_rounds = len(taus)
    with ground(CYAN_FILL):
        sx.tex(rf"${mean:.1f}$" if mean is not None else rf"${count}$", cx, y + HEAD + 3 * U, T_NUM,
               fade(NAVY, 0.55 if (mean is None and count == 0) else 0), anchor="center", valign="middle")
        sx.tex(r"$\bar\tau$\textrm{, the mean}" if mean is not None else r"$\tau$\textrm{, this round}", cx,
               y + HEAD + 6.5 * U, T_SMALL, TXT, anchor="center", valign="middle")
        # One bar per round, as tall as its tau out of the gamma + 1 a round can reach.
        bw_, gap = 2 * U, U
        base, full = y + h - PAD - 1.5 * U, 7 * U
        bx = cx - (n_rounds * bw_ + (n_rounds - 1) * gap) / 2
        sx.line(bx - U / 2, base, bx + n_rounds * (bw_ + gap) - gap + U / 2, base, stroke=AXIS, width=S_THIN)
        for j, t in enumerate(taus):
            xj = bx + j * (bw_ + gap)
            sx.rect(xj, base - full, bw_, full, fill=fade(PAPER, 0.35), stroke=None)
            frac = t / (gamma + 1) if t is not None else 0.0
            if frac > 0:
                sx.rect(xj, base - full * frac, bw_, full * frac, fill=NAVY, stroke=None)
            sx.tex(rf"${j + 1}$", xj + bw_ / 2, base + U, T_SMALL, TXT, anchor="center", valign="middle")


def hero_anim():
    """The README animation as an sx.Anim. Real rounds of one generation. Each round the draft tree grows
    level by level while the roofline marker counts the tokens one pass will score; then a point carries the
    verdict down the kept path, and at each node the panel below shows the target's and the draft's real
    next-token distributions and their overlap; the mean alpha so far moves the point on the speedup surface;
    rejected drafts fade, and the kept tags become words and rise into the sentence. The last second fades
    back to the first frame, so the loop has no cut."""
    ex, rounds, lead = hero_parts()
    depth = ex["depth"]
    GROW, HOLD, JUDGE, SETTLE, FLY, END, OUT = 0.55, 0.2, 2.6, 0.35, 0.9, 2.6, 0.7
    per = GROW * depth + HOLD + JUDGE + SETTLE + FLY
    total = per * len(rounds) + END
    T_SENT = 11.0
    sp = space(T_SENT)
    words = [[r["nodes"][i]["text"] for i in r["path"][1:]] + [r["bonus"]] for r in rounds]
    n_total = sum(len(r) for r in words)
    # alpha at every node the verdict visits, in play order, for the running mean.
    checked = [[r["nodes"][i]["alpha"] for i in r["path"] if r["nodes"][i]["alpha"] is not None] for r in rounds]

    # Geometry on the 8 pt grid: title; the sentence; row C: tree | tau | roofline; row D: p and q | surface.
    W = 800
    X0 = GUTTER
    sent_y, sent_h = GUTTER + 2.5 * U, 5 * U
    row_c, row_c_h = sent_y + sent_h + GUTTER, 24 * U
    tree_w, tau_w = 44 * U, 13 * U
    tau_x = X0 + tree_w + GUTTER
    roof_x = tau_x + tau_w + GUTTER
    side_w = W - X0 - roof_x
    row_d, row_d_h = row_c + row_c_h + GUTTER, 22 * U
    pq_w = tree_w + GUTTER + tau_w
    H = row_d + row_d_h + GUTTER
    TEXT_X, TEXT_Y = X0 + PAD, sent_y + sent_h / 2 + 3.8
    area = (X0 + PAD, row_c + HEAD, tree_w - 2 * PAD, row_c_h - HEAD - PAD)
    fits = [fit_tree(r, area[2], area[3]) for r in rounds]

    def sentence_x(tokens):
        x = TEXT_X + width(lead.strip(), T_SENT)
        starts = []
        for tok in tokens:
            x += sp * (len(tok) - len(tok.lstrip(" ")))
            starts.append(x)
            x += width(tok.strip(" "), T_SENT)
        return x, starts

    def scene(time):
        s_ = time * total
        k = min(int(s_ // per), len(rounds) - 1)
        u = s_ - k * per
        rnd = rounds[k]
        nodes, path = rnd["nodes"], rnd["path"]
        done = s_ >= per * len(rounds)
        out = smooth((s_ - (total - OUT)) / OUT) if done else 0.0       # the fade back to the first frame
        sx.rect(0, 0, W, H, fill=PAPER, stroke=None)
        hw = sx.tex(r"\textrm{\textbf{Slipstream}}", X0, GUTTER + 1.25 * U, T_HEAD, NAVY)
        sx.tex(r"\textrm{draft a tree with } $q$\textrm{, verify it with } $p$\textrm{ in one pass, keep what } "
               r"$p$ \textrm{ agrees with}", X0 + hw + GUTTER, GUTTER + 1.25 * U, T_TITLE, NAVY)

        g_end = GROW * depth
        jt = (u - g_end - HOLD) / JUDGE                 # 0 .. 1 over the verdict
        settle = smooth((u - g_end - HOLD - JUDGE) / SETTLE)
        fly = 0.0 if done else max(0.0, min(1.0, (u - g_end - HOLD - JUDGE - SETTLE) / FLY))
        hops = len(path) - 1
        # The verdict visits the kept path's nodes in turn: one segment per hop, then one at the last node.
        v = max(0.0, min(1.0, jt)) * (hops + 1)
        at = min(int(v), hops)                          # index into path of the node being checked
        seg = v - at
        enter = 1.0 if k == 0 else smooth(u / 0.3)      # a new round's root fades in (the first is there)

        # ---- the sentence
        group(X0, sent_y, W - 2 * X0, sent_h, cyan=True)
        before = [tok for r in words[:k] for tok in r]
        landed = before + (words[k] if done or fly >= 1 else [])
        label(lead.strip(), TEXT_X, TEXT_Y, T_SENT, TXT)
        end_x, starts = sentence_x(landed)
        with ground(CYAN_FILL):
            for tok, x in zip(landed, starts):
                label(tok.strip(" "), x, TEXT_Y, T_SENT, fade(TXT, smooth(out * 2)))
        if fly == 0 or fly >= 1:                        # the cursor; at the end it fades back to the start
            with ground(CYAN_FILL):
                ends = ((end_x + 2, smooth(out * 2)), (sentence_x([])[0] + 2, 1 - smooth(out * 2 - 1)))
                for cx, g in ends if out else ends[:1]:
                    sx.line(cx, TEXT_Y - 8.5, cx, TEXT_Y + 2.5, stroke=fade(NAVY, g), width=S_EDGE)

        # ---- the tree's box
        with ground(BOX_FILL):
            recap = smooth((s_ - per * len(rounds)) / 0.6) * (1 - smooth(out * 2)) if done else 0.0
            if done:
                title = r"\textrm{every round, verified by the target}"
                group(X0, row_c, tree_w, row_c_h, title, color=fade(NAVY, 1 - recap))
            else:
                title = rf"\textrm{{draft tree, round {k + 1} of {len(rounds)}}}"
                hide = max(1 - enter, smooth(fly * 4))      # out of the way before the words cross it
                group(X0, row_c, tree_w, row_c_h, title if hide < 1 else None, color=fade(NAVY, hide))
        rel, ws, bx_rel = fits[k]
        place = [(area[0] + px, area[1] + py) for px, py in rel]
        bx = area[0] + bx_rel
        last = path[-1]
        by = place[last][1]

        # ---- tau: the count of this round as the verdict walks, a bar per round
        if done:
            taus = [len(r) * (1 - out) for r in words]         # the bars sink back as the loop closes
            shown = None if out > 0.5 else n_total / len(rounds)
            tau_panel(tau_x, row_c, tau_w, row_c_h, taus, 0, shown, depth)
        else:
            bonus_in = jt >= 1 or (at == hops and seg >= 0.5)
            count = 0 if jt <= 0 else at + (1 if bonus_in else 0)
            taus = [len(words[j]) if j < k else (count if j == k else None) for j in range(len(rounds))]
            tau_panel(tau_x, row_c, tau_w, row_c_h, taus, count, None, depth)

        # ---- the roofline: the marker counts the tree's tokens as it grows, and returns as the words leave
        N = len(nodes)
        if done:
            n_eff = 1 + (N - 1) * (1 - out)
        else:
            grown = sum(smooth((u - GROW * (n["depth"] - 1)) / GROW) for i, n in enumerate(nodes) if i)
            n_eff = 1 + grown * (1 - smooth(fly))
        roofline_panel(roof_x, row_c, side_w, row_c_h, n_eff)

        # ---- p and q at the node being checked (the root while the tree grows)
        if done and out > 0.5:
            node, show_p, ap = rounds[0]["nodes"][0], False, 0.0
        elif done:
            node, show_p, ap = nodes[path[-1]], True, 1 - smooth(out * 2)
        elif jt <= 0:
            node, show_p, ap = nodes[0], False, smooth(u / (GROW * 0.8))
        else:
            node, show_p = nodes[path[at]], True
            ap = (smooth(seg * 3) if jt < 1 else 1.0) * (1 - smooth(fly * 2))
        node_i = nodes.index(node) if node in nodes else 0
        kept_child = (nodes[path[path.index(node_i) + 1]]["text"] if node_i in path and node_i != path[-1]
                      else node["argmax"])
        pq_panel(X0, row_d, pq_w, row_d_h, node, kept_child, ap, show_p)

        # ---- the speedup surface: the mean alpha over every node verified so far, gliding as nodes arrive
        prior = [a for r in checked[:k] for a in r]
        if done:
            seen, glide = [a for r in checked for a in r], 1.0
            prev = seen
        elif jt > 0:
            mine = [nodes[i]["alpha"] for i in path[: at + 1] if nodes[i]["alpha"] is not None]
            seen = prior + mine
            prev = prior + (mine[:-1] if nodes[path[at]]["alpha"] is not None else mine)
            glide = smooth(seg * 3) if jt < 1 else 1.0
        else:
            seen = prev = prior
            glide = 1.0
        mean = lambda xs: sum(xs) / len(xs) if xs else None
        a_new, a_old = mean(seen), mean(prev)
        if a_new is None:
            alpha_hat, shown = None, 0.0
        elif a_old is None:
            alpha_hat, shown = a_new, glide
        else:
            alpha_hat, shown = a_old + (a_new - a_old) * glide, 1.0
        surface_panel(roof_x, row_d, side_w, row_d_h, alpha_hat, shown * (1 - out), depth, time)

        if done:
            with ground(BOX_FILL):
                rows_h = area[3] / len(rounds)
                for j, r in enumerate(rounds):
                    y = area[1] + rows_h * (j + 0.5)
                    sx.tex(rf"\textrm{{round {j + 1}}}", area[0], y, T_LABEL, fade(TXT, 1 - recap), valign="middle")
                    x = area[0] + 7 * U
                    for m, tok in enumerate(words[j]):
                        kind = "bonus" if m == len(words[j]) - 1 else "kept"
                        if m:
                            sx.line(x - GUTTER, y, x, y, stroke=fade(NAVY, 1 - recap), width=S_BOLD)
                            sx.circle(x - GUTTER, y, DOT_R, fill=fade(NAVY, 1 - recap), stroke=None)
                            sx.circle(x, y, DOT_R, fill=fade(NAVY, 1 - recap), stroke=None)
                        x += tag(tok, x, y, kind, 1 - recap) + GUTTER
                # The first round's root returns, so the last frame is the first.
                r0 = fits[0]
                if out > 0.5:
                    back = smooth(out * 2 - 1)
                    rx_, ry_, rw_ = area[0] + r0[0][0][0], area[1] + r0[0][0][1], r0[1][0]
                    tag(rounds[0]["nodes"][0]["text"], rx_, ry_, "kept", 1 - back)
                    sx.rect(rx_ - 3, ry_ - TAG_H / 2 - 3, rw_ + 6, TAG_H + 6, fill=None,
                            stroke=fade(CYAN_EDGE, 1 - back), width=S_EDGE)
            return

        with ground(BOX_FILL):
            grow = {i: smooth((u - GROW * (n["depth"] - 1)) / GROW) for i, n in enumerate(nodes) if i}
            state, gone = {}, {0: 1 - enter}
            if jt > 0:
                for i in range(1, len(nodes)):
                    if v >= nodes[i]["depth"]:
                        state[i] = "kept" if i in path else "rejected"
                for i in range(1, len(nodes)):
                    if i not in path:
                        gone[i] = 0.5 * min(1.0, v / (hops + 1)) + 0.5 * settle
            melt = smooth(fly / 0.35)                   # the kept tags dissolve into bare words
            if fly > 0:
                for i in path:
                    gone[i] = melt
            if melt < 1:
                draw_tree(rnd, place, ws, state, gone, grow, words=fly == 0)

            # The node being checked, framed in the tree as it is named in the panel below.
            if fly == 0 and enter > 0:
                rxx, ryy = place[node_i]
                sx.rect(rxx - 3, ryy - TAG_H / 2 - 3, ws[node_i] + 6, TAG_H + 6, fill=None,
                        stroke=fade(CYAN_EDGE, max(settle, 1 - enter)), width=S_EDGE)

            if 0 < jt < 1 and at < hops:               # the point that carries the verdict along a hop
                a_, b_ = path[at], path[at + 1]
                xa, ya, xb, yb = place[a_][0] + ws[a_], place[a_][1], place[b_][0], place[b_][1]
                f = smooth(seg)
                run = min(U, (xb - xa) / 4)
                px = xa + (xb - xa) * f
                c = max(0.0, min(1.0, (px - xa - run) / max(xb - xa - 2 * run, 1e-6)))
                marker(px, ya + (yb - ya) * c * c * (3 - 2 * c))

            if jt >= 1 - 1 / (hops + 1) and melt < 1:  # the target's own token, once the last node is reached
                a = smooth((v - hops) * 2) if jt < 1 else 1.0
                if fly == 0:
                    bonus_tag(rnd, place, ws, bx, a)
                else:
                    tag(rnd["bonus"], bx, by, "bonus", melt, word=False)

        if fly > 0:                                     # the kept words travel to their places in the sentence
            src = [(place[i][0] + TAG_PAD, place[i][1], nodes[i]["text"]) for i in path[1:]]
            src.append((bx + TAG_PAD, by, rnd["bonus"]))
            _, dst = sentence_x(before + words[k])
            # Each word first slides under its slot, then rises into it, so it never crosses the text
            # already there; the two moves overlap into one curved path.
            go_x, go = smooth((fly - 0.25) / 0.5), smooth((fly - 0.4) / 0.6)
            base_off = T_LABEL * 0.33                   # from a tag's centre line to its text's baseline
            for m, ((x, y, tok), tx) in enumerate(zip(src, dst[len(before):])):
                size = T_LABEL + (T_SENT - T_LABEL) * go
                # A kept word is white on its navy plate until the plate melts; the target's token is navy.
                ink = NAVY if m == len(src) - 1 else sx.lerp_color(PAPER, NAVY, melt)
                sx.tex(rm(tok.strip(" ")), x + (tx - x) * go_x, y + base_off + (TEXT_Y - y - base_off) * go, size,
                       sx.lerp_color(ink, TXT, go))

    return sx.Anim("hero", W, H, scene, duration=total, fps=24, loop=True)


def fig_hero():
    if load("example_tree") is None:
        print("skip hero: no docs/results/example_tree.json")
        return
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        a = hero_anim()
        a.gif(scale=1.5, colors=255, workers=6)
        a.mp4(scale=2.4, bg=PAPER, workers=6)
        whiten(os.path.join(tmp, "hero.gif"))
        for ext in ("gif", "mp4"):
            src = os.path.join(tmp, f"hero.{ext}")
            subprocess.run(["cp", src, os.path.join(OUT, f"hero.{ext}")], check=True)
            print(f"wrote docs/figures/hero.{ext} ({os.path.getsize(src) / 1e6:.2f} MB)")


def whiten(path, fps=24):
    """Re-encode a GIF so its paper is pure white: Pillow's quantiser averages the background with the pale
    fills and tints it. Near-white pixels are snapped to white, then ffmpeg builds one palette for all frames."""
    from PIL import Image
    im = Image.open(path)
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(im.n_frames):
            im.seek(k)
            a = np.asarray(im.convert("RGB")).copy()
            a[(a >= 246).all(-1)] = 255
            Image.fromarray(a).save(os.path.join(tmp, f"{k:04d}.png"))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i",
                        os.path.join(tmp, "%04d.png"), "-filter_complex",
                        "[0]split[a][b];[a]palettegen=max_colors=224:stats_mode=full[p];"
                        "[b][p]paletteuse=dither=none", "-loop", "0", path], check=True)


# ---------------------------------------------------------------- result figures (drawn once results exist)
METHODS = [("draft model", SERIES[1]), ("head, chain", SERIES[2]), ("head, tree", SERIES[3]),
           ("head, dynamic tree", SERIES[0])]


def fig_batch():
    """E3: speedup against batch size, one line per method, the per-prompt speedups faint behind."""
    rows = load("e3_batch")
    if rows is None:
        print("skip batch: no docs/results/e3_batch.json yet")
        return
    raise NotImplementedError("drawn once E3 has run: Axes + series per method + vref at speedup 1")


def fig_speedup():
    """E1: speedup per method and dataset, with bootstrap intervals."""
    rows = load("e1_main")
    if rows is None:
        print("skip speedup: no docs/results/e1_main.json yet")
        return
    raise NotImplementedError("drawn once E1 has run")


def fig_drift():
    """E4: tokens per target pass over a drifting request stream; dotted lines at the phase changes."""
    rows = load("e4_drift")
    if rows is None:
        print("skip drift: no docs/results/e4_drift.json yet")
        return
    raise NotImplementedError("drawn once E4 has run: Axes + series per policy + vref per phase change")


FIGURES = {"method": fig_method, "hero": fig_hero, "speedup": fig_speedup, "batch": fig_batch, "drift": fig_drift}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()

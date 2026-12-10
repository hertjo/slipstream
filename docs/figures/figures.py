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

# ---------------------------------------------------------------- the look
# Every glyph is LaTeX in Computer Modern: labels as \textrm, math as math, one typeface for both.
NAVY = "#0500B5"                           # ink: math, the kept path, the root
BOX_FILL, BOX_EDGE = "#EDECFF", "#635FED"   # equation boxes
CYAN_FILL, CYAN_EDGE = "#C5EEFF", "#1EAAF3" # secondary boxes: the target's own token, the prefix
CHIP = "#6762D0"                           # token tags
VIOLET = "#6B67EE"                         # draft edges
DASH = "#8F89F2"                           # rejected drafts
SERIES = ["#6B67EE", "#93BDF8", "#50B2D7", "#7FE5C1"]
TXT = "#333333"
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


def label(s, x, y, size=7.5, color=TXT, anchor="left", valign="baseline", math=False):
    """Text or math in Computer Modern; y is the baseline unless valign says otherwise. Returns the width."""
    return sx.tex(s if math else rm(s), x, y, size, color, anchor=anchor, valign=valign)


def width(s, size=7.5, math=False):
    return sx.texw(s if math else rm(s), size)


def space(size):
    """The width of one interword space at this size (a lone space typesets as nothing)."""
    return width("a a", size) - width("aa", size)


U = 8.0   # the spacing unit: gutters between groups are 2U, padding inside a group 1.5U, small gaps U


def group(x, y, w, h, title=None, cyan=False, title_size=8.6):
    """A rounded box holding one group: lavender for the main groups, cyan for the secondary ones (equations,
    readouts). The title sits inside, at the inner padding. Returns the y where the content may start."""
    fill, edge = (CYAN_FILL, CYAN_EDGE) if cyan else (BOX_FILL, BOX_EDGE)
    sx.rect(x, y, w, h, radius=U * 0.75, fill=fill, stroke=edge, width=1.0)
    if title is None:
        return y + 1.5 * U
    sx.tex(title, x + 1.5 * U, y + 1.5 * U, title_size, NAVY, valign="top")
    return y + 1.5 * U + sx.texbox(title, title_size)["h"] + U


def write(name, W, draw, margin=12):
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

    def __init__(self, x, y, w, h, xlim, ylim, xticks, yticks, xlabel=None, ylabel=None, title=None, size=5.6):
        """Ticks are values, or (value, LaTeX label) pairs for scales the numbers don't show (log axes)."""
        self.x, self.y, self.w, self.h, self.xlim, self.ylim = x, y, w, h, xlim, ylim
        xticks = [t if isinstance(t, tuple) else (t, f"${t:g}$") for t in xticks]
        yticks = [t if isinstance(t, tuple) else (t, f"${t:g}$") for t in yticks]
        for v, _ in xticks:
            sx.line(self.X(v), y, self.X(v), y + h, stroke=GRID, width=0.5)
        for v, _ in yticks:
            sx.line(x, self.Y(v), x + w, self.Y(v), stroke=GRID, width=0.5)
        sx.line(x, y, x, y + h + 3, stroke=AXIS, width=0.7)
        sx.line(x - 3, y + h, x + w, y + h, stroke=AXIS, width=0.7)
        for v, s_ in xticks:
            sx.line(self.X(v), y + h, self.X(v), y + h + 2.5, stroke=AXIS, width=0.5)
            sx.tex(s_, self.X(v), y + h + 4, size, TXT, anchor="center", valign="top")
        for v, s_ in yticks:
            sx.line(x - 2.5, self.Y(v), x, self.Y(v), stroke=AXIS, width=0.5)
            sx.tex(s_, x - 5, self.Y(v), size, TXT, anchor="right", valign="middle")
        if xlabel:
            sx.tex(xlabel, x + w / 2, y + h + 22, 6.8, "#222222", anchor="center")
        if ylabel:
            sx.tex(r"\rotatebox{90}{" + ylabel + "}", x - 24, y + h / 2, 6.8, "#222222", anchor="center",
                   valign="middle")
        if title:
            sx.tex(title, x + w / 2, y - 5, 6.8, TXT, anchor="center")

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
        sx.poly(pts, stroke=color, width=1.2, fill=None, cap="round")
        for px, py in pts:
            sx.circle(px, py, 1.5, fill=color, stroke=None)

    def vref(self, v, color=REF, text=None):
        """A dotted vertical reference line, optionally named along its top."""
        sx.line(self.X(v), self.y, self.X(v), self.y + self.h, stroke=color, width=0.8, dash=[0.1, 2.2], cap="round")
        if text:
            sx.tex(text, self.X(v) + 3, self.y + 7, 5.4, color)


def legend_top(items, cx, y, size=6.4):
    """A one-line legend centred at cx: a short line with a marker, then the name, for each (name, colour)."""
    gap = 14
    widths = [16 + 4 + width(n, size, math="$" in n) for n, _ in items]
    x = cx - (sum(widths) + gap * (len(items) - 1)) / 2
    for (name, color), w in zip(items, widths):
        sx.line(x, y, x + 16, y, stroke=color, width=1.2, cap="round")
        sx.circle(x + 8, y, 1.5, fill=color, stroke=None)
        if "$" in name:
            sx.tex(name, x + 20, y, size, TXT, valign="middle")
        else:
            label(name, x + 20, y, size, TXT, valign="middle")
        x += w + gap


# ---------------------------------------------------------------- tokens and trees
def show(token):
    """A token as it reads on a tag: no surrounding spaces, a visible newline."""
    s = token.strip(" ")
    return s.replace("\n", "\u21b5") if s else "\u2423"


TAG_H, TAG_PAD, TAG_SIZE = 13.0, 4.5, 7.6


def tag_w(token):
    return width(show(token), TAG_SIZE) + 2 * TAG_PAD


def tag(token, x, y, kind="draft", gone=0.0):
    """A token tag, left edge at x, centred on y. Returns its width.

    kind: "root" (navy), "draft" (periwinkle), "kept" (deep violet), "rejected" (dashed outline),
    "bonus" (the target's own token, in a cyan box). `gone` fades it into the paper.
    """
    w = tag_w(token)
    top = y - TAG_H / 2
    if kind == "bonus":
        sx.rect(x, top, w, TAG_H, fill=fade(CYAN_FILL, gone), stroke=fade(CYAN_EDGE, gone), width=0.8)
        ink = fade(NAVY, gone)
    elif kind == "rejected":
        g = 0.55 + 0.45 * gone
        sx.rect(x, top, w, TAG_H, fill=fade(CHIP, g), stroke=None)
        ink = PAPER if g < 0.8 else fade(CHIP, 0.55)
    else:
        fill = {"root": NAVY, "draft": CHIP, "kept": "#2A22C8"}[kind]
        sx.rect(x, top, w, TAG_H, fill=fade(fill, gone * 0.999 + 0.06 * (kind == "draft")), stroke=None)
        ink = PAPER
        if gone > 0:
            ink = sx.lerp_color(PAPER, fade(fill, gone), gone)
    label(show(token), x + w / 2, y, TAG_SIZE, ink, anchor="center", valign="middle")
    return w


def edge(x0, y0, x1, y1, kind="draft", gone=0.0, upto=1.0):
    """Parent right edge to child left edge: a short straight run, then a smooth bend. `upto` draws only the
    first part of it (for growing edges)."""
    run = min(10, (x1 - x0) / 3)
    pts = [(x0, y0)]
    for i in range(25):
        u = i / 24
        s = u * u * (3 - 2 * u)
        pts.append((x0 + run + (x1 - x0 - run) * u, y0 + (y1 - y0) * s))
    if upto < 1:
        pts = pts[: max(2, int(len(pts) * upto))]
    if kind == "kept":
        sx.poly(pts, stroke=fade(NAVY, gone), width=1.4, fill=None, cap="round")
    elif kind == "rejected":
        sx.poly(pts, stroke=fade(DASH, gone), width=0.7, fill=None, dash=[2.0, 1.6])
    else:
        sx.poly(pts, stroke=fade(VIOLET, 0.35 + 0.65 * gone), width=0.7, fill=None)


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


def place_tree(rnd, x, y, gap, rowh):
    """Left-edge positions and widths of every tag; columns as wide as their widest tag."""
    nodes = rnd["nodes"]
    pos, kids = tree_layout(nodes)
    ws = [tag_w(n["text"]) for n in nodes]
    colx, cx = [], x
    for d in range(max(p[0] for p in pos) + 1):
        colx.append(cx)
        cx += max(ws[i] for i in range(len(nodes)) if pos[i][0] == d) + gap
    return [(colx[d], y + r * rowh) for d, r in pos], ws, kids


def draw_tree(rnd, place, ws, state=None, gone=None, grow=None):
    """state: node -> "draft" | "kept" | "rejected". gone: node -> fade. grow: node -> 0..1 how far it has
    appeared (edge drawn first, then the tag)."""
    nodes = rnd["nodes"]
    state, gone, grow = state or {}, gone or {}, grow or {}
    for i, n in enumerate(nodes):
        p = n["parent"]
        g = grow.get(i, 1.0)
        if p < 0 or g <= 0 or gone.get(i, 0.0) >= 0.97:
            continue
        kind = state.get(i, "draft")
        kind = "kept" if kind == "kept" and (p == 0 or state.get(p) == "kept") else kind
        edge(place[p][0] + ws[p], place[p][1], place[i][0], place[i][1], kind, gone.get(i, 0.0), min(1.0, g * 2))
    for i, n in enumerate(nodes):
        g = grow.get(i, 1.0)
        if (g <= 0.5 and i) or gone.get(i, 0.0) >= 0.97:
            continue
        a = 0.0 if i == 0 else 1 - min(1.0, (g - 0.5) * 2)
        kind = "root" if i == 0 else state.get(i, "draft")
        tag(n["text"], place[i][0], place[i][1], kind, max(a, gone.get(i, 0.0)))
    # Dots where the kept path enters and leaves each tag.
    for i in range(1, len(nodes)):
        if state.get(i) == "kept" and grow.get(i, 1.0) >= 1:
            p = nodes[i]["parent"]
            c = fade(NAVY, gone.get(i, 0.0))
            sx.circle(place[p][0] + ws[p], place[p][1], 1.6, fill=c, stroke=None)
            sx.circle(place[i][0], place[i][1], 1.6, fill=c, stroke=None)


def verdict(rnd):
    keep = set(rnd["path"])
    return {i: ("kept" if i in keep else "rejected") for i in range(1, len(rnd["nodes"]))}


def best_round(ex):
    return max(ex["rounds"], key=lambda r: (len(r["path"]), len(r["nodes"])))


# ---------------------------------------------------------------- figure: the method
def tree_size(rnd, gap, rowh):
    """Extent of a drawn tree with the bonus tag, and its tag positions relative to (0, 0)."""
    place, ws, _ = place_tree(rnd, 0, 0, gap, rowh)
    last = rnd["path"][-1]
    right = max(max(p[0] + w for p, w in zip(place, ws)), place[last][0] + ws[last] + 2.5 * U + tag_w(rnd["bonus"]))
    return right, max(p[1] for p in place) + TAG_H / 2 + 9, place, ws


def title_h(title, size=8.6):
    """The space a group's title takes: padding, the title, one unit under it."""
    return 1.5 * U + sx.texbox(title, size)["h"] + U


def fig_method():
    ex = load("example_tree")
    if ex is None:
        print("skip method: no docs/results/example_tree.json (run docs/figures/example.py)")
        return
    rnd = best_round(ex)
    nodes, path = rnd["nodes"], rnd["path"]
    N = len(nodes)
    W = 540
    GAP, ROWH, PAD = 3.5 * U, 3.25 * U, 1.5 * U

    def draw():
        x0, y0 = 2 * U, 2 * U

        # ---- (a) the draft tree
        tw_, th, rel, ws = tree_size(rnd, GAP, ROWH)
        title = r"\textrm{(a) draft tree from } $q$\textrm{, Qwen3-0.6B-Base}"
        aw = tw_ + 2 * PAD
        first_row = y0 + title_h(title) + 0.5 * U + TAG_H / 2
        ah = first_row - TAG_H / 2 - y0 + th + PAD
        group(x0, y0, aw, ah, title)
        place = [(x0 + PAD + px, first_row + py) for px, py in rel]
        with ground(BOX_FILL):
            draw_tree(rnd, place, ws, verdict(rnd))
            for i in range(1, N):
                x, y = place[i]
                label(f".{round(nodes[i]['q'] * 100):02d}" if nodes[i]["q"] < 1 else "1", x + 1,
                      y + TAG_H / 2 + 7.4, 6, VIOLET if i in path else fade(VIOLET, 0.45))
            last = path[-1]
            bx, by = place[last][0] + ws[last] + 2.5 * U, place[last][1]
            edge(place[last][0] + ws[last], by, bx, by, "kept")
            sx.circle(bx, by, 1.6, fill=NAVY, stroke=None)
            tag(rnd["bonus"], bx, by, "bonus")
            label("the target's own token", bx + tag_w(rnd["bonus"]), by - TAG_H / 2 - 4.5, 6.4, CYAN_EDGE,
                  anchor="right")

        # ---- the rule, a cyan equation box beside (a), as tall as it
        ex0 = x0 + aw + 2 * U
        ew = W - 2 * U - ex0
        group(ex0, y0, ew, ah, cyan=True)
        cx = ex0 + ew / 2
        sx.tex(r"\textrm{speculative sampling, exact for } $p$", cx, y0 + 2 * U, 8.6, NAVY, anchor="center",
               valign="top")
        sx.tex(r"$x \sim q:\ \textrm{keep with prob. } \min\!\Bigl(1, \dfrac{p(x)}{q(x)}\Bigr)$",
               cx, y0 + ah * 0.47, 10, NAVY, anchor="center", valign="middle", maxw=ew - 2 * PAD)
        sx.tex(r"$\textrm{else } y \sim \dfrac{(p - q)_+}{\lVert (p - q)_+ \rVert_1}$",
               cx, y0 + ah * 0.78, 10, NAVY, anchor="center", valign="middle")

        # ---- (b) the attention mask
        by0 = y0 + ah + 2 * U
        cell, lab, pre = 1.25 * U, 7.2, 4
        lab_w = max(width(show(n["text"]), lab) for n in nodes) + U
        bw = 2 * PAD + lab_w + pre * cell + U + N * cell
        btitle = r"\textrm{(b) one target pass: attention mask}"
        grid_top = by0 + title_h(btitle) + 1.5 * U                 # room for the column labels
        bh = grid_top - by0 + N * cell + PAD
        group(x0, by0, bw, bh, btitle)
        mx = x0 + PAD + lab_w
        label("prefix", mx + pre * cell / 2, grid_top - 4, 6.4, CYAN_EDGE, anchor="center")
        label("tree", mx + pre * cell + U + N * cell / 2, grid_top - 4, 6.4, VIOLET, anchor="center")
        anc = []
        for i in range(N):
            a, j = set(), i
            while j >= 0:
                a.add(j)
                j = nodes[j]["parent"]
            anc.append(a)
        on = set(path)
        for i in range(N):
            y = grid_top + i * cell
            label(show(nodes[i]["text"]), mx - 0.75 * U, y + cell / 2, lab, NAVY if i in on else TXT,
                  anchor="right", valign="middle")
            for c in range(pre):
                sx.rect(mx + c * cell + 0.6, y + 0.6, cell - 1.2, cell - 1.2, fill=CYAN_FILL, stroke=None)
            for j in range(N):
                x = mx + pre * cell + U + j * cell
                col = (NAVY if (i in on and j in on) else CHIP) if j in anc[i] else PAPER
                sx.rect(x + 0.6, y + 0.6, cell - 1.2, cell - 1.2, fill=col, stroke=None)

        # ---- (c) what the round produced, and under it tau's formula in its own cyan box
        cx0 = x0 + bw + 2 * U
        cw = W - 2 * U - cx0
        ctitle = r"\textrm{(c) kept path, then the target's own token}"
        size = 9.6
        ty = by0 + title_h(ctitle) + 1.5 * U
        ch = ty - by0 + 4 * U + PAD + U
        group(cx0, by0, cw, ch, ctitle)
        x = cx0 + PAD
        x += label(rnd["context"].strip(), x, ty, size, "#888888") + space(size)
        toks = [nodes[i]["text"] for i in path[1:]] + [rnd["bonus"]]
        for k, tok in enumerate(toks):
            if k:
                x += space(size) * (len(tok) - len(tok.lstrip(" ")))
            col = NAVY if k < len(toks) - 1 else CYAN_EDGE
            w = label(tok.strip(" "), x, ty, size, col)
            sx.line(x, ty + 2.8, x + w, ty + 2.8, stroke=col, width=0.7,
                    dash=[1.6, 1.2] if k == len(toks) - 1 else None)
            x += w
        tw_tau = sx.tex(rf"$\tau = {len(path)}$", cx0 + PAD, ty + 4 * U, 13, NAVY)
        sx.tex(r"\textrm{tokens from one target pass, 1 without a draft}", cx0 + PAD + tw_tau + 1.5 * U,
               ty + 4 * U - 1, 7.4, TXT)

        fy = by0 + ch + 2 * U
        fh = by0 + bh - fy
        group(cx0, fy, cw, fh, cyan=True)
        sx.tex(r"$\alpha = \sum_x \min(p, q) = 1 - \mathrm{TV}(p, q)$", cx0 + cw / 2, fy + fh * 0.3, 9.4, NAVY,
               anchor="center", valign="middle")
        sx.tex(r"$\mathbb{E}[\tau] = \dfrac{1 - \alpha^{\gamma + 1}}{1 - \alpha}\ \ \textrm{for a chain of } \gamma$",
               cx0 + cw / 2, fy + fh * 0.7, 9.4, NAVY, anchor="center", valign="middle", maxw=cw - 2 * PAD)
        return by0 + bh

    write("method", W, draw, margin=2 * U)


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


def roofline_panel(x, y, w, h, n_scored, appear):
    """Time per target pass against tokens scored in it; a marker at the tree being verified."""
    title = r"\textrm{why verifying a tree is free}"
    top = group(x, y, w, h, title)
    sx.tex(r"$T(N) = \max\bigl(2P/\beta,\ 2PN/\varphi\bigr)$\textrm{, Qwen3-8B on an H100}", x + 1.5 * U, top,
           7.4, TXT, valign="top")
    ax_x, ax_y = x + 1.5 * U + 3.5 * U, top + 3 * U
    ax_w, ax_h = w - (ax_x - x) - 2 * U, h - (ax_y - y) - 5.5 * U
    lx = (0, np.log10(4096))
    ly = (np.log10(2), 2)
    with ground(BOX_FILL):
        ax = Axes(ax_x, ax_y, ax_w, ax_h, lx, ly,
                  [(np.log10(v), f"${v}$") for v in (1, 16, 256, 4096)],
                  [(np.log10(v), f"${v}$") for v in (3, 10, 30, 100)], size=6)
        sx.tex(r"\textrm{tokens scored in one pass, } $N$", ax_x + ax_w / 2, ax_y + ax_h + 2.6 * U, 6.6,
               "#222222", anchor="center", valign="middle")
        sx.tex(r"\rotatebox{90}{\textrm{ms}}", ax_x - 3.2 * U, ax_y + ax_h / 2, 6.6, "#222222", anchor="center",
               valign="middle")
        ns = np.logspace(0, np.log10(4096), 80)
        pts = [(ax.X(np.log10(n)), ax.Y(np.log10(pass_ms(n)))) for n in ns]
        sx.poly(pts, stroke=VIOLET, width=1.3, fill=None, cap="round")
        ax.vref(np.log10(RIDGE))
        sx.tex(rf"$N^\star \approx {RIDGE:.0f}$", ax.X(np.log10(RIDGE)) + 3, ax.Y(1.62), 6.2, REF)
        # Plain decoding scores one token; this round's pass scores the whole tree, at the same cost.
        px, py = ax.X(0), ax.Y(np.log10(pass_ms(1)))
        sx.circle(px, py, 1.8, fill=GREY_DOT, stroke=None)
        if appear > 0:
            n = max(1, n_scored)
            mx, my = ax.X(np.log10(n)), ax.Y(np.log10(pass_ms(n)))
            sx.circle(mx, my, 2.8, fill=fade(NAVY, 1 - appear), stroke=None)
            sx.circle(mx, my, 5, fill=None, stroke=fade(CYAN_EDGE, 1 - appear), width=0.8)
    n = max(1, n_scored)
    sx.tex(rf"\textrm{{this pass: }}$N = {n}$\textrm{{, {pass_ms(n):.1f} ms}}", x + w - 1.5 * U, y + 1.5 * U, 8,
           NAVY, anchor="right", valign="top")


GREY_DOT = "#9A9AB8"
RESID = "#7FE5C1"


def pq_panel(x, y, w, h, node, kept_child, appear, show_p):
    """The node being checked: target p against draft q over the next token, with the overlap alpha."""
    name = show(node["text"])
    title = (r"\textrm{after ``" + esc(name) + r"'': target } $p$ \textrm{ against draft } $q$")
    top = group(x, y, w, h, title)
    aw = 18 * U                                        # the alpha box on the right
    lab_w = 7 * U
    bx = x + 1.5 * U + lab_w
    bw = w - 1.5 * U - lab_w - 2 * U - aw - 1.5 * U - 9 * U
    rows = node["next"][:6]
    rh = 1.6 * U
    drafted = node["alpha"] is not None             # the draft ran here (not at the last level's leaves)
    with ground(BOX_FILL):
        for j, r in enumerate(rows):
            cy = top + U + j * rh + rh / 2
            p_, q_ = r["p"] * appear * (1 if show_p else 0), (r["q"] or 0) * appear
            mine = r["text"] == kept_child
            label(show(r["text"]), bx - U, cy, 7.6, NAVY if mine else TXT, anchor="right", valign="middle")
            sx.rect(bx, cy - 2.6, bw, 5.2, fill=PAPER, stroke=None)
            if drafted and not show_p:                  # while the tree grows: the draft's proposals alone
                sx.rect(bx, cy - 2.6, bw * q_, 5.2, fill=VIOLET, stroke=None)
                val = rf"$q\,{r['q']:.2f}$"
            elif drafted:
                m = min(p_, q_)
                sx.rect(bx, cy - 2.6, bw * m, 5.2, fill=NAVY, stroke=None)
                if p_ > q_:
                    sx.rect(bx + bw * m, cy - 2.6, bw * (p_ - m), 5.2, fill=RESID, stroke=None)
                elif q_ > p_:
                    sx.rect(bx + bw * m, cy - 2.6, bw * (q_ - m), 5.2, fill=sx.lerp_color(DASH, BOX_FILL, 0.45),
                            stroke=None)
                val = rf"$p\,{r['p']:.2f}\ \ q\,{r['q']:.2f}$"
            else:
                sx.rect(bx, cy - 2.6, bw * p_, 5.2, fill=CHIP, stroke=None)
                val = rf"$p\,{r['p']:.2f}$"
            sx.tex(val, bx + bw + U, cy, 6.8, fade(TXT, 1 - appear), valign="middle")
        # The key under the bars.
        ky = y + h - 1.5 * U - 3
        kx = x + 1.5 * U
        for color, text in ([(NAVY, r"$\min(p, q)$\textrm{: kept}"), (RESID, r"$(p - q)_+$\textrm{: resampled from}"),
                             (sx.lerp_color(DASH, BOX_FILL, 0.45), r"$(q - p)_+$\textrm{: draft's excess}")]
                            if drafted else [(CHIP, r"\textrm{no draft here: the target picks}")]):
            sx.rect(kx, ky - 2.6, 2 * U, 5.2, fill=color, stroke=None)
            kx += 2 * U + 0.6 * U + sx.tex(text, kx + 2 * U + 0.6 * U, ky, 6.4, TXT, valign="middle") + 2 * U

    # The overlap, in its own cyan box.
    ax0 = x + w - 1.5 * U - aw
    ay0, ah = top, y + h - 1.5 * U - top
    group(ax0, ay0, aw, ah, cyan=True)
    cx = ax0 + aw / 2
    sx.tex(r"$\alpha = \sum_x \min(p, q)$", cx, ay0 + 2.2 * U, 8.2, NAVY, anchor="center", valign="middle")
    sx.tex(r"$\phantom{\alpha} = 1 - \mathrm{TV}(p, q)$", cx, ay0 + 4.4 * U, 8.2, NAVY, anchor="center",
           valign="middle")
    with ground(CYAN_FILL):
        if drafted and show_p:
            sx.tex(rf"${node['alpha']:.2f}$", cx, ay0 + ah - 3.6 * U, 22, fade(NAVY, 1 - appear), anchor="center",
                   valign="middle")
            sx.tex(r"\textrm{chance a draft is kept}", cx, ay0 + ah - 1.3 * U, 6.4, fade(TXT, 1 - appear),
                   anchor="center", valign="middle")
        elif not drafted:
            sx.tex(r"\textrm{the target's own token}", cx, ay0 + ah - 1.3 * U, 6.4, TXT, anchor="center",
                   valign="middle")
            tag(node["argmax"], cx - tag_w(node["argmax"]) / 2, ay0 + ah - 3.8 * U, "bonus", 1 - appear)
        else:
            sx.tex(r"\textrm{the draft proposes}", cx, ay0 + ah - 2.6 * U, 6.8, TXT, anchor="center",
                   valign="middle")


def surface_panel(x, y, w, h, alpha_hat, n_seen, gamma, time):
    """The expected speedup over (alpha, gamma), with the run's measured alpha on it; a slow camera swing."""
    title = rf"\textrm{{expected speedup }} $S(\alpha, \gamma)$\textrm{{, }} $c = {DRAFT_COST}$"
    top = group(x, y, w, h, title)
    box = ((0.3, 0.97), (1, 8), (0, 4.5))
    az = -58 + 16 * np.sin(2 * np.pi * time)
    sc = sx.Scene3D(w - 2 * U, h - (top - y) - 4 * U, az=az, el=26, box=box, aspect=(1, 1, 0.8), margin=8, zoom=1.28,
                    ox=x + U, oy=top)
    al = np.linspace(*box[0], 36)
    ga = np.linspace(*box[1], 30)
    A, G = np.meshgrid(al, ga, indexing="ij")
    Z = np.minimum(speedup(A, G), box[2][1])
    sc.surface(A, G, Z, stops=[(0, "#93BDF8"), (0.4, VIOLET), (1, NAVY)], zlim=box[2], shade=0.45)
    sc.surface(A, G, np.ones_like(Z), stops=[(0, RESID), (1, RESID)], alpha=95)
    sc.place()
    # The floor's edges, the S = 1 level (break-even) on the surface, and the run's point with its drop line.
    (a0, a1), (g0, g1), _ = box
    sc.lines([([a0, a1, a1, a0, a0], [g0, g0, g1, g1, g0], [0, 0, 0, 0, 0])], col="#B9B6E8", w=0.5, hidden=False)
    sc.lines([([a0, a0], [g1, g1], [0, box[2][1]])], col="#B9B6E8", w=0.5, hidden=False)     # the S axis
    gs = np.linspace(g0, g1, 40)
    a_even = []
    for g in gs:
        lo, hi = a0, a1
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if speedup(mid, g) < 1 else (lo, mid)
        a_even.append(lo)
    sc.lines([(np.array(a_even), gs, np.ones_like(gs))], col="#2E9E80", w=1.0)
    for text, (a_, g_, z_), dx, anchor in ((r"$\alpha$", (a1 + 0.06, g0, 0), 0, "center"),
                                          (r"$\gamma$", (a1, g1 + 0.8, 0), 0, "center"),
                                          (r"$S$", (a0, g1, box[2][1] * 0.92), 5, "left")):   # beside its axis
        P = sc.proj(np.array([a_]), np.array([g_]), np.array([z_]))
        sx.tex(text, float(np.ravel(P[0])[0]) + dx, float(np.ravel(P[1])[0]), 8.4, TXT, anchor=anchor,
               valign="middle")
    if n_seen:
        s_ = speedup(alpha_hat, gamma)
        sc.lines([([alpha_hat, alpha_hat], [gamma, gamma], [0, s_])], col=NAVY, w=0.6, dash=[1.2, 1.2], hidden=False)
        P = sc.proj(np.array([alpha_hat]), np.array([gamma]), np.array([s_]))
        px, py = float(np.ravel(P[0])[0]), float(np.ravel(P[1])[0])
        sx.circle(px, py, 2.8, fill=NAVY, stroke=None)
        sx.circle(px, py, 5, fill=None, stroke=CYAN_EDGE, width=0.8)
        sx.tex(rf"$\hat\alpha = {alpha_hat:.2f}$\textrm{{ over {n_seen} checked node{"s" if n_seen > 1 else ""}, }}"
               rf"$\gamma = {gamma}$\textrm{{: }}$S = {s_:.2f}$", x + w / 2, y + h - 1.5 * U, 7, NAVY,
               anchor="center")
    sx.tex(r"\textrm{break-even } $S = 1$", x + w - 1.5 * U, top, 6.6, "#2E9E80", anchor="right", valign="top")


def hero_anim():
    """The README animation as an sx.Anim. Real rounds of one generation. Each round the draft tree grows
    level by level while the roofline marker counts the tokens one pass will score; then a point carries the
    verdict down the kept path, and at each node the panel below shows the target's and the draft's real
    next-token distributions and their overlap; the measured alpha moves the point on the speedup surface;
    rejected drafts fade, and the kept tags rise into the sentence as words."""
    ex, rounds, lead = hero_parts()
    depth = ex["depth"]
    GROW, HOLD, JUDGE, SETTLE, FLY, END = 0.55, 0.2, 2.6, 0.35, 0.8, 2.2
    per = GROW * depth + HOLD + JUDGE + SETTLE + FLY
    total = per * len(rounds) + END
    SIZE, GAP, ROWH, PAD = 10.0, 5 * U, 2.5 * U, 1.5 * U
    sp = space(SIZE)
    words = [[r["nodes"][i]["text"] for i in r["path"][1:]] + [r["bonus"]] for r in rounds]
    # Running alpha: the mean overlap over every node verified so far (in play order).
    checked = [[r["nodes"][i]["alpha"] for i in r["path"] if r["nodes"][i]["alpha"] is not None] for r in rounds]

    # Geometry on the 8 pt grid: title; the sentence; row C: tree | tau | roofline; row D: p and q | surface.
    W = 800
    X0 = 2 * U
    title_y = 2 * U
    sent_y, sent_h = title_y + 3 * U, 5 * U
    row_c = sent_y + sent_h + 2 * U
    sizes = [tree_size(r, GAP, ROWH) for r in rounds]
    tree_title = r"\textrm{draft tree, round 1 of 3}"
    tree_h = max(title_h(tree_title, 8) + 2 * U + max(s[1] for s in sizes) + PAD, 23 * U)
    tree_w, read_w = 47.5 * U, 13 * U
    roof_x = X0 + tree_w + 2 * U + read_w + 2 * U
    roof_w = W - X0 - roof_x
    row_d = row_c + tree_h + 2 * U
    row_d_h = 20 * U
    pq_w = tree_w + 2 * U + read_w
    H = row_d + row_d_h + 2 * U
    TEXT_Y = sent_y + sent_h / 2 + 3.4
    TEXT_X = X0 + PAD

    def smooth(v):
        v = max(0.0, min(1.0, v))
        return v * v * v * (v * (6 * v - 15) + 10)

    def sentence_x(tokens):
        x = TEXT_X + width(lead.strip(), SIZE)
        starts = []
        for tok in tokens:
            x += sp * (len(tok) - len(tok.lstrip(" ")))
            starts.append(x)
            x += width(tok.strip(" "), SIZE)
        return x, starts

    def scene(time):
        s_ = time * total
        k = min(int(s_ // per), len(rounds) - 1)
        u = s_ - k * per
        rnd = rounds[k]
        nodes, path = rnd["nodes"], rnd["path"]
        done = s_ >= per * len(rounds)
        sx.rect(0, 0, W, H, fill=PAPER, stroke=None)
        sx.tex(r"\textrm{\textbf{Slipstream}\quad draft a tree with } $q$\textrm{, verify it with } $p$"
               r"\textrm{ in one pass, keep what } $p$ \textrm{ agrees with}", X0, title_y + 1.2 * U, 9.5, NAVY,
               valign="middle")

        g_end = GROW * depth
        jt = (u - g_end - HOLD) / JUDGE                 # 0 .. 1 over the verdict
        settle = smooth((u - g_end - HOLD - JUDGE) / SETTLE)
        fly = 0.0 if done else smooth((u - g_end - HOLD - JUDGE - SETTLE) / FLY)
        hops = len(path) - 1
        # The verdict visits the kept path's nodes in turn: one segment per hop, then one at the last node.
        v = max(0.0, min(1.0, jt)) * (hops + 1)
        at = min(int(v), hops)                          # index into path of the node being checked
        seg = v - at
        verdict_depth = v if jt > 0 else -1

        # ---- the sentence
        group(X0, sent_y, W - 2 * X0, sent_h, cyan=True)
        before = [tok for r in words[:k] for tok in r]
        landed = before + (words[k] if done or fly >= 1 else [])
        label(lead.strip(), TEXT_X, TEXT_Y, SIZE, TXT)
        end_x, starts = sentence_x(landed)
        for tok, x in zip(landed, starts):
            label(tok.strip(" "), x, TEXT_Y, SIZE, TXT)
        if fly == 0 or fly >= 1:
            sx.line(end_x + 2, TEXT_Y - 8, end_x + 2, TEXT_Y + 2.5, stroke=NAVY, width=0.9)

        # ---- the tree
        n_total = sum(len(r) for r in words)
        title = (rf"\textrm{{draft tree, round {k + 1} of {len(rounds)}}}" if not done
                 else r"\textrm{every round verified by the target}")
        group(X0, row_c, tree_w, tree_h)
        if fly == 0:
            with ground(BOX_FILL):
                sx.tex(title, X0 + PAD, row_c + PAD, 8, fade(NAVY, 0 if done else settle), valign="top")
        _, th_k, rel, ws = sizes[k]
        body_h = tree_h - title_h(tree_title, 8) - 2 * U - PAD
        first_row = row_c + title_h(tree_title, 8) + 2 * U + TAG_H / 2 + (body_h - th_k) / 2
        place = [(X0 + PAD + px, first_row + py) for px, py in rel]
        last = path[-1]
        bx, by = place[last][0] + ws[last] + 2.5 * U, place[last][1]

        # ---- tau
        rx = X0 + tree_w + 2 * U
        group(rx, row_c, read_w, tree_h, cyan=True)
        rcx = rx + read_w / 2
        if done:
            sx.tex(r"$\bar\tau$", rcx, row_c + 3 * U, 11, NAVY, anchor="center", valign="middle")
            sx.tex(rf"${n_total / len(rounds):.1f}$", rcx, row_c + tree_h / 2, 26, NAVY, anchor="center",
                   valign="middle")
            sx.tex(rf"\textrm{{{n_total} tokens in}}", rcx, row_c + tree_h - 4.5 * U, 7.6, TXT, anchor="center")
            sx.tex(rf"\textrm{{{len(rounds)} target passes}}", rcx, row_c + tree_h - 2.5 * U, 7.6, TXT,
                   anchor="center")
        else:
            sx.tex(r"$\tau$", rcx, row_c + 3 * U, 11, NAVY, anchor="center", valign="middle")
            if settle > 0:
                with ground(CYAN_FILL):
                    sx.tex(rf"${len(path)}$", rcx, row_c + tree_h / 2, 26, fade(NAVY, 1 - settle), anchor="center",
                           valign="middle")
            sx.tex(r"\textrm{tokens from}", rcx, row_c + tree_h - 4.5 * U, 7.6, TXT, anchor="center")
            sx.tex(r"\textrm{one target pass}", rcx, row_c + tree_h - 2.5 * U, 7.6, TXT, anchor="center")

        # ---- the roofline: the marker counts the tree's tokens as it grows
        if done:
            n_scored, appear = len(rounds[-1]["nodes"]), 1.0
        else:
            n_scored = 1 + sum(1 for i, n in enumerate(nodes) if i and u >= GROW * (n["depth"] - 1) + GROW * 0.5)
            appear = 1.0
        roofline_panel(roof_x, row_c, roof_w, tree_h, n_scored, appear)

        # ---- p and q at the node being checked (the root while the tree grows)
        if done:
            node_i, show_p, ap = path[-1], True, 1.0
        elif jt <= 0:
            node_i, show_p, ap = 0, False, smooth(u / (GROW * 0.8))
        else:
            node_i, show_p, ap = path[at], True, smooth(seg * 3) if jt < 1 else 1.0
        kept_child = nodes[path[path.index(node_i) + 1]]["text"] if node_i != path[-1] else nodes[node_i]["argmax"]
        pq_panel(X0, row_d, pq_w, row_d_h, nodes[node_i], kept_child, ap, show_p)

        # ---- the speedup surface: the measured alpha so far, over every node verified
        seen = [a for r in checked[:k] for a in r]
        if not done and jt > 0:
            seen += [nodes[i]["alpha"] for i in path[: at + 1] if nodes[i]["alpha"] is not None]
        elif not done and jt <= 0:
            pass
        else:
            seen = [a for r in checked for a in r]
        alpha_hat = sum(seen) / len(seen) if seen else None
        surface_panel(X0 + pq_w + 2 * U, row_d, W - 2 * X0 - pq_w - 2 * U, row_d_h, alpha_hat, len(seen), depth,
                      time)

        if done:
            appear = smooth((s_ - per * len(rounds)) / 0.6)
            top = row_c + title_h(tree_title, 8) + 1.5 * U
            row = (tree_h - (top - row_c) - PAD) / len(rounds)
            with ground(BOX_FILL):
                for j, r in enumerate(rounds):
                    y = top + row * (j + 0.5)
                    sx.tex(rf"\textrm{{round {j + 1}}}", X0 + PAD, y, 7.2, fade(TXT, 1 - appear), valign="middle")
                    x = X0 + PAD + 6 * U
                    toks = [r["nodes"][i]["text"] for i in r["path"][1:]] + [r["bonus"]]
                    for m, tok in enumerate(toks):
                        if m:
                            edge(x - 1.5 * U, y, x, y, "kept", 1 - appear)
                        x += tag(tok, x, y, "bonus" if m == len(toks) - 1 else "kept", 1 - appear) + 1.5 * U
            return

        with ground(BOX_FILL):
            grow = {i: smooth((u - GROW * (n["depth"] - 1)) / GROW) for i, n in enumerate(nodes) if i}
            state, gone = {}, {}
            if jt > 0:
                for i in range(1, len(nodes)):
                    if verdict_depth >= nodes[i]["depth"]:
                        state[i] = "kept" if i in path else "rejected"
                for i in range(1, len(nodes)):
                    if i not in path:
                        gone[i] = 0.5 * min(1.0, max(0.0, v / (hops + 1))) + 0.5 * settle
            if fly > 0:
                for i in path:
                    gone[i] = 1.0
            draw_tree(rnd, place, ws, state, gone, grow)

            # The node being checked, ringed in the tree as in the panel below.
            if fly == 0:
                ring = node_i
                rxx, ryy = place[ring]
                sx.rect(rxx - 2.5, ryy - TAG_H / 2 - 2.5, ws[ring] + 5, TAG_H + 5, fill=None,
                        stroke=fade(CYAN_EDGE, settle), width=1.1)

            if 0 < jt < 1 and at < hops:               # the point that carries the verdict along a hop
                a_, b_ = path[at], path[at + 1]
                xa, ya, xb, yb = place[a_][0] + ws[a_], place[a_][1], place[b_][0], place[b_][1]
                f = smooth(seg)
                e = f * f * (3 - 2 * f)
                sx.circle(xa + (xb - xa) * f, ya + (yb - ya) * e, 2.8, fill=NAVY, stroke=None)
                sx.circle(xa + (xb - xa) * f, ya + (yb - ya) * e, 5, fill=None, stroke=CYAN_EDGE, width=0.8)

            if jt >= 1 - 1 / (hops + 1) and fly == 0:  # the target's own token, once the last node is reached
                a = smooth((v - hops) * 1.5) if jt < 1 else 1.0
                edge(place[last][0] + ws[last], by, bx, by, "kept", 0, a)
                tag(rnd["bonus"], bx, by, "bonus", 1 - a)

        if fly > 0:
            tags = [(place[i][0], place[i][1], nodes[i]["text"], "kept") for i in path[1:]]
            tags.append((bx, by, rnd["bonus"], "bonus"))
            _, dst = sentence_x(before + words[k])
            for (x, y, tok, kind), tx in zip(tags, dst[len(before):]):
                sx_, sy = x + TAG_PAD, y + 2.6
                cx = sx_ + (tx - sx_) * smooth(min(1.0, fly * 1.5))
                cy = sy + (TEXT_Y - sy) * smooth(max(0.0, fly * 1.5 - 0.5))
                if fly < 0.5:
                    with ground(BOX_FILL):
                        tag(tok, cx - TAG_PAD, cy - 2.6, kind, gone=fly * 1.2)
                else:
                    label(tok.strip(" "), cx, cy, SIZE, sx.lerp_color(NAVY, TXT, smooth((fly - 0.5) / 0.5)))

    return sx.Anim("hero", W, H, scene, duration=total, fps=24, loop=True)


def fig_hero():
    if load("example_tree") is None:
        print("skip hero: no docs/results/example_tree.json")
        return
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        a = hero_anim()
        a.gif(scale=1.5, colors=160, workers=6)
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
                        "[0]split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];"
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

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

    def __init__(self, x, y, w, h, xlim, ylim, xticks, yticks, xlabel=None, ylabel=None, title=None):
        self.x, self.y, self.w, self.h, self.xlim, self.ylim = x, y, w, h, xlim, ylim
        for v in xticks:
            sx.line(self.X(v), y, self.X(v), y + h, stroke=GRID, width=0.5)
        for v in yticks:
            sx.line(x, self.Y(v), x + w, self.Y(v), stroke=GRID, width=0.5)
        sx.line(x, y, x, y + h + 3, stroke=AXIS, width=0.7)
        sx.line(x - 3, y + h, x + w, y + h, stroke=AXIS, width=0.7)
        for v in xticks:
            sx.line(self.X(v), y + h, self.X(v), y + h + 2.5, stroke=AXIS, width=0.5)
            label(f"${v:g}$", self.X(v), y + h + 10, 5.6, TXT, anchor="center", math=True)
        for v in yticks:
            sx.line(x - 2.5, self.Y(v), x, self.Y(v), stroke=AXIS, width=0.5)
            label(f"${v:g}$", x - 5, self.Y(v), 5.6, TXT, anchor="right", valign="middle", math=True)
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


def hero_anim():
    """The README animation as an sx.Anim. Real rounds of one generation: the draft tree grows level by
    level, a point carries the verdict down the kept path, rejected drafts fade out, the kept tags slide
    under the sentence and rise into it as words, and the next round starts from the target's own token."""
    ex, rounds, lead = hero_parts()
    depth = ex["depth"]
    GROW, HOLD, JUDGE, SETTLE, FLY, END = 0.5, 0.15, 0.85, 0.3, 0.75, 1.8
    per = GROW * depth + HOLD + JUDGE + SETTLE + FLY
    total = per * len(rounds) + END
    SIZE, GAP, ROWH, PAD = 10.0, 3 * U, 2.5 * U, 1.5 * U
    sp = space(SIZE)
    words = [[r["nodes"][i]["text"] for i in r["path"][1:]] + [r["bonus"]] for r in rounds]

    # Geometry: a title line, the sentence box, then the tree box with the readout box beside it.
    W = 520
    X0 = 2 * U
    title_y = 2 * U
    sent_y, sent_h = title_y + 3 * U, 5 * U
    tree_y = sent_y + sent_h + 2 * U
    sizes = [tree_size(r, GAP, ROWH) for r in rounds]
    tree_title = r"\textrm{draft tree, round 1 of 3}"
    tree_h = title_h(tree_title, 8) + 2 * U + max(s[1] for s in sizes) + PAD
    read_w = 15 * U
    tree_w = W - 2 * X0 - 2 * U - read_w
    H = tree_y + tree_h + 2 * U
    TEXT_Y = sent_y + sent_h / 2 + 3.4
    TEXT_X = X0 + PAD

    def smooth(v):
        v = max(0.0, min(1.0, v))
        return v * v * v * (v * (6 * v - 15) + 10)

    def sentence_x(tokens):
        """The x after the lead text and these tokens, and where each token's word starts."""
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
               r"\textrm{ in one pass, keep what } $p$ \textrm{ agrees with}", X0, title_y + 1.2 * U, 9, NAVY,
               valign="middle")

        g_end = GROW * depth
        judge = (u - g_end - HOLD) / JUDGE
        settle = smooth((u - g_end - HOLD - JUDGE) / SETTLE)
        fly = 0.0 if done else smooth((u - g_end - HOLD - JUDGE - SETTLE) / FLY)

        # ---- the sentence box
        group(X0, sent_y, W - 2 * X0, sent_h, cyan=True)
        before = [tok for r in words[:k] for tok in r]
        landed = before + (words[k] if done or fly >= 1 else [])
        label(lead.strip(), TEXT_X, TEXT_Y, SIZE, TXT)
        end_x, starts = sentence_x(landed)
        for tok, x in zip(landed, starts):
            label(tok.strip(" "), x, TEXT_Y, SIZE, TXT)
        if fly == 0 or fly >= 1:                       # the caret steps aside while words land
            sx.line(end_x + 2, TEXT_Y - 8, end_x + 2, TEXT_Y + 2.5, stroke=NAVY, width=0.9)

        # ---- the tree box
        n_total = sum(len(r) for r in words)
        title = (rf"\textrm{{draft tree, round {k + 1} of {len(rounds)}}}" if not done
                 else r"\textrm{every round verified by the target}")
        group(X0, tree_y, tree_w, tree_h)
        if fly == 0:                                   # the title steps aside for the words in flight
            with ground(BOX_FILL):
                sx.tex(title, X0 + PAD, tree_y + PAD, 8, fade(NAVY, 0 if done else settle), valign="top")
        _, th_k, rel, ws = sizes[k]
        body_h = max(s_[1] for s_ in sizes)
        first_row = tree_y + title_h(tree_title, 8) + 2 * U + TAG_H / 2 + (body_h - th_k) / 2   # centred
        place = [(X0 + PAD + px, first_row + py) for px, py in rel]
        last = path[-1]
        bx, by = place[last][0] + ws[last] + 2.5 * U, place[last][1]

        # ---- the readout box
        rx = X0 + tree_w + 2 * U
        group(rx, tree_y, read_w, tree_h, cyan=True)
        rcx = rx + read_w / 2
        if done:
            sx.tex(r"$\bar\tau$", rcx, tree_y + 3 * U, 11, NAVY, anchor="center", valign="middle")
            sx.tex(rf"${n_total / len(rounds):.1f}$", rcx, tree_y + tree_h / 2, 26, NAVY, anchor="center",
                   valign="middle")
            sx.tex(rf"\textrm{{{n_total} tokens in}}", rcx, tree_y + tree_h - 4.5 * U, 7.6, TXT, anchor="center")
            sx.tex(rf"\textrm{{{len(rounds)} target passes}}", rcx, tree_y + tree_h - 2.5 * U, 7.6, TXT,
                   anchor="center")
            # A recap: each round's kept chain and the target's own token, one row per round.
            appear = smooth((s_ - per * len(rounds)) / 0.6)
            top = tree_y + title_h(tree_title, 8) + 1.5 * U
            row = (tree_h - (top - tree_y) - PAD) / len(rounds)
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
        sx.tex(r"$\tau$", rcx, tree_y + 3 * U, 11, NAVY, anchor="center", valign="middle")
        if settle > 0:
            with ground(CYAN_FILL):
                sx.tex(rf"${len(path)}$", rcx, tree_y + tree_h / 2, 26, fade(NAVY, 1 - settle), anchor="center",
                       valign="middle")
        sx.tex(r"\textrm{tokens from}", rcx, tree_y + tree_h - 4.5 * U, 7.6, TXT, anchor="center")
        sx.tex(r"\textrm{one target pass}", rcx, tree_y + tree_h - 2.5 * U, 7.6, TXT, anchor="center")

        with ground(BOX_FILL):
            grow = {i: smooth((u - GROW * (n["depth"] - 1)) / GROW) for i, n in enumerate(nodes) if i}
            state, gone = {}, {}
            if judge > 0:
                for i in range(1, len(nodes)):
                    if judge * (depth + 0.3) >= nodes[i]["depth"]:
                        state[i] = "kept" if i in path else "rejected"
                for i in range(1, len(nodes)):
                    if i not in path:
                        gone[i] = 0.5 * min(1.0, max(0.0, judge)) + 0.5 * settle    # dimmed, gone before the flight
            if fly > 0:
                for i in path:
                    gone[i] = 1.0                          # the kept tags leave the tree and fly
            draw_tree(rnd, place, ws, state, gone, grow)

            if 0 < judge < 1:                              # the point that carries the verdict
                hops = [(place[a][0] + ws[a], place[a][1], place[b][0], place[b][1]) for a, b in zip(path, path[1:])]
                if hops:
                    v = smooth(judge) * len(hops)
                    h = min(int(v), len(hops) - 1)
                    f = v - h
                    xa, ya, xb, yb = hops[h]
                    e = f * f * (3 - 2 * f)
                    sx.circle(xa + (xb - xa) * f, ya + (yb - ya) * e, 2.8, fill=NAVY, stroke=None)
                    sx.circle(xa + (xb - xa) * f, ya + (yb - ya) * e, 5, fill=None, stroke=CYAN_EDGE, width=0.8)

            if judge >= 1 and fly == 0:                    # the target's own token at the end of the path
                a = smooth((u - g_end - HOLD - JUDGE) / (SETTLE * 0.8))
                edge(place[last][0] + ws[last], by, bx, by, "kept", 0, a)
                tag(rnd["bonus"], bx, by, "bonus", 1 - a)

        if fly > 0:
            # One progress for all words in flight: their gaps blend tree and sentence spacing, so they never
            # meet. Across first, below the sentence, then up into the slot.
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
        a.gif(scale=2, colors=128, workers=6)
        a.mp4(scale=3, bg=PAPER, workers=6)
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

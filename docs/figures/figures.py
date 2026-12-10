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


def fade(color, amount):
    """`color` with `amount` of the white paper mixed in (0 = as is, 1 = gone). Stands in for opacity, which
    LaTeX labels don't take."""
    return sx.lerp_color(color, PAPER, max(0.0, min(1.0, amount)))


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


def eqbox(x, y, w, h, cyan=False):
    """A rounded equation box: lavender with a violet border, or the cyan variant."""
    fill, edge = (CYAN_FILL, CYAN_EDGE) if cyan else (BOX_FILL, BOX_EDGE)
    sx.rect(x, y, w, h, radius=0 if cyan else 6, fill=fill, stroke=edge, width=1.1 if not cyan else 0.8)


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


TAG_H, TAG_PAD, TAG_SIZE = 12.0, 4.2, 7.2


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
        ink = fade(PAPER, 0)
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
def fig_method():
    ex = load("example_tree")
    if ex is None:
        print("skip method: no docs/results/example_tree.json (run docs/figures/example.py)")
        return
    rnd = best_round(ex)
    nodes, path = rnd["nodes"], rnd["path"]
    N = len(nodes)
    W = 500

    def draw():
        # ---- the tree, top left
        sx.tex(r"\textrm{draft tree from } $q$ \textrm{ (Qwen3-0.6B-Base)}", 12, 16, 7.4, NAVY)
        top, rowh = 40, 21
        place, ws, _ = place_tree(rnd, 14, top, 30, rowh)
        draw_tree(rnd, place, ws, verdict(rnd))
        for i in range(1, N):
            x, y = place[i]
            label(f".{round(nodes[i]['q'] * 100):02d}" if nodes[i]["q"] < 1 else "1", x + 1, y + TAG_H / 2 + 6.4,
                  5.2, DASH if i not in path else VIOLET)
        last = path[-1]
        bx = place[last][0] + ws[last] + 22
        edge(place[last][0] + ws[last], place[last][1], bx, place[last][1], "kept")
        sx.circle(bx, place[last][1], 1.6, fill=NAVY, stroke=None)
        tag(rnd["bonus"], bx, place[last][1], "bonus")
        bonus_right = bx + tag_w(rnd["bonus"])
        tree_right = max(bonus_right, max(p[0] + w for p, w in zip(place, ws)))
        tree_bottom = top + max(r for _, r in tree_layout(nodes)[0]) * rowh + TAG_H / 2 + 10
        label("from the target", bx + tag_w(rnd["bonus"]) / 2, place[last][1] - TAG_H / 2 - 4, 5.8, CYAN_EDGE,
              anchor="center")

        # ---- the rule, top right, in the big equation box
        ex0 = tree_right + 22
        ew = W - 12 - ex0
        eqbox(ex0, 8, ew, 100)
        sx.tex(r"\textrm{Speculative sampling, exact for } $p$", ex0 + ew / 2, 26, 8.2, NAVY, anchor="center")
        sx.tex(r"$x \sim q:\ \textrm{keep with prob. } \min\!\Bigl(1, \dfrac{p(x)}{q(x)}\Bigr)$",
               ex0 + ew / 2, 56, 9.5, NAVY, anchor="center")
        sx.tex(r"$\textrm{else } y \sim \dfrac{(p - q)_+}{\lVert (p - q)_+ \rVert_1}$",
               ex0 + ew / 2, 90, 9.5, NAVY, anchor="center")

        # ---- the mask, bottom left
        my0 = max(tree_bottom, 116) + 18
        sx.tex(r"\textrm{one target pass over the whole tree: attention mask}", 12, my0, 7.4, NAVY)
        cell = 8.4
        lab_w = max(width(show(n["text"]), 6.2) for n in nodes) + 7
        mx = 14 + lab_w
        my = my0 + 20
        pre = 4
        label("prefix", mx + pre * cell / 2, my - 5, 5.8, CYAN_EDGE, anchor="center")
        label("tree", mx + (pre + 0.7) * cell + N * cell / 2, my - 5, 5.8, VIOLET, anchor="center")
        anc = []
        for i in range(N):
            a, j = set(), i
            while j >= 0:
                a.add(j)
                j = nodes[j]["parent"]
            anc.append(a)
        on = set(path)
        for i in range(N):
            y = my + i * cell
            label(show(nodes[i]["text"]), mx - 4, y + cell / 2, 6.2, NAVY if i in on else TXT, anchor="right",
                  valign="middle")
            for c in range(pre):
                sx.rect(mx + c * cell + 0.5, y + 0.5, cell - 1, cell - 1, fill=CYAN_FILL, stroke=None)
            for j in range(N):
                x = mx + (pre + 0.7) * cell + j * cell
                if j in anc[i]:
                    col = NAVY if (i in on and j in on) else CHIP
                else:
                    col = "#F3F2FF"
                sx.rect(x + 0.5, y + 0.5, cell - 1, cell - 1, fill=col, stroke=None)
        mask_r = mx + (pre + 0.7) * cell + N * cell
        mask_b = my + N * cell

        # ---- the result, bottom right: the sentence and tau, with the chain formula in the cyan box
        rx = mask_r + 26
        sx.tex(r"\textrm{kept path, then the target's own token}", rx, my0, 7.4, NAVY)
        size = 8.4
        x, ty = rx, my + 4
        ctx = rnd["context"].strip()
        x += label(ctx, x, ty, size, "#888888") + space(size)
        toks = [nodes[i]["text"] for i in path[1:]] + [rnd["bonus"]]
        for k, tok in enumerate(toks):
            body = tok.strip(" ")
            if k:
                x += space(size) * (len(tok) - len(tok.lstrip(" ")))
            w = label(body, x, ty, size, NAVY if k < len(toks) - 1 else CYAN_EDGE)
            sx.line(x, ty + 2.6, x + w, ty + 2.6, stroke=NAVY if k < len(toks) - 1 else CYAN_EDGE, width=0.7,
                    dash=[1.6, 1.2] if k == len(toks) - 1 else None)
            x += w
        sx.tex(rf"$\tau = {len(path)}$", rx, ty + 24, 11, NAVY)
        sx.tex(r"\textrm{tokens per target pass (1 without a draft)}", rx + 36, ty + 23, 6.6, TXT)
        cy = ty + 36
        cw = W - 12 - rx
        eqbox(rx, cy, cw, 36, cyan=True)
        sx.tex(r"$\alpha = \sum_x \min(p, q) = 1 - \mathrm{TV}(p, q),\quad"
               r"\mathbb{E}[\tau] = \dfrac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$",
               rx + cw / 2, cy + 18, 8.6, NAVY, anchor="center", valign="middle", maxw=cw - 12)
        return max(mask_b, cy + 36)

    write("method", W, draw)


# ---------------------------------------------------------------- figure: the README animation
def fig_hero():
    """Real rounds of one generation. Each round the draft tree grows level by level, the verdict runs down
    it (a point travels the kept path, rejected drafts dash out), the kept tags fly into the sentence and turn
    into text, and the next round starts from the target's own token."""
    ex = load("example_tree")
    if ex is None:
        print("skip hero: no docs/results/example_tree.json")
        return
    # The first round's root is the chat template's newline; start where the drafts read as words.
    first = next(i for i, r in enumerate(ex["rounds"]) if r["context"].strip() or len(r["path"]) > 1)
    rounds = ex["rounds"][first:]
    lead = "".join(r["nodes"][i]["text"] for r in ex["rounds"][:first] for i in r["path"][1:])
    lead += "".join(r["bonus"] for r in ex["rounds"][:first])
    depth = ex["depth"]
    W, H = 372, 200
    GROW, HOLD, JUDGE, SETTLE, FLY, END = 0.5, 0.15, 0.85, 0.3, 0.75, 1.8
    per = GROW * depth + HOLD + JUDGE + SETTLE + FLY
    total = per * len(rounds) + END
    X0, TEXT_Y, TREE_Y, SIZE = 20, 62, 96, 8.6
    words = [[r["nodes"][i]["text"] for i in r["path"][1:]] + [r["bonus"]] for r in rounds]
    sp = space(SIZE)

    def smooth(v):
        v = max(0.0, min(1.0, v))
        return v * v * v * (v * (6 * v - 15) + 10)

    def sentence_x(tokens):
        """x after the lead text and these tokens, and the left edge of each token's word."""
        x = X0 + width(lead.strip(), SIZE)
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
        sx.tex(r"\textrm{Slipstream: draft a tree with } $q$\textrm{, verify it with } $p$"
               r"\textrm{ in one pass, keep what } $p$ \textrm{ agrees with}", X0, 26, 7.4, NAVY)
        sx.line(X0, 35, W - X0, 35, stroke=GRID, width=0.6)

        g_end = GROW * depth
        judge = (u - g_end - HOLD) / JUDGE
        settle = smooth((u - g_end - HOLD - JUDGE) / SETTLE)
        fly = smooth((u - g_end - HOLD - JUDGE - SETTLE) / FLY)

        # The sentence so far.
        before = [tok for r in words[:k] for tok in r]
        label(lead.strip(), X0, TEXT_Y, SIZE, TXT)
        end_x, starts = sentence_x(before + (words[k] if done or fly >= 1 else []))
        for tok, x in zip(before, starts):
            label(tok.strip(" "), x, TEXT_Y, SIZE, TXT)

        if done:
            for tok, x in zip(words[k], starts[len(before):]):
                label(tok.strip(" "), x, TEXT_Y, SIZE, TXT)
            n = sum(len(r) for r in words)
            sx.tex(rf"\textrm{{{n} tokens in {len(rounds)} target passes:}} $\bar\tau = {n / len(rounds):.1f}$",
                   W - X0, H - 16, 7.6, NAVY, anchor="right")
            return
        if fly == 0 or fly >= 1:                       # the caret steps aside while words land
            caret_x = end_x if fly < 1 else sentence_x(before + words[k])[0]
            sx.line(caret_x + 1.5, TEXT_Y - 7, caret_x + 1.5, TEXT_Y + 2, stroke=NAVY, width=0.8)

        place, ws, _ = place_tree(rnd, X0, TREE_Y, 26, 18)
        grow = {i: smooth((u - GROW * (n["depth"] - 1)) / GROW) for i, n in enumerate(nodes) if i}
        state, gone = {}, {}
        if judge > 0:
            for i in range(1, len(nodes)):
                if judge * (depth + 0.3) >= nodes[i]["depth"]:
                    state[i] = "kept" if i in path else "rejected"
            for i in range(1, len(nodes)):
                if i not in path:
                    gone[i] = 0.5 * min(1.0, max(0.0, judge)) + 0.5 * settle    # dimmed, then gone before the flight
        if fly > 0:
            for i in path:
                gone[i] = 1.0                       # the kept tags leave the tree and fly
        draw_tree(rnd, place, ws, state, gone, grow)

        # The point that carries the verdict down the kept path.
        if 0 < judge < 1:
            hops = [(place[a][0] + ws[a], place[a][1], place[b][0], place[b][1]) for a, b in zip(path, path[1:])]
            if hops:
                v = smooth(judge) * len(hops)
                h = min(int(v), len(hops) - 1)
                f = v - h
                x0, y0, x1, y1 = hops[h]
                e = f * f * (3 - 2 * f)
                sx.circle(x0 + (x1 - x0) * f, y0 + (y1 - y0) * e, 2.6, fill=NAVY, stroke=None)
                sx.circle(x0 + (x1 - x0) * f, y0 + (y1 - y0) * e, 4.6, fill=None, stroke=CYAN_EDGE, width=0.7)

        # The bonus token appears at the end of the kept path once the verdict reaches it.
        last = path[-1]
        bx = place[last][0] + ws[last] + 20
        by = place[last][1]
        if judge >= 1:
            a = smooth((u - g_end - HOLD - JUDGE) / (SETTLE * 0.8))
            if fly == 0:
                edge(place[last][0] + ws[last], by, bx, by, "kept", 0, a)
                tag(rnd["bonus"], bx, by, "bonus", 1 - a)

        # The kept tags (and the bonus) fly into the sentence and turn into words.
        if fly > 0:
            tags = [(place[i][0], place[i][1], nodes[i]["text"], "kept") for i in path[1:]]
            tags.append((bx, by, rnd["bonus"], "bonus"))
            _, dst = sentence_x(before + words[k])
            dst = dst[len(before):]
            for j, ((x, y, tok, kind), tx) in enumerate(zip(tags, dst)):
                f = fly       # one progress for all: gaps blend tree and sentence spacing, so words never meet
                # The tag leaves the tree; halfway it sheds its box and the bare word lands in the sentence.
                sx_, sy = x + TAG_PAD, y + 2.6                   # where the tag's text sits, baseline
                # Across first, below the sentence, then up into its own slot: no word passes through another.
                cx = sx_ + (tx - sx_) * smooth(min(1.0, f * 1.5))
                cy = sy + (TEXT_Y - sy) * smooth(max(0.0, f * 1.5 - 0.5))
                if f < 0.5:
                    tag(tok, cx - TAG_PAD, cy - 2.6, kind, gone=f * 1.2)
                elif f > 0:
                    label(tok.strip(" "), cx, cy, SIZE, sx.lerp_color(NAVY, TXT, smooth((f - 0.5) / 0.5)))

        # tau for this round, once settled.
        if settle > 0:
            sx.tex(rf"$\tau = {len(path)}$", W - X0, H - 16, 9, fade(NAVY, 1 - settle), anchor="right")
            sx.tex(rf"\textrm{{round {k + 1}}}", W - X0 - 34, H - 16, 6.8, fade(TXT, 1 - settle), anchor="right")
        else:
            sx.tex(rf"\textrm{{round {k + 1}}}", W - X0, H - 16, 6.8, TXT, anchor="right")

    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        a = sx.Anim("hero", W, H, scene, duration=total, fps=24, loop=True)
        a.gif(scale=2, colors=128, workers=6)
        a.mp4(scale=3, bg=PAPER, workers=6)
        whiten(os.path.join(tmp, "hero.gif"))
        for ext in ("gif", "mp4"):
            src = os.path.join(tmp, f"hero.{ext}")
            if os.path.exists(src):
                subprocess.run(["cp", src, os.path.join(OUT, f"hero.{ext}")], check=True)
                print(f"wrote docs/figures/hero.{ext} ({os.path.getsize(src) / 1e6:.2f} MB)")
    return scene, W, H, total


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


def fig_style():
    """A specimen of the plot helpers on synthetic curves, to keep the result figures' look in sight."""
    def draw():
        legend_top([(n, c) for n, c in METHODS], 250, 14)
        rng = np.random.default_rng(0)
        xs = np.array([1, 2, 4, 8, 16])
        for j, (title, base) in enumerate([("MT-Bench", 3.1), ("HumanEval", 3.6)]):
            ax = Axes(48 + j * 230, 34, 180, 110, (0, 17), (0.5, 3.5), [1, 2, 4, 8, 16], [1, 2, 3],
                      xlabel=r"\textrm{batch size}", ylabel=r"\textrm{speedup}" if j == 0 else None,
                      title=r"\textrm{" + title + " (synthetic)}")
            ax.vref(8, text=r"\textrm{crossover}" if j == 1 else None)
            for m_, (name, color) in enumerate(METHODS):
                ys = 1 + (base - 1) * (0.55 + 0.15 * m_) * np.exp(-xs / (6 + 2 * m_))
                pts = (np.repeat(xs, 6) + rng.normal(0, 0.15, 30), np.repeat(ys, 6) + rng.normal(0, 0.12, 30))
                ax.series(xs, ys, color, scatter=pts)
        return 180

    write("style", 480, draw)


FIGURES = {"method": fig_method, "hero": fig_hero, "style": fig_style, "speedup": fig_speedup,
           "batch": fig_batch, "drift": fig_drift}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()

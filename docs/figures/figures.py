"""Figures for the README and the paper, drawn with Splinx from the json files in docs/results/.

    SPLINX_CLI=<splinx>/target/release/splinx-cli PYTHONPATH=<splinx>/clients/python \\
        <splinx>/clients/python/.venv/bin/python docs/figures/figures.py [name ...]

Writes docs/figures/<name>.pdf for the paper and <name>.png for the README (the hero is a GIF and an MP4).
Needs pdftoppm. A result figure whose json does not exist yet is skipped.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

from splinx import draw as sx
from splinx import tex as sxtex

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "docs", "results")
OUT = os.path.join(ROOT, "docs", "figures")

# ---------------------------------------------------------------- the look
# The palette of the thesis the paper is typeset like: one ink, one accent, one warning colour.
INK = "#1A254B"      # text, structure, the root
BLUE = "#2B50AA"     # what the target accepted
PINK = "#E05F60"     # where the target disagreed
LIGHT = "#A7BED3"    # secondary marks: draft probabilities, the prefix
GREY = "#9A8F97"     # quiet text
FAINT = "#C9CDD8"    # outlines of nodes that were not used
RULE = "#E4E6EE"     # hairlines
WASH = "#F4F6FA"     # the faintest fill
PAPER = "#FFFFFF"

SANS, MONO = "Inter", "JetBrains Mono"

# Math in Palatino, so labels read like the paper around them.
sxtex.set_preamble(r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathpazo}\usepackage{amsmath,amssymb,graphicx}
\usepackage{xcolor}
\begin{document}
""")


def t(s, x, y, size=7.5, color=INK, weight="regular", anchor="left", font=SANS, **kw):
    """Plain text; y is the baseline. Returns the width."""
    return sx.text(s, x, y, size, color=color, font=font, weight=weight, anchor=anchor, **kw)


def tw(s, size=7.5, weight="regular", font=SANS):
    return sx.textw(s, size, font=font, weight=weight)


def m(s, x, y, size=8, color=INK, anchor="left"):
    """LaTeX in Palatino; y is the baseline."""
    return sx.tex(s, x, y, size, color, anchor=anchor)


def panel(letter, title, x, y, note=None):
    """A panel heading: the letter, a title, and an optional quiet note on the same line."""
    t(letter, x, y, 8.5, INK, "bold")
    w = t(title, x + 11, y, 8.5, INK, "semibold")
    if note:
        m(note, x + 11 + w + 6, y, 8, GREY)


def write(name, W, draw, margin=14, check=True):
    """Draw twice: once on a tall page to learn where the content ends, then at exactly that height.

    `draw()` returns the y where its content ends. Writes <name>.pdf and a 300 dpi <name>.png.
    """
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        box = {}
        sx.OUT = tmp
        sx.single(name, W, 2000, lambda: box.update(y=draw()))
        H = int(math.ceil(box["y"] + margin))

        def final():
            draw()
            if check:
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


# ---------------------------------------------------------------- plots for the result figures
def axes(P, xt, yt, xl=None, yl=None):
    """Quiet axes: hairline grid at the y ticks, no box, tick labels in Inter."""
    x0, x1 = P.X(P.xlim[0]), P.X(P.xlim[1])
    y0, y1 = P.Y(P.ylim[0]), P.Y(P.ylim[1])
    for v, label in yt:
        y = P.Y(v)
        sx.line(x0, y, x1, y, stroke=RULE, width=0.5)
        t(label, x0 - 5, y + 2.4, 6.5, GREY, anchor="right")
    sx.line(x0, y0, x1, y0, stroke=INK, width=0.6)
    for v, label in xt:
        x = P.X(v)
        sx.line(x, y0, x, y0 + 2.5, stroke=INK, width=0.6)
        t(label, x, y0 + 11, 6.5, GREY, anchor="center")
    if xl:
        t(xl, (x0 + x1) / 2, y0 + 24, 7, INK, anchor="center")
    if yl:
        t(yl, x0, y1 - 8, 7, INK)


def series_label(P, xs, ys, label, color, dy=0):
    """Name a line at its right end instead of in a legend."""
    t(label, P.X(xs[-1]) + 5, P.Y(ys[-1]) + 2.4 + dy, 7, color, "semibold")


# ---------------------------------------------------------------- tokens and trees
def show(token):
    """A token as it reads on a chip: no leading space, visible newlines."""
    s = token.replace("\n", "↵").strip(" ")
    return s if s else "␣"


def tree_layout(nodes):
    """Depth to the right; leaves get consecutive rows in depth-first order and parents sit between their
    first and last child. Returns (depth, row) per node."""
    kids = [[] for _ in nodes]
    for i, n in enumerate(nodes):
        if n["parent"] >= 0:
            kids[n["parent"]].append(i)
    row = [0.0] * len(nodes)
    nxt = [0]

    def visit(i):
        if not kids[i]:
            row[i] = nxt[0]
            nxt[0] += 1
            return
        for c in kids[i]:
            visit(c)
        row[i] = (row[kids[i][0]] + row[kids[i][-1]]) / 2

    visit(0)
    return [(n["depth"], row[i]) for i, n in enumerate(nodes)], kids


CHIP_H, CHIP_PAD, CHIP_SIZE = 13.0, 5.5, 7.2


def chip_w(token):
    return tw(show(token), CHIP_SIZE, "medium") + 2 * CHIP_PAD


def chip(token, x, y, kind, opacity=100):
    """A token on a rounded chip, left edge at x, vertically centred on y.

    kind: "root" (ink), "kept" (blue), "open" (still a proposal), "dropped" (not on the kept path),
    "rejected" (dropped, at the moment the target turns it down), "bonus" (the target's own token).
    """
    w = chip_w(token)
    fill, stroke, ink, weight = {
        "root": (INK, None, PAPER, "medium"),
        "kept": (BLUE, None, PAPER, "medium"),
        "open": (PAPER, INK, INK, "medium"),
        "dropped": (PAPER, FAINT, GREY, "medium"),
        "rejected": (PAPER, PINK, PINK, "medium"),
        "bonus": (PAPER, BLUE, BLUE, "semibold"),
    }[kind]
    dash = [2, 1.5] if kind == "bonus" else None
    sx.rect(x, y - CHIP_H / 2, w, CHIP_H, radius=CHIP_H / 2, fill=fill, stroke=stroke, width=0.7, dash=dash,
            opacity=opacity)
    t(show(token), x + w / 2, y + 2.5, CHIP_SIZE, ink, weight, anchor="center", opacity=opacity)
    return w


def link(x0, y0, x1, y1, color, width=0.7, opacity=100, run=14):
    """A straight run out of the parent (clear of the labels under it), then a smooth S-curve to (x1, y1)."""
    n = 24
    xs = x0 + min(run, (x1 - x0) / 2)
    pts = [(x0, y0)]
    for i in range(n + 1):
        u = i / n
        s = u * u * (3 - 2 * u)
        pts.append((xs + (x1 - xs) * u, y0 + (y1 - y0) * s))
    sx.poly(pts, stroke=color, width=width, fill=None, opacity=opacity)


def draw_tree(rnd, x, y, colw, rowh, status=None, reveal=None, fade=None):
    """Draw one round's draft tree with the root's left edge at x and the first row at y.

    status: node -> chip kind (default "open"). reveal: depth up to which nodes are shown (fractional for
    the newest level fading in). fade: opacity per node. Returns the node centres and widths.
    """
    nodes = rnd["nodes"]
    pos, kids = tree_layout(nodes)
    width = [chip_w(n["text"]) for n in nodes]
    # Each column is as wide as its widest chip, so edges have room and columns line up.
    depth_max = max(d for d, _ in pos)
    colx, cx = [], x
    for d in range(depth_max + 1):
        colx.append(cx)
        cx += max(width[i] for i in range(len(nodes)) if pos[i][0] == d) + colw
    place = [(colx[d], y + r * rowh) for d, r in pos]
    status = status or {}
    reveal = depth_max + 1 if reveal is None else reveal

    def seen(i):
        return max(0.0, min(1.0, reveal - pos[i][0] + 1))

    for i, n in enumerate(nodes):
        p = n["parent"]
        if p < 0 or seen(i) <= 0:
            continue
        kind = status.get(i, "open")
        on_path = kind == "kept" and status.get(p) in ("kept", "root")
        op = int(100 * seen(i) * (fade or {}).get(i, 1.0))
        col = BLUE if on_path else {"dropped": FAINT, "rejected": PINK}.get(kind, LIGHT)
        link(place[p][0] + width[p], place[p][1], place[i][0], place[i][1], col, 0.9 if on_path else 0.6, op)
    for i, n in enumerate(nodes):
        if seen(i) <= 0:
            continue
        op = int(100 * seen(i) * (fade or {}).get(i, 1.0))
        kind = "root" if i == 0 else status.get(i, "open")
        chip(n["text"], place[i][0], place[i][1], kind, op)
    return place, width, kids


def statuses(rnd):
    """Kept path in blue; everything else dropped."""
    keep = set(rnd["path"])
    return {i: ("root" if i == 0 else "kept" if i in keep else "dropped") for i in range(len(rnd["nodes"]))}


# ---------------------------------------------------------------- figure: the method
def fig_method():
    ex = load("example_tree")
    if ex is None:
        print("skip method: no docs/results/example_tree.json (run docs/figures/example.py)")
        return
    rnd = max(ex["rounds"], key=lambda r: (len(r["path"]), len(r["nodes"])))   # the most telling round
    nodes, path = rnd["nodes"], rnd["path"]
    N = len(nodes)
    W = 470

    def draw():
        L = 8
        # (a) the tree, with the draft probability of each node under it
        panel("a", "Draft", L, 16, r"the draft $q$ grows a tree from the last token")
        rowh = 24
        top = 42
        place, width, _ = draw_tree(rnd, L + 2, top, 34, rowh, statuses(rnd))
        for i, n in enumerate(nodes):
            if i == 0:
                continue
            x, y = place[i]
            # The draft probability under the chip: a hairline bar as long as q, and its value.
            by = y + CHIP_H / 2 + 3
            sx.line(x + 3, by, x + 3 + 26 * n["q"], by, stroke=LIGHT, width=1.2, cap="round")
            sx.line(x + 3 + 26 * n["q"], by, x + 29, by, stroke=WASH, width=1.2, cap="round")
            t(f"{n['q']:.2f}".lstrip("0"), x + 32, by + 2, 5.2, GREY)
        last = path[-1]
        bx = place[last][0] + width[last] + 18
        by = place[last][1]
        link(place[last][0] + width[last], by, bx, by, BLUE, 0.9)
        chip(rnd["bonus"], bx, by, "bonus")
        bonus_right = bx + chip_w(rnd["bonus"])

        # A key in the free space to the right of the tree.
        kx = max(bonus_right, max(p[0] + w for p, w in zip(place, width))) + 34
        ky = top + 2
        sx.line(kx - 14, top - 6, kx - 14, top + 4 * rowh + 2, stroke=RULE, width=0.6)
        for kind, label in [("root", "last token, not yet verified"), ("kept", "draft the target agreed with"),
                            ("dropped", "draft the target did not take"), ("bonus", "the target's own next token")]:
            w = chip("tok", kx, ky, kind)
            t(label, kx + w + 7, ky + 2.4, 6.6, INK)
            ky += 19
        sx.line(kx + 3, ky, kx + 3 + 26 * 0.6, ky, stroke=LIGHT, width=1.2, cap="round")
        sx.line(kx + 3 + 26 * 0.6, ky, kx + 29, ky, stroke=WASH, width=1.2, cap="round")
        t(".60", kx + 32, ky + 2, 5.2, GREY)
        t("draft probability", kx + 46, ky + 2.4, 6.6, INK)
        rows = max(r for _, r in tree_layout(nodes)[0])
        tree_bottom = top + rows * rowh + CHIP_H / 2 + 8

        # (b) the mask the target verifies the tree with
        yb = tree_bottom + 26
        panel("b", "Verify", L, yb, r"the target $p$ scores every node in one pass")
        cell = 8.6
        label_w = max(tw(show(n["text"]), 6.4) for n in nodes) + 6
        mx = L + 2 + label_w
        my = yb + 24
        pre = 4                                         # columns standing for the committed prefix
        t("prefix", mx + pre * cell / 2, my - 4, 5.6, GREY, anchor="center")
        t("tree", mx + (pre + 0.6) * cell + N * cell / 2, my - 4, 5.6, GREY, anchor="center")
        anc = []
        for i in range(N):
            a, j = set(), i
            while j >= 0:
                a.add(j)
                j = nodes[j]["parent"]
            anc.append(a)
        on_path = set(path)
        for i in range(N):
            y = my + i * cell
            t(show(nodes[i]["text"]), mx - 4, y + cell / 2 + 2.2, 6.4, BLUE if i in on_path else INK, anchor="right")
            for c in range(pre):
                sx.rect(mx + c * cell + 0.6, y + 0.6, cell - 1.2, cell - 1.2, fill=LIGHT, stroke=None, opacity=55)
            for j in range(N):
                x = mx + (pre + 0.6) * cell + j * cell
                if j in anc[i]:
                    col = BLUE if (i in on_path and j in on_path) else INK
                    sx.rect(x + 0.6, y + 0.6, cell - 1.2, cell - 1.2, fill=col, stroke=None)
                else:
                    sx.rect(x + 0.6, y + 0.6, cell - 1.2, cell - 1.2, fill=WASH, stroke=None)
        mask_right = mx + (pre + 0.6) * cell + N * cell
        mask_bottom = my + N * cell

        # (c) the rule, beside the mask
        cx = mask_right + 26
        panel("c", "Keep", cx, yb)
        yy = yb + 24
        for k, line in enumerate([
            "The target walks down from the root while its",
            "own next token is one of the node's children,",
            "then appends that token. Every token written",
            "is the target's own choice, so the output is",
            "exactly what it would have produced alone.",
        ]):
            t(line, cx, yy + 11 * k, 7, INK)
        yy += 11
        # The resulting text: context, kept tokens, bonus.
        ty = yy + 54
        ctx = rnd["context"].replace("\n", " ")
        ctx = ("…" + ctx[-34:]) if len(ctx) > 34 else ctx
        x = cx
        x += t(ctx, x, ty, 7.4, GREY)
        tokens = [nodes[i]["text"] for i in path[1:]] + [rnd["bonus"]]
        for k, s_ in enumerate(tokens):
            body = s_.lstrip()
            # The leading space, not underlined. A lone space measures 0, so measure it between letters.
            x += (len(s_) - len(body)) * (tw("a a", 7.4, "semibold") - tw("aa", 7.4, "semibold"))
            w = t(body, x, ty, 7.4, BLUE, "semibold")
            sx.line(x, ty + 2.4, x + w, ty + 2.4, stroke=BLUE, width=0.8,
                    dash=[1.6, 1.2] if k == len(tokens) - 1 else None)
            x += w
        n_new = len(path)
        m(rf"$\tau = {n_new}$", cx, ty + 22, 8.5, INK)
        t("tokens from one target pass, against 1 without a draft", cx + 34, ty + 21.5, 6.6, GREY)
        return max(mask_bottom, ty + 26)

    write("method", W, draw)


# ---------------------------------------------------------------- figure: the README animation
def fig_hero():
    """Real rounds of one generation: a tree grows level by level, the target's verdict sweeps down it (kept
    drafts turn blue, rejected ones flash pink), the kept tokens slide into the sentence, and the next round
    starts from the target's own token."""
    ex = load("example_tree")
    if ex is None:
        print("skip hero: no docs/results/example_tree.json")
        return
    # The first round's root is the chat template's newline; start where the drafts read as words.
    rounds = [r for r in ex["rounds"] if r["context"].strip() or len(r["path"]) > 1]
    first = ex["rounds"].index(rounds[0])
    lead = "".join(r["nodes"][i]["text"] for r in ex["rounds"][:first] for i in r["path"][1:])
    lead += "".join(r["bonus"] for r in ex["rounds"][:first])
    depth = ex["depth"]
    W, H = 400, 196
    GROW, HOLD, JUDGE, SETTLE, MOVE, END = 0.42, 0.2, 0.7, 0.35, 0.6, 1.6
    per = GROW * depth + HOLD + JUDGE + SETTLE + MOVE
    total = per * len(rounds) + END
    X0, TEXT_Y, TREE_Y = 22, 58, 92
    words = [[r["nodes"][i]["text"] for i in r["path"][1:]] + [r["bonus"]] for r in rounds]

    def phase(u, start, length):
        v = max(0.0, min(1.0, (u - start) / length))
        return v * v * (3 - 2 * v)

    def scene(time):
        s_ = time * total
        k = min(int(s_ // per), len(rounds) - 1)
        u = s_ - k * per
        rnd = rounds[k]
        keep = set(rnd["path"])
        sx.rect(0, 0, W, H, fill=PAPER, stroke=None)
        w = t("Slipstream", X0, 26, 8.5, INK, "semibold")
        t("draft a tree, verify it in one pass, keep what the target agrees with", X0 + w + 8, 26, 6.6, GREY)
        sx.line(X0, 35, W - X0, 35, stroke=RULE, width=0.5)

        g_end = GROW * depth
        judge = phase(u, g_end + HOLD, JUDGE)
        settle = phase(u, g_end + HOLD + JUDGE, SETTLE)
        move = phase(u, g_end + HOLD + JUDGE + SETTLE, MOVE)
        done = s_ >= per * len(rounds)

        # The sentence: everything kept so far, this round's tokens arriving in blue.
        x = X0 + t(lead, X0, TEXT_Y, 8.6, INK)
        for r in words[:k]:
            for tok in r:
                x += t(tok, x, TEXT_Y, 8.6, INK)
        if move > 0:
            for tok in words[k]:
                x += t(tok, x, TEXT_Y, 8.6, INK if done else BLUE,
                       opacity=int(100 * move))
        if not done:
            sx.line(x + 1.5, TEXT_Y - 7, x + 1.5, TEXT_Y + 2, stroke=BLUE, width=0.8)      # the cursor

        if done:
            n = sum(len(r) for r in words)
            t(f"{n} tokens in {len(rounds)} target passes", W - X0, H - 16, 6.6, BLUE, "semibold", anchor="right")
            return

        status, fade = {}, {}
        for i in range(1, len(rnd["nodes"])):
            d = rnd["nodes"][i]["depth"]
            if judge * (depth + 0.4) >= d:                 # the verdict sweeps down level by level
                if i in keep:
                    status[i] = "kept"
                else:
                    status[i] = "rejected" if settle < 0.5 else "dropped"
                    fade[i] = 1.0 - 0.7 * settle
            if move > 0:
                fade[i] = (1.0 - move) * (1.0 if i in keep else 0.3)
        if move > 0:
            fade[0] = 1.0 - move
        reveal = 1 + min(depth, u / GROW)
        draw_tree(rnd, X0, TREE_Y, 22, 16, status, reveal, fade)

        n_kept = len(rnd["path"])
        label = f"round {k + 1}"
        if settle > 0:
            t(f"{n_kept} tokens from one target pass", W - X0, H - 16, 6.6, BLUE, "semibold", anchor="right",
              opacity=int(100 * settle))
            label_x = W - X0 - tw(f"{n_kept} tokens from one target pass", 6.6, "semibold") - 10
        else:
            label_x = W - X0
        t(label, label_x, H - 16, 6.6, GREY, anchor="right")

    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        a = sx.Anim("hero", W, H, scene, duration=total, fps=24, loop=True)
        a.gif(scale=2, colors=48, workers=6)
        a.mp4(scale=3, bg=PAPER, workers=6)
        for ext in ("gif", "mp4"):
            src = os.path.join(tmp, f"hero.{ext}")
            if os.path.exists(src):
                subprocess.run(["cp", src, os.path.join(OUT, f"hero.{ext}")], check=True)
                print(f"wrote docs/figures/hero.{ext} ({os.path.getsize(src) / 1e6:.2f} MB)")


# ---------------------------------------------------------------- result figures (drawn once results exist)
def fig_speedup():
    """E1: speedup per method and dataset, with bootstrap intervals."""
    rows = load("e1_main")
    if rows is None:
        print("skip speedup: no docs/results/e1_main.json yet")
        return
    raise NotImplementedError("drawn once E1 has run; the json schema is fixed by bench/run.py")


def fig_batch():
    """E3: speedup against batch size, one line per method."""
    rows = load("e3_batch")
    if rows is None:
        print("skip batch: no docs/results/e3_batch.json yet")
        return
    raise NotImplementedError("drawn once E3 has run")


def fig_drift():
    """E4: tokens per target pass over a drifting request stream, frozen against online heads."""
    rows = load("e4_drift")
    if rows is None:
        print("skip drift: no docs/results/e4_drift.json yet")
        return
    raise NotImplementedError("drawn once E4 has run")


FIGURES = {"method": fig_method, "hero": fig_hero, "speedup": fig_speedup, "batch": fig_batch, "drift": fig_drift}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()

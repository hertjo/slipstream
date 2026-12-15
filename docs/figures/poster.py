"""The README poster: five recorded rounds of tree drafting on one grid, each formula tied to the token it acts on.

    SPLINX_CLI=<splinx>/target/release/splinx-cli PYTHONPATH=<splinx>/clients/python \\
    <splinx>/clients/python/.venv/bin/python docs/figures/poster.py [still | loop | preview] [--at 0.5]

`still` writes docs/figures/hero.png, `loop` writes hero.webp and hero.mp4 as well, `preview` records the
timeline in a running Splinx app ($SPLINX_PORT, $SPLINX_LIVE=1). Needs pdftoppm for the still.

Everything drawn is a field of docs/results/example_tree.json (written by example.py):
  a token and its branch      a drafted token; the branch is as wide as the draft's probability q of it
  a dashed stub               a token among the draft's three likeliest that the width budget left out
  the two bars in a token     q (draft) and p (target) of it after its parent; the tick marks min(p, q).
                              The p bars fill in every token at once: that is the target's one pass
  a card tied to a token      that token's own numbers: its next-token bars and overlap, the p/q of the guess,
                              the token the target wrote
  the bright line             the path the target kept; the cyan token is the one the target added itself
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from splinx import draw as sx
from splinx import tex as sxtex

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
W, H = 800, 340                               # points; exports are rendered at 3 to 4 times this in pixels

NIGHT, DEEP, HORIZON = (5, 6, 30), (10, 14, 62), (14, 36, 98)        # the field, from its edge to its glow
GROUND = "#0D205B"                            # what fading type fades into
DRAFT = "#8D86FF"                             # the draft: branches, q
WRONG = "#C58BFF"                             # guesses the target did not take
KEPT, KEPT_GLOW = "#EAFBFF", "#39C6FF"        # the path the target kept
TARGET = "#5FE3FF"                            # the target: its pass, p, its own token
INK, SOFT = "#F3F1FF", "#A9A6DE"              # type

sxtex.set_preamble(r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\begin{document}
""")

SHOWN = (5, 6, 7, 8, 9)                       # first guess wrong, three long runs, then a guess wrong midway
GROW, SWEEP, STEP, SETTLE = 1.5, 1.1, 1.3, 0.8      # seconds: the tree grows, one pass, each verdict, moving on
HOLD = 2.0                                    # seconds the finished poster stands before the loop closes
COL, ROW = 92.0, 30.0                         # the grid every token sits on: one column per depth
CW, CH = 48.0, 18.0                           # a token
X0, Y0 = 56.0, 196.0                          # where the round's root sits on the page
BOX_X, BOX_W = 566.0, 212.0                   # the column of formulas
PLATE = "#0A1246"                             # behind a token or a card


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def fade(color, a):
    """The colour at strength a over the field, or None when it is too faint to draw."""
    return sx.lerp_color(GROUND, color, min(1.0, a)) if a > 0.04 else None


def tex(s, x, y, size, color, **kw):
    return sx.tex(s, x, y, size, color, **kw) if color else 0.0


def text(s, x, y, size, color, **kw):
    return sx.text(s, x, y, size, color, **kw) if color else 0.0


def show(token):
    """A token as it can be printed: byte fragments and newlines have no glyph of their own."""
    if "\ufffd" in token:
        return "<bytes>"
    return token.replace("\n", "\u21b5").strip() or "\u21b5"


def load():
    """The shown rounds on the grid: a column per depth, siblings in rows, in the order they were drafted."""
    rec = json.load(open(os.path.join(ROOT, "docs", "results", "example_tree.json")))
    rounds, x0, y0 = [], 0.0, 0.0
    for k in SHOWN:
        r = rec["rounds"][k]
        nodes, path = r["nodes"], r["path"]
        pos, order = {0: (x0, y0)}, {0: 0.0}
        for d in range(1, 1 + max(n["depth"] for n in nodes)):
            level = sorted((i for i, n in enumerate(nodes) if n["depth"] == d),
                           key=lambda i: (order[nodes[i]["parent"]], -nodes[i]["q"]))
            for j, i in enumerate(level):
                order[i] = j
                pos[i] = (x0 + d, y0 + (len(level) - 1) / 2 - j)
        children = {i: [c for c, n in enumerate(nodes) if n["parent"] == i] for i in range(len(nodes))}
        last, wrong = pos[path[-1]], children[path[-1]]
        # The target's token continues the path; where a guess was wrong, it takes the likeliest guess's place.
        own = pos[max(wrong, key=lambda c: nodes[c]["q"])] if wrong else (last[0] + 1, last[1])
        pruned = {}
        for i, n in enumerate(nodes):                                  # likely tokens the width budget left out
            if children[i]:
                have = {nodes[c]["text"] for c in children[i]}
                ranked = sorted((t for t in n["next"] if t["q"] is not None), key=lambda t: -t["q"])[:3]
                pruned[i] = [t for t in ranked if t["text"] not in have]
        cut = {i for i, n in enumerate(nodes) if i and i not in path and n["parent"] != path[-1]}
        rounds.append(dict(nodes=nodes, path=path, bonus=r["bonus"], context=r["context"], pos=pos, own=own,
                           children=children,
                           pruned=pruned, cut=cut, kept=len(path) - 1, missed=bool(children[path[-1]])))
        x0, y0 = own
    start, t = [], 0.0
    for r in rounds:
        start.append(t)
        r["walk"] = STEP * (r["kept"] + 1)
        t += GROW + SWEEP + r["walk"] + SETTLE
    return rounds, start, t - SETTLE + HOLD


def edge(a, b, upto=1.0):
    """A branch from the right side of one token to the left side of the next, level at both ends."""
    s = np.linspace(0, upto, max(2, int(18 * upto) + 1))
    e = s * s * (3 - 2 * s)
    return np.stack([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * e], 1)


def lit(path, color, width, a, halo=True):
    """A stroke that looks lit: a wide faint one under the line itself."""
    if a <= 0.01:
        return
    if halo:
        sx.poly(path, stroke=color, width=width + 3.5, opacity=9 * a, fill=None, cap="round")
    sx.poly(path, stroke=color, width=width, opacity=100 * min(1.0, a), fill=None, cap="round")


def field():
    """The night behind everything: darker at the edges, a faint glow behind the tree."""
    yy, xx = np.mgrid[0:H * 2, 0:W * 2] / np.array([H * 2, W * 2])[:, None, None]
    g = np.exp(-(np.hypot(xx - 0.36, (yy - Y0 / H) * 1.8) / 0.4) ** 2)[..., None]
    far = np.clip(1.25 - np.hypot(xx - 0.5, (yy - 0.5) * 1.1) * 1.3, 0, 1)[..., None]
    img = np.array(NIGHT) + (np.array(DEEP) - NIGHT) * far + (np.array(HORIZON) - DEEP) * g * 0.8
    img += np.random.default_rng(0).normal(0, 0.9, img.shape[:2] + (1,))      # grain, so gradients don't band
    return np.clip(img, 0, 255).astype(np.uint8)


def token(x, y, label, color, a, q=None, p=None, qa=0.0, pa=0.0, tick=False):
    """A token on the grid, left edge at x, centred on y. With q and p it carries their two bars."""
    if a <= 0.04:
        return
    sx.rect(x, y - CH / 2, CW, CH, radius=3, fill=PLATE, stroke=None, opacity=94 * a)
    sx.rect(x, y - CH / 2, CW, CH, radius=3, fill=None, stroke=color, width=0.6, opacity=75 * a)
    if q is None:
        text(label, x + 5, y + 2.0, 5.4, fade(color, a), font="JetBrains Mono")
        return
    text(label, x + 5, y - 1.6, 5.4, fade(color, a), font="JetBrains Mono")
    full = CW - 10
    for value, yy, c, shown in ((q, y + 2.0, DRAFT, qa), (p, y + 4.8, TARGET, pa)):
        sx.rect(x + 5, yy, full, 1.6, fill=c, stroke=None, opacity=16 * a)
        if shown > 0.01:
            sx.rect(x + 5, yy, max(full * value * shown, 0.3), 1.6, fill=c, stroke=None, opacity=100 * a)
    if tick:
        m = x + 5 + full * min(p, q)
        sx.line(m, y + 1.2, m, y + 7.2, stroke=KEPT, width=0.7, opacity=100 * a)


def box(y, h, title, formula, value, a, color):
    """A formula in its place in the column: lit while a card with its numbers is tied to a token, dim after."""
    if a <= 0.04:
        return
    sx.rect(BOX_X, y, BOX_W, h, radius=5, fill=color, stroke=None, opacity=6 * a)
    sx.rect(BOX_X, y, BOX_W, h, radius=5, fill=None, stroke=color, width=0.7, opacity=85 * a)
    tex(rf"\textit{{{title}}}", BOX_X + 9, y + 11.5, 6.0, fade(SOFT, a))
    tex(formula, BOX_X + 9, y + h - 10.5, 7.6, fade(INK, a))
    if value:
        tex(value, BOX_X + BOX_W - 9, y + h - 10.5, 9.4, fade(color, a), anchor="right")


def card(lx, y, w, h, color, a, pin):
    """A card tied to a token: its line runs down the gap between two columns and turns into the token's side."""
    x = min(max(lx - 14, 18.0), BOX_X - w - 10)
    sx.poly(np.array([(lx, y + h if pin[1] > y else y), (lx, pin[1]), pin]), stroke=color, width=0.6, fill=None,
            opacity=90 * a)
    sx.circle(pin[0], pin[1], 1.3, fill=color, stroke=None, opacity=100 * a)
    sx.rect(x, y, w, h, radius=4, fill=PLATE, stroke=None, opacity=94 * a)
    sx.rect(x, y, w, h, radius=4, fill=None, stroke=color, width=0.7, opacity=90 * a)
    return x, y


def poster():
    rounds, start, total = load()
    night = field()
    # What the simple model of the write-up predicts from the overlaps the walks met, against what was measured.
    met = [r["nodes"][i]["alpha"] for r in rounds for i in r["path"] if r["nodes"][i]["alpha"] is not None]
    alpha_bar, gamma = float(np.mean(met)), max(n["depth"] for n in rounds[0]["nodes"])
    predicted = (1 - alpha_bar ** (gamma + 1)) / (1 - alpha_bar)
    measured = sum(r["kept"] + 1 for r in rounds) / len(rounds)

    def scene(time):
        t = time * total
        now = max(k for k in range(len(rounds)) if t >= start[k])
        breath = smooth(t / 0.7) * smooth((total - t) / 0.7)           # the loop closes through the dark
        # The page rests on the round's root and moves on to the next one while the round settles.
        u_now, cur = t - start[now], rounds[now]
        leave = smooth((u_now - GROW - SWEEP - cur["walk"]) / SETTLE)
        a_ = cur["pos"][0]
        b_ = rounds[now + 1]["pos"][0] if now + 1 < len(rounds) else a_
        cx, cy = a_[0] + (b_[0] - a_[0]) * leave, a_[1] + (b_[1] - a_[1]) * leave

        def at(g):
            """The left-middle of the token in grid cell g."""
            return X0 + (g[0] - cx) * COL, Y0 - (g[1] - cy) * ROW

        sx.image(night, 0, 0, W, H, smooth=True)
        active = {"alpha": None, "keep": None, "own": None}

        for k in range(now + 1):
            r, u = rounds[k], (t - start[k] if k == now else 1e9)
            nodes, path, pos = r["nodes"], r["path"], r["pos"]
            old = 0.6 if k < now else 1.0                              # earlier rounds stay, quieter
            last = k == len(rounds) - 1
            stay = 1.0 if last else 1.0 - smooth((u - GROW - SWEEP - r["walk"]) / (SETTLE * 0.7))
            scored = smooth((u - GROW) / (SWEEP * 0.75))               # the target's pass: every token at once
            step = (u - GROW - SWEEP) / STEP                           # which verdict the walk is at
            chips = []
            for i, n in enumerate(nodes):
                if i == 0:
                    continue
                d, par = n["depth"], n["parent"]
                v = (u - (d - 1) * GROW / 3.4) / (GROW / 3.4 * 0.85)
                grown = smooth(v)
                if grown <= 0 or (i not in path and stay <= 0.01):
                    continue
                on = i in path and step >= path.index(i) - 0.35
                wrong = par == path[-1] and step >= r["kept"] + 0.3
                gone = (i in r["cut"] and step >= 0.3) or wrong
                (ax, ay), (bx, by) = at(pos[par]), at(pos[i])
                c = edge((ax + CW, ay), (bx, by), grown)
                width = 0.45 + 3.3 * n["q"]                            # the draft's probability of this token
                if on:
                    lit(c, KEPT_GLOW, width + 1.2, 0.55 * old * breath)
                    lit(c, KEPT, max(width * 0.55, 0.8), old * breath, halo=False)
                elif gone:
                    sx.poly(c, stroke=WRONG if wrong else DRAFT, width=max(width * 0.7, 0.4), dash=[2.2, 2.2],
                            opacity=(46 if wrong else 26) * old * breath * stay, fill=None)
                else:
                    lit(c, DRAFT, width, (0.55 + 0.45 * n["q"]) * old * breath)
                a = smooth(v - 0.6) * old * breath * (1.0 if on else 0.4 * stay if gone else 1.0)
                chips.append((bx, by, show(n["text"]), KEPT_GLOW if on else WRONG if wrong else DRAFT, a,
                              n["q"], n["p"], smooth(v - 0.9), scored, step >= d - 1.0 and par in path))
            # Likely tokens the width budget left out: they start, and are withdrawn before the next level.
            for i, left in r["pruned"].items():
                d = nodes[i]["depth"] + 1
                v = (u - (d - 1) * GROW / 3.4) / (GROW / 3.4)
                if not 0 < v < 1.25 or k < now:
                    continue
                ax, ay = at(pos[i])
                for j, tk in enumerate(left):
                    tip = (ax + CW + 24, ay + (-1) ** j * (8 + 5 * (j // 2)))
                    sx.poly(edge((ax + CW, ay), tip, smooth(v / 0.5)), stroke=DRAFT, width=0.45 + 3.3 * tk["q"],
                            dash=[1.6, 1.8], fill=None, opacity=60 * smooth((1.25 - v) / 0.4) * breath)
            for chip in chips:
                token(*chip[:5], q=chip[5], p=chip[6], qa=chip[7], pa=chip[8], tick=chip[9])
            # The root, and the target's own token once the walk has stopped.
            rx, ry = at(pos[0])
            if k == 0:
                token(rx, ry, show(nodes[0]["text"]), KEPT_GLOW, old * breath)
            if step >= r["kept"] + 0.45:
                g = smooth((step - r["kept"] - 0.45) / 0.3)
                (ax, ay), (ox, oy) = at(pos[path[-1]]), at(r["own"])
                c = edge((ax + CW, ay), (ox, oy), g)
                lit(c, KEPT_GLOW, 2.4, 0.55 * old * breath)
                lit(c, KEPT, 1.0, old * breath, halo=False)
                shown = smooth((step - r["kept"] - 0.7) / 0.25) * breath
                token(ox, oy, show(r["bonus"]), TARGET, shown * (1.0 if k >= now - 1 else 0.6))
                tex(rf"$\tau = {r['kept'] + 1}$", ox, oy + CH / 2 + 7.0, 5.6, fade(KEPT, shown * old))
            for j, i in enumerate(path):                               # the overlap met at each token of the walk
                if nodes[i]["alpha"] is not None and step >= j + 0.9:
                    px, py = at(pos[i])
                    tex(rf"$\alpha = {nodes[i]['alpha']:.2f}$", px + CW, py + CH / 2 + 6.6, 4.8,
                        fade(KEPT_GLOW, 0.9 * old * breath), anchor="right")
            if k == now:                                               # the text so far, and what this round adds
                size, a = 6.0, breath * smooth(u / 0.4) * (1.0 if last else 1.0 - leave)
                said = "\u2026" + r["context"].replace("\n", "\u21b5")[-44:]
                x = 31 + 0.6 * size * len(said)
                text(said, 31, 72, size, fade(SOFT, 0.85 * a), font="JetBrains Mono")
                for j, i in enumerate(path[1:], 1):
                    if step >= j - 0.35:
                        text(nodes[i]["text"].replace("\n", "\u21b5"), x, 72, size, fade(KEPT, a),
                             font="JetBrains Mono")
                        x += 0.6 * size * len(nodes[i]["text"])
                if step >= r["kept"] + 0.7:
                    text(r["bonus"].replace("\n", "\u21b5"), x, 72, size, fade(TARGET, a), font="JetBrains Mono")
            if k == now:                                               # how deep each level of guesses is
                for d in range(1, 4):
                    g = smooth((u - (d - 1) * GROW / 3.4) / (GROW / 3.4)) * stay * breath
                    tex(rf"\textit{{depth}} ${d}$", at((pos[0][0] + d, 0))[0] + CW / 2, H - 41, 5.2,
                        fade(SOFT, 0.7 * g), anchor="center")
            if k == now and GROW - 0.1 < u < GROW + SWEEP + 0.2:       # say what fills the cyan bars, once a round
                a = smooth((u - GROW + 0.1) / 0.25) * smooth((GROW + SWEEP + 0.2 - u) / 0.3) * breath
                tex(r"\textit{one pass of the target gives $p$ for every token at once}",
                    at((pos[0][0] + 2, 0))[0] + CW / 2, 130, 6.4, fade(TARGET, a), anchor="center")
            # Which formula is acting, and on what.
            if k == now and 0 <= step < r["kept"] + 1:
                j, f = int(step), step - int(step)
                node = path[j]
                if nodes[node]["alpha"] is not None:                   # a leaf has no guesses to compare
                    active["alpha"] = (nodes[node]["alpha"], at(pos[node]),
                                       smooth(f / 0.2) * smooth((1 - f) / 0.12), nodes[node])
                if j < r["kept"] and f > 0.35:
                    nxt = nodes[path[j + 1]]
                    active["keep"] = (min(1.0, nxt["p"] / nxt["q"]), at(pos[path[j + 1]]),
                                      smooth((f - 0.35) / 0.2) * smooth((1 - f) / 0.12), nxt)
            # The target's token: lit until the round ends, and left standing in the last one.
            if k == now and r["kept"] + 0.7 < step and (last or step < r["kept"] + 1.9):
                g = smooth((step - r["kept"] - 0.7) / 0.2)
                g *= 1.0 if last else smooth((r["kept"] + 1.9 - step) / 0.3)
                active["own"] = (r["missed"], at(r["own"]), g, r["bonus"])

        # The formulas: the general form in the column, and the same with this token's numbers tied to the token.
        seen = t - (start[0] + GROW + SWEEP)                           # they appear with the first verdict
        end = smooth((t - (start[-1] + GROW + SWEEP + rounds[-1]["walk"])) / 0.5) * breath
        rest_a = (0.5 + 0.42 * end) * smooth(seen / 0.4) * breath          # all of them stand in the finished poster
        al, kp, ow = active["alpha"], active["keep"], active["own"]
        box(74, 44, "overlap of draft and target at this token",
            r"$\alpha=\sum_x \min\{p(x),q(x)\}=1-\mathrm{TV}(p,q)$",
            rf"${al[0]:.2f}$" if al else "", max(rest_a, (al[2] if al else 0) * breath), KEPT_GLOW)
        box(126, 44, "a guess the target agrees with is kept",
            r"$x\sim q:\ \text{keep w.p.}\ \min\!\big(1,\tfrac{p(x)}{q(x)}\big)$",
            rf"${kp[0]:.2f}$" if kp else "", max(rest_a, (kp[2] if kp else 0) * breath), DRAFT)
        missed = ow[0] if ow else True
        box(178, 44,
            "otherwise the target writes the token itself" if missed else "no guess left: the target adds a token",
            r"$y\sim (p-q)_+\,/\,\lVert (p-q)_+\rVert_1$" if missed else r"$y\sim p(\,\cdot\mid h)$",
            "", max(rest_a, (ow[2] if ow else 0) * breath), TARGET)
        box(230, 58, "tokens per pass: the simple model, and these rounds",
            rf"$\mathbb{{E}}[\tau]=\dfrac{{1-\alpha^{{\gamma+1}}}}{{1-\alpha}}={predicted:.1f}$",
            rf"$\bar\tau={measured:.1f}$", end, KEPT)
        tex(rf"$\bar\alpha={alpha_bar:.2f},\ \gamma={gamma}$; greedy rounds: a kept guess is the target's argmax",
            BOX_X + BOX_W, 300, 5.2, fade(SOFT, end * 0.9), anchor="right")
        if al and al[2] * breath > 0.04:
            a, (nx, ny), n = al[2] * breath, al[1], al[3]
            top = [tk for tk in n["next"] if tk["q"] is not None][:4]
            w, h = 16 + 17 * len(top) + 52, 38
            x, y = card(nx + CW + 6, 82, w, h, KEPT_GLOW, a, (nx + CW, ny - 5))
            for j, tk in enumerate(top):
                bx, by = x + 8 + 17 * j, y + h - 11
                sx.rect(bx, by - 18 * tk["q"], 5, max(18 * tk["q"], 0.3), fill=DRAFT, stroke=None, opacity=100 * a)
                sx.rect(bx + 6, by - 18 * tk["p"], 5, max(18 * tk["p"], 0.3), fill=TARGET, stroke=None,
                        opacity=100 * a)
                m = by - 18 * min(tk["p"], tk["q"])
                sx.line(bx - 1, m, bx + 12, m, stroke=KEPT, width=0.7, opacity=100 * a)
                text(show(tk["text"])[:5], bx + 5.5, by + 6.0, 3.3, fade(SOFT, a), font="JetBrains Mono",
                     anchor="center")
            tex(rf"$\alpha={al[0]:.2f}$", x + w - 8, y + h - 12, 8.2, fade(KEPT_GLOW, a), anchor="right")
            tex(r"\textit{likeliest next tokens}", x + w - 8, y + 10, 4.3, fade(SOFT, a), anchor="right")
        if kp and kp[2] * breath > 0.04:
            a, (nx, ny), n = kp[2] * breath, kp[1], kp[3]
            x, y = card(nx - 6, 264, 122, 18, DRAFT, a, (nx, ny + 5))
            tex(rf"$\min\!\big(1,\,\tfrac{{p}}{{q}}\big)=\min\!\big(1,\,\tfrac{{\textcolor[HTML]{{5FE3FF}}{{{n['p']:.2f}}}}}"
                rf"{{\textcolor[HTML]{{8D86FF}}{{{n['q']:.2f}}}}}\big)={kp[0]:.2f}$\ \ \textit{{kept}}",
                x + 61, y + 12.2, 6.2, fade(INK, a), anchor="center")
        if ow and ow[2] * breath > 0.04:
            a, (nx, ny) = ow[2] * breath, ow[1]
            x, y = card(nx - 6, 264, 122, 18, TARGET, a, (nx, ny + 5))
            lead = (r"$y\sim\tfrac{(p-q)_+}{\lVert (p-q)_+\rVert_1}\ \Rightarrow$" if ow[0]
                    else r"$y\sim p(\,\cdot\mid h)\ \Rightarrow$")
            w0 = tex(lead, x + 9, y + 12.2, 6.2, fade(INK, a))
            text(show(ow[3]), x + 14 + w0, y + 12.0, 6.0, fade(TARGET, a), font="JetBrains Mono")

        # The poster's type, and how to read the marks.
        tex(r"\textbf{Slipstream}", 30, 50, 27, INK)
        y = H - 22
        sx.line(31, y - 2, 47, y - 2, stroke=DRAFT, width=3.2, cap="round")
        sx.line(51, y - 2, 63, y - 2, stroke=DRAFT, width=0.7, cap="round")
        x = 68 + tex(r"branch width $=q$, the draft's probability of the token", 68, y, 5.6, SOFT) + 16
        sx.rect(x, y - 4.6, 14, 1.6, fill=DRAFT, stroke=None)
        sx.rect(x, y - 1.8, 10, 1.6, fill=TARGET, stroke=None)
        sx.line(x + 10, y - 5.4, x + 10, y + 0.6, stroke=KEPT, width=0.7)
        x += 19 + tex(r"in a token: $q$ (draft) and $p$ (target); the tick is $\min(p,q)$", x + 19, y, 5.6, SOFT) + 16
        sx.line(x, y - 2, x + 12, y - 2, stroke=DRAFT, width=0.8, dash=[1.6, 1.8])
        tex(r"likely, but past the width of 4", x + 16, y, 5.6, SOFT)

    return sx.Anim("slipstream-hero", W, H, scene, duration=total, fps=20, loop=True), scene, 1 - 1.0 / total


def still(at, out):
    """One frame as a PNG at four times the page size."""
    _, scene, standing = poster()
    at = standing if at is None else at
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        sx.single("slipstream-hero", W, H, lambda: scene(at))
        subprocess.run(["pdftoppm", "-r", "288", "-png", "-singlefile", os.path.join(tmp, "slipstream-hero.pdf"),
                        out[:-4]], check=True)
    print("wrote", out)


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args[0] if args and not args[0].startswith("--") else "still"
    at = float(args[args.index("--at") + 1]) if "--at" in args else None   # by default, the finished poster
    out = args[args.index("--out") + 1] if "--out" in args else os.path.join(HERE, "hero.png")
    if mode == "still":
        still(at, out)
    elif mode == "preview":
        poster()[0].preview()
    elif mode == "loop":
        with tempfile.TemporaryDirectory() as tmp:
            sx.OUT = tmp
            a = poster()[0]
            a.mp4(scale=4.0, bg="#05061E", workers=6, crf=12)          # 3200 px wide
            # 2400 px wide: over twice the width a README shows it at, so it stays sharp on dense screens.
            a.webp(scale=3.0, bg="#05061E", workers=6, quality=92)
            for ext in ("mp4", "webp"):
                src = os.path.join(tmp, f"slipstream-hero.{ext}")
                subprocess.run(["cp", src, os.path.join(HERE, f"hero.{ext}")], check=True)
                print(f"wrote docs/figures/hero.{ext} ({os.path.getsize(src) / 1e6:.2f} MB)")
        still(at, os.path.join(HERE, "hero.png"))

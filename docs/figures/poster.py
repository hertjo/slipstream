"""The README poster: three recorded rounds of tree drafting, drawn as one stream, with each formula where it acts.

    SPLINX_CLI=<splinx>/target/release/splinx-cli PYTHONPATH=<splinx>/clients/python \\
    <splinx>/clients/python/.venv/bin/python docs/figures/poster.py [still | loop | preview] [--at 0.5]

`still` writes docs/figures/hero.png, `loop` writes hero.webp and hero.mp4 as well, `preview` records the
timeline in a running Splinx app ($SPLINX_PORT, $SPLINX_LIVE=1). Needs pdftoppm for the still.

Everything drawn is a field of docs/results/example_tree.json (written by example.py):
  a branch and its width      a drafted token and the draft's probability q of it after its parent
  a dashed stub               a token among the draft's three likeliest that the width budget left out
  the bars under a token      q (draft) and p (target) of that token after its parent; the bright part is min(p, q)
  the ring                    the target's one pass over the whole tree
  the bright line             the path the target kept; a cyan dot is the token the target added itself
  the value in the alpha box  the overlap sum_x min(p, q) over the whole vocabulary at the node being judged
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
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
W, H = 800, 340                               # points; exports are rendered at 1.5 to 2 times this in pixels

NIGHT, DEEP, HORIZON = (5, 6, 30), (10, 14, 62), (14, 36, 98)        # the field, from its edge to its glow
GROUND = "#0A0E3C"                            # what fading type fades into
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

SHOWN = (0, 1, 2)                             # a round whose first guess is wrong, then two long runs
GROW, SWEEP, STEP, SETTLE = 1.7, 1.3, 1.0, 0.9      # seconds: the tree grows, one pass, each verdict, moving on
HOLD = 2.0                                    # seconds the finished poster stands before the loop closes
SPACING, RISE = 84.0, 35.0                    # points per token along the stream, and per sibling across it
ANCHOR = (0.14, 0.58)                         # where the round's root sits on the page
BOX_X, BOX_W = 566.0, 212.0                   # the column of formulas


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def fade(color, a):
    return sx.lerp_color(GROUND, color, min(1.0, max(0.0, a)))


def show(token):
    """A token as it can be printed: byte fragments and newlines have no glyph of their own."""
    if "\ufffd" in token:
        return "<bytes>"
    return token.replace("\n", "\u21b5").strip() or "\u21b5"


def load():
    """The shown rounds, each laid out: levels evenly spaced across the stream, in the order they were drafted."""
    rec = json.load(open(os.path.join(ROOT, "docs", "results", "example_tree.json")))
    rounds, x0, y0 = [], 0.0, 0.0
    for k in SHOWN:
        r = rec["rounds"][k]
        nodes, path = r["nodes"], r["path"]
        pos, order = {0: (x0, y0, 0.0)}, {0: 0.0}
        for d in range(1, 1 + max(n["depth"] for n in nodes)):
            level = sorted((i for i, n in enumerate(nodes) if n["depth"] == d),
                           key=lambda i: (order[nodes[i]["parent"]], -nodes[i]["q"]))
            for j, i in enumerate(level):
                order[i] = j
                # Depth alternates a little from sibling to sibling, so the tree reads as a volume.
                pos[i] = (x0 + d, y0 + ((len(level) - 1) / 2 - j) * (1.0 if d > 1 else 1.25), 0.7 * (-1) ** j)
        last = pos[path[-1]]
        own = (last[0] + 1, last[1], 0.0)                              # the target's token continues the path
        children = {i: [c for c, n in enumerate(nodes) if n["parent"] == i] for i in range(len(nodes))}
        pruned = {}
        for i, n in enumerate(nodes):                                  # likely tokens the width budget left out
            if children[i]:
                have = {nodes[c]["text"] for c in children[i]}
                ranked = sorted((t for t in n["next"] if t["q"] is not None), key=lambda t: -t["q"])[:3]
                pruned[i] = [t for t in ranked if t["text"] not in have]
        cut = set()                                                    # subtrees the walk never entered
        for i, n in enumerate(nodes):
            if i and i not in path and n["parent"] != path[-1]:
                cut.add(i)
        rounds.append(dict(nodes=nodes, path=path, bonus=r["bonus"], pos=pos, own=own, children=children,
                           pruned=pruned, cut=cut, kept=len(path) - 1, missed=bool(children[path[-1]])))
        x0, y0 = own[0], own[1]
    start, t = [], 0.0
    for r in rounds:
        start.append(t)
        r["walk"] = STEP * (r["kept"] + 1)
        t += GROW + SWEEP + r["walk"] + SETTLE
    return rounds, start, t - SETTLE + HOLD


class Camera:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __call__(self, p):
        """A point of the stream (token position, across, depth) on the page, and the scale it is drawn at."""
        dx, dy, z = p[0] - self.x, p[1] - self.y, p[2]
        k = 11.0 / (11.0 - 0.32 * dx + 0.5 * z)                        # later tokens are nearer the eye
        return W * ANCHOR[0] + dx * SPACING * k, H * ANCHOR[1] - (dy - 0.10 * z) * RISE * k, k


def curve(cam, a, b, upto=1.0):
    """A branch from a node to its child: it leaves along the stream and bends across to the child."""
    pts = []
    for s in np.linspace(0, upto, max(2, int(14 * upto) + 1)):
        e = smooth(s)
        pts.append(cam((a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * e, a[2] + (b[2] - a[2]) * e))[:2])
    return np.array(pts)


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
    g = np.exp(-(np.hypot(xx - 0.36, (yy - ANCHOR[1]) * 1.8) / 0.4) ** 2)[..., None]
    far = np.clip(1.25 - np.hypot(xx - 0.5, (yy - 0.5) * 1.1) * 1.3, 0, 1)[..., None]
    img = np.array(NIGHT) + (np.array(DEEP) - NIGHT) * far + (np.array(HORIZON) - DEEP) * g * 0.8
    img += np.random.default_rng(0).normal(0, 0.9, img.shape[:2] + (1,))      # grain, so gradients don't band
    return np.clip(img, 0, 255).astype(np.uint8)


def box(y, h, title, formula, value, a, color, leader=None):
    """A formula in its place in the column. Lit while it acts, with a line to what it acts on; dim after."""
    if a <= 0.01:
        return
    sx.rect(BOX_X, y, BOX_W, h, radius=5, fill=color, stroke=None, opacity=6 * a)
    sx.rect(BOX_X, y, BOX_W, h, radius=5, fill=None, stroke=color, width=0.7, opacity=85 * a)
    sx.tex(rf"\textit{{{title}}}", BOX_X + 9, y + 11.5, 6.0, fade(SOFT, a))
    sx.tex(formula, BOX_X + 9, y + h - 10.5, 7.6, fade(INK, a))
    if value:
        sx.tex(value, BOX_X + BOX_W - 9, y + h - 10.5, 9.4, fade(color, a), anchor="right")
    if leader is not None and a > 0.55:
        lit(np.array([leader, (BOX_X, y + h / 2)]), color, 0.5, (a - 0.55) / 0.45 * 0.8, halo=False)
        sx.circle(leader[0], leader[1], 2.2, fill=None, stroke=color, width=0.7, opacity=100 * (a - 0.55) / 0.45)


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

        # The eye rests on the round's root and moves on while the round settles.
        def rest(k):
            p = rounds[k]["pos"][0]
            return p[0], p[1]
        u_now = t - start[now]
        cur = rounds[now]
        leave = smooth((u_now - GROW - SWEEP - cur["walk"]) / SETTLE)
        a_, b_ = rest(now), (rest(now + 1) if now + 1 < len(rounds) else rest(now))
        cam = Camera(a_[0] + (b_[0] - a_[0]) * leave, a_[1] + (b_[1] - a_[1]) * leave)

        sx.image(night, 0, 0, W, H, smooth=True)
        active = {"alpha": None, "keep": None, "own": None}

        for k in range(now + 1):
            r, u = rounds[k], (t - start[k] if k == now else 1e9)
            nodes, path, pos = r["nodes"], r["path"], r["pos"]
            old = 0.6 if k < now else 1.0                              # earlier rounds stay, quieter
            last = k == len(rounds) - 1
            stay = 1.0 if last else 1.0 - smooth((u - GROW - SWEEP - r["walk"]) / (SETTLE * 0.7))
            swept = (u - GROW) / SWEEP * 3.2                           # how deep the target's pass has reached
            step = (u - GROW - SWEEP) / STEP                           # which verdict the walk is at
            for i, n in enumerate(nodes):
                if i == 0:
                    continue
                d, par = n["depth"], n["parent"]
                grown = smooth((u - (d - 1) * GROW / 3.4) / (GROW / 3.4 * 0.85))
                if grown <= 0 or (i not in path and stay <= 0.01):
                    continue
                on = i in path and step >= path.index(i) - 0.35
                wrong = par == path[-1] and step >= r["kept"] + 0.3
                gone = (i in r["cut"] and step >= 0.3) or wrong
                c = curve(cam, pos[par], pos[i], grown)
                px, py, kk = cam(pos[i])
                width = (0.45 + 3.3 * n["q"]) * kk                     # the draft's probability of this token
                if on:
                    lit(c, KEPT_GLOW, width + 1.2, 0.55 * old * breath)
                    lit(c, KEPT, max(width * 0.55, 0.8), old * breath, halo=False)
                elif gone:
                    sx.poly(c, stroke=WRONG if wrong else DRAFT, width=max(width * 0.7, 0.4), dash=[2.2, 2.2],
                            opacity=(46 if wrong else 26) * old * breath * stay, fill=None)
                else:
                    lit(c, DRAFT, width, (0.55 + 0.45 * n["q"]) * old * breath)
                # The token, and under it what the draft and the target each gave it.
                a = grown * old * breath * (1.0 if on else 0.42 * stay if gone else 0.9)
                sx.text(show(n["text"]), px + 3.5 * kk, py - 3.2 * kk, 5.7 * kk, fade(KEPT if on else INK, a),
                        font="JetBrains Mono")
                if swept >= d - 0.4:
                    b = smooth((swept - d + 0.4) / 0.5) * a
                    x0, y0, full = px + 3.5 * kk, py + 2.6 * kk, 17.0 * kk
                    sx.rect(x0, y0, max(full * n["q"], 0.3), 1.5 * kk, fill=fade(DRAFT, b), stroke=None)
                    sx.rect(x0, y0 + 2.1 * kk, max(full * n["p"], 0.3), 1.5 * kk, fill=fade(TARGET, b), stroke=None)
                    if step >= d - 1.0 and par in path:                # the overlap, once this level is judged
                        sx.rect(x0, y0, max(full * min(n["p"], n["q"]), 0.3), 3.6 * kk, fill=fade(KEPT, b),
                                stroke=None)
            # Likely tokens the width budget left out: they start, and are withdrawn before the next level.
            for i, left in r["pruned"].items():
                d = nodes[i]["depth"] + 1
                v = (u - (d - 1) * GROW / 3.4) / (GROW / 3.4)
                if not 0 < v < 1.25 or k < now:
                    continue
                for j, tk in enumerate(left):
                    tip = (pos[i][0] + 0.42, pos[i][1] + (-1) ** j * (0.55 + 0.2 * j) - 0.2, pos[i][2])
                    c = curve(cam, pos[i], tip, smooth(v / 0.5))
                    sx.poly(c, stroke=DRAFT, width=0.45 + 3.3 * tk["q"], dash=[1.6, 1.8], fill=None,
                            opacity=60 * smooth((1.25 - v) / 0.4) * breath)
            # The root, and the target's own token once the walk has stopped.
            px, py, kk = cam(pos[0])
            sx.circle(px, py, 2.0 * kk, fill=fade(KEPT, old * breath), stroke=None)
            if k == 0:
                sx.text(show(nodes[0]["text"]), px - 4, py - 4.5, 5.7, fade(INK, 0.8 * breath), anchor="right",
                        font="JetBrains Mono")
            if step >= r["kept"] + 0.45:
                g = smooth((step - r["kept"] - 0.45) / 0.3)
                c = curve(cam, pos[path[-1]], r["own"], g)
                lit(c, KEPT_GLOW, 2.4, 0.55 * old * breath)
                lit(c, KEPT, 1.0, old * breath, halo=False)
                ox, oy, ok = cam(r["own"])
                if g >= 1:
                    sx.circle(ox, oy, 4.6 * ok, fill=TARGET, stroke=None, opacity=20 * old * breath)
                    sx.circle(ox, oy, 2.1 * ok, fill=fade(TARGET, old * breath), stroke=None)
                    sx.text(show(r["bonus"]), ox, oy - 7.5 * ok, 5.7 * ok, fade(TARGET, old * breath),
                            font="JetBrains Mono", anchor="center")
                    sx.tex(rf"$\tau = {r['kept'] + 1}$", ox, oy + 13 * ok, 6.4 * ok,
                           fade(KEPT, old * breath), anchor="center")
            if k == now:                                               # how deep each level of guesses is
                for d in range(1, 4):
                    g = smooth((u - (d - 1) * GROW / 3.4) / (GROW / 3.4)) * stay * breath
                    dx_ = cam((pos[0][0] + d, pos[0][1], 0.0))[0]
                    sx.tex(rf"\textit{{depth}} ${d}$", dx_, H - 44, 5.4, fade(SOFT, 0.7 * g), anchor="center")
            # The one pass: a ring through every branch at once.
            if k == now and GROW - 0.1 < u < GROW + SWEEP + 0.15:
                s = min(max((u - GROW) / SWEEP, 0.0), 1.0)
                at = (pos[0][0] + 3.1 * s, pos[0][1], 0.0)
                ring = np.array([cam((at[0], at[1] + 2.6 * math.cos(w), 2.6 * math.sin(w)))[:2]
                                 for w in np.linspace(0, 2 * math.pi, 49)])
                a = smooth((u - GROW + 0.1) / 0.2) * smooth((GROW + SWEEP + 0.15 - u) / 0.25) * breath
                sx.poly(ring, closed=True, fill=TARGET, stroke=None, opacity=4 * a)
                lit(ring, TARGET, 0.9, a)
                top = ring[np.argmin(ring[:, 1])]
                sx.tex(r"\textit{one pass of the target scores every branch}", top[0], top[1] - 5, 6.2,
                       fade(TARGET, a), anchor="center")
            # Which formula is acting, and on what.
            if k == now and 0 <= step < r["kept"] + 1:
                j, f = int(step), step - int(step)
                node = path[j]
                here = cam(pos[node])[:2]
                if nodes[node]["alpha"] is not None:                   # a leaf has no guesses to compare
                    active["alpha"] = (nodes[node]["alpha"], here, smooth(f / 0.2))
                if j < r["kept"] and f > 0.35:
                    nxt = nodes[path[j + 1]]
                    mid = cam(tuple((a + b) / 2 for a, b in zip(pos[node], pos[path[j + 1]])))[:2]
                    active["keep"] = (min(1.0, nxt["p"] / nxt["q"]), mid, smooth((f - 0.35) / 0.2))
            if k == now and r["kept"] + 0.35 < step < r["kept"] + 1.9:   # the target's token: lit until the round ends
                g = smooth((step - r["kept"] - 0.35) / 0.2) * smooth((r["kept"] + 1.9 - step) / 0.3)
                active["own"] = (r["missed"], cam(r["own"])[:2], g)

        # The formulas, each where it acts while it acts, and resting in the column after.
        seen = t - (start[0] + GROW + SWEEP)                           # they appear with the first verdict
        end = smooth((t - (start[-1] + GROW + SWEEP + rounds[-1]["walk"])) / 0.5) * breath
        rest_a = (0.5 + 0.42 * end) * smooth(seen / 0.4) * breath          # all of them stand in the finished poster
        al = active["alpha"]
        box(74, 44, "overlap of draft and target at this node",
            r"$\alpha=\sum_x \min\{p(x),q(x)\}=1-\mathrm{TV}(p,q)$",
            rf"${al[0]:.2f}$" if al else "", max(rest_a, (al[2] if al else 0) * breath),
            KEPT_GLOW, al[1] if al else None)
        kp = active["keep"]
        box(126, 44, "a guess the target agrees with is kept",
            r"$x\sim q:\ \text{keep w.p.}\ \min\!\big(1,\tfrac{p(x)}{q(x)}\big)$",
            rf"${kp[0]:.2f}$" if kp else "", max(rest_a, (kp[2] if kp else 0) * breath), DRAFT,
            kp[1] if kp else None)
        ow = active["own"]
        missed = ow[0] if ow else True
        box(178, 44,
            "otherwise the target writes the token itself" if missed else "no guess left: the target adds a token",
            r"$y\sim (p-q)_+\,/\,\lVert (p-q)_+\rVert_1$" if missed else r"$y\sim p(\,\cdot\mid h)$",
            "", max(rest_a, (ow[2] if ow else 0) * breath), TARGET, ow[1] if ow else None)
        box(230, 58, "tokens per pass: the simple model, and these rounds",
            rf"$\mathbb{{E}}[\tau]=\dfrac{{1-\alpha^{{\gamma+1}}}}{{1-\alpha}}={predicted:.1f}$",
            rf"$\bar\tau={measured:.1f}$", end, KEPT)
        if end > 0:
            sx.tex(rf"$\bar\alpha={alpha_bar:.2f},\ \gamma={gamma}$; greedy rounds: a kept guess is the target's argmax",
                   BOX_X + BOX_W, 300, 5.2, fade(SOFT, end * 0.9), anchor="right")

        # The poster's type, and how to read the marks.
        sx.tex(r"\textbf{Slipstream}", 30, 50, 27, fade(INK, 1))
        sx.tex(r"\textit{guess ahead, check once, keep what the model agrees with}", 31, 66, 7.8, fade(SOFT, 1))
        y = H - 22
        sx.line(31, y - 2, 47, y - 2, stroke=DRAFT, width=3.2, cap="round")
        sx.line(51, y - 2, 63, y - 2, stroke=DRAFT, width=0.7, cap="round")
        x = 68 + sx.tex(r"branch width $=q$, the draft's probability of the token", 68, y, 5.6, SOFT) + 14
        sx.rect(x, y - 5.2, 12, 1.6, fill=DRAFT, stroke=None)
        sx.rect(x, y - 2.6, 9, 1.6, fill=TARGET, stroke=None)
        x = x + 16 + sx.tex(r"$q$ and $p$ of the token; bright: $\min(p,q)$", x + 16, y, 5.6, SOFT) + 14
        sx.line(x, y - 2, x + 12, y - 2, stroke=DRAFT, width=0.8, dash=[1.6, 1.8])
        sx.tex(r"likely, but past the width of 4", x + 16, y, 5.6, SOFT)

    return sx.Anim("slipstream-hero", W, H, scene, duration=total, fps=20, loop=True), scene, 1 - 1.0 / total


def still(at, out):
    """One frame as a PNG at twice the page size."""
    _, scene, standing = poster()
    at = standing if at is None else at
    with tempfile.TemporaryDirectory() as tmp:
        sx.OUT = tmp
        sx.single("slipstream-hero", W, H, lambda: scene(at))
        subprocess.run(["pdftoppm", "-r", "144", "-png", "-singlefile", os.path.join(tmp, "slipstream-hero.pdf"),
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
            a.mp4(scale=2.0, bg="#05061E", workers=6)
            a.webp(scale=1.5, workers=6)          # 1200 px wide, to stay small enough for the README
            for ext in ("mp4", "webp"):
                src = os.path.join(tmp, f"slipstream-hero.{ext}")
                subprocess.run(["cp", src, os.path.join(HERE, f"hero.{ext}")], check=True)
                print(f"wrote docs/figures/hero.{ext} ({os.path.getsize(src) / 1e6:.2f} MB)")
        still(at, os.path.join(HERE, "hero.png"))

"""Write demo/fixture-math.json: a hand-written reply that exercises the page's math, rules and tables.

    python -m demo.make_math_fixture

Nothing here comes from a model. The text is written below, cut into word-sized pieces, and every piece is
marked as a kept guess or not by a fixed pattern, so the page has something to tint. Open it with
/?demo=1&fixture=math (add &tint=1 to see the marking).
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent

QUESTION = "Why does the geometric series converge, and what is the Basel sum?"

REPLY = r"""For $ |x| < 1 $ the partial sums of the geometric series have a closed form. Multiply $ S_n = 1 + x + \dots + x^n $ by $ 1 - x $ and everything but the two ends cancels:

$$
S_n = \sum_{k=0}^{n} x^k = \frac{1 - x^{n+1}}{1 - x}
$$

Since $x^{n+1} \to 0$, the limit is \( \frac{1}{1-x} \). At $x = \tfrac12$ that is 2.

---

### The Basel sum

Euler's value for the sum of the inverse squares:

\[ \sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6} \approx 1.645 \]

| partial sum | value |
|---|---|
| $ n = 10 $ | 1.5498 |
| $ n = 100 $ | 1.6350 |

The sum converges slowly: after $n$ terms the error is about $ 1/n $.

A calculator that does this costs $100 new and $60 used. A formula with a missing brace, $ \frac{1}{ $, is shown as it was written.
"""

PASS_LENGTHS = [3, 1, 6, 2, 9, 1, 4]          # tokens written per pass, repeated; all but the last of a pass are kept guesses


def main():
    pieces, rounds, i = [], [], 0
    texts = re.findall(r"\s*\S+\s*$|\s*\S+", REPLY.rstrip("\n"))
    while len(pieces) < len(texts):
        count = min(PASS_LENGTHS[i % len(PASS_LENGTHS)], len(texts) - len(pieces))
        rounds.append({"first": len(pieces), "count": count})
        for j in range(count):
            pieces.append({"text": texts[len(pieces)], "drafted": j < count - 1})
        i += 1
    recorded = json.loads((HERE / "fixture.json").read_text())
    run = {"id": "head-tree", "label": "draft head, tree", "content": "".join(p["text"] for p in pieces), "pieces": pieces,
           "rounds": rounds, "state": "done",
           "stats": {"tokens": len(pieces), "passes": len(rounds), "tau": len(pieces) / len(rounds), "seconds": None,
                     "tokens_per_s": None, "stopped": False}}
    fixture = {"note": "Written by hand to exercise the renderer; not a model's output.",
               "model": recorded["model"], "title": "Geometric series", "settings": recorded["settings"],
               "messages": [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": run["content"], "runs": [run]}],
               "other_titles": []}
    (HERE / "fixture-math.json").write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"wrote demo/fixture-math.json: {len(pieces)} pieces in {len(rounds)} passes")


if __name__ == "__main__":
    main()

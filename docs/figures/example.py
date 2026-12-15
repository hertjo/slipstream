"""Record the first real rounds of tree drafting for the figures: docs/results/example_tree.json.

    uv run python docs/figures/example.py

Target Qwen3-0.6B, draft Qwen3-0.6B-Base, greedy verification. Children are the draft's top-k, so q at
temperature 1 holds the draft's own probabilities, which the figures print.
"""
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from slipstream import drafters, verify  # noqa: E402
from slipstream.drafters import DraftModel  # noqa: E402
from slipstream.model import Qwen3  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROMPT = "Explain why the sky is blue in two sentences."
ROUNDS, DEPTH, K, WIDTH = 16, 3, 3, 4
dev = "mps" if torch.backends.mps.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", token=False)
target = Qwen3.load("Qwen/Qwen3-0.6B", dtype=torch.float32, device=dev)
drafter = DraftModel(Qwen3.load("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, device=dev), DEPTH, K, WIDTH)

text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
ids = torch.tensor(tok(text).input_ids, device=dev)
cache = target.new_cache(1, 1024)
target(ids[None, :-1], cache)
cache.commit(len(ids) - 1)
drafter.start(ids)
root, generated, rounds = int(ids[-1]), [], []


def next_tokens(p, q, top=8):
    """The union of p's and q's top tokens, most likely first, each with both probabilities."""
    ids_ = set(p.topk(top).indices.tolist()) | (set(q.topk(top).indices.tolist()) if q is not None else set())
    rows = [{"text": tok.decode([j]), "p": round(float(p[j]), 4),
             "q": None if q is None else round(float(q[j]), 4)} for j in ids_]
    return sorted(rows, key=lambda r: -max(r["p"], r["q"] or 0))

# The builder keeps q only for sampled trees; the figures want it for top-k trees too, so note it as it passes.
seen, grow = {}, drafters.TreeBuilder.expand


def expand(self, logits, temperature, gen, next_row):
    for j, node in enumerate(self.frontier):
        seen[node] = torch.softmax(logits[j].float(), -1)
    grow(self, logits, temperature, gen, next_row)


drafters.TreeBuilder.expand = expand

with torch.no_grad():
    for _ in range(ROUNDS):
        seen.clear()
        tree, _ = drafter.propose(root, 1.0, None)
        q = torch.zeros(len(tree.parents), next(iter(seen.values())).shape[-1], device=dev)
        for node, row in seen.items():
            q[node] = row
        scored = target(tree.tokens[None], cache, tree.mask, tree.depth)
        p = torch.softmax(scored.logits[0].float(), -1)
        path, token = verify.tree_match(verify.next_token_probs(scored.logits[0], 0), tree)
        toks = tree.tokens.tolist()
        nodes = []
        for i, t in enumerate(toks):
            par = tree.parents[i]
            drafted = bool(q[i].sum() > 0)          # the draft ran at this node (leaves of the last level: no)
            nodes.append({
                "token": t, "text": tok.decode([t]), "parent": par, "depth": int(tree.depth[i]),
                "q": None if par < 0 else round(float(q[par, t]), 4),       # draft probability given the parent
                "p": None if par < 0 else round(float(p[par, t]), 4),       # target probability given the parent
                "argmax": tok.decode([int(p[i].argmax())]),                 # the token the target wants next
                # Both next-token distributions after this node at temperature 1: the overlap over the whole
                # vocabulary, and the top tokens of either, with both probabilities each.
                "alpha": round(float(torch.minimum(p[i], q[i]).sum()), 4) if drafted else None,
                "next": next_tokens(p[i], q[i] if drafted else None),
            })
        rounds.append({"context": tok.decode(generated), "nodes": nodes, "path": path,
                       "bonus": tok.decode([token]), "bonus_token": token})
        cache.gather([path])
        drafter.accept(path, tree, scored, token)
        generated += [toks[i] for i in path[1:]] + [token]
        root = token

out = {"prompt": PROMPT, "target": "Qwen3-0.6B", "draft": "Qwen3-0.6B-Base", "depth": DEPTH, "k": K,
       "width": WIDTH, "rounds": rounds, "text": tok.decode(generated)}
dst = os.path.join(ROOT, "docs", "results", "example_tree.json")
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print("wrote", os.path.relpath(dst, ROOT))
for r in rounds:
    print(len(r["nodes"]), "nodes, kept", [r["nodes"][i]["text"] for i in r["path"][1:]], "+", repr(r["bonus"]))
print(repr(out["text"]))

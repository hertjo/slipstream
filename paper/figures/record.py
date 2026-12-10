"""Record real next-token distributions of a target and a draft for the paper's small figures.

    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python paper/figures/record.py     # writes paper/figures/pq.json

Target Qwen3-0.6B, draft Qwen3-0.6B-Base, temperature 1, on the target's own greedy reply to one prompt. Keeps
two positions: one where the two partly agree (for the acceptance figure) and one where the target likes a
token the draft almost rules out (for the gradient figure).
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from slipstream.decode import generate  # noqa: E402
from slipstream.model import Qwen3  # noqa: E402

PROMPT = "Explain why the sky is blue in two sentences."


def main():
    from transformers import AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", token=False)
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    prompt = tok(text).input_ids
    target = Qwen3.load("Qwen/Qwen3-0.6B", dtype=torch.float32, device=dev)
    draft = Qwen3.load("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, device=dev)
    reply = generate(target, torch.tensor(prompt, device=dev), 48).tokens
    ids = torch.tensor([prompt + reply], device=dev)
    p = torch.softmax(target(ids, target.new_cache(1, 1024)).logits[0].float(), -1)
    q = torch.softmax(draft(ids, draft.new_cache(1, 1024)).logits[0].float(), -1)

    rows = []
    for pos in range(len(prompt) - 1, len(prompt) + len(reply) - 1):
        top = torch.topk(p[pos] + q[pos], 6).indices.tolist()
        rows.append({
            "context": tok.decode(reply[: pos - len(prompt) + 1]),     # the reply so far
            "alpha": float(torch.minimum(p[pos], q[pos]).sum()),
            "tokens": [tok.decode([i]) for i in top],
            "p": [float(p[pos, i]) for i in top],
            "q": [float(q[pos, i]) for i in top],
        })

    def readable(r):
        return all(t.strip().isalpha() for t in r["tokens"][:5])

    mixed = [r for r in rows if 0.45 <= r["alpha"] <= 0.8 and readable(r)]
    blind = [r for r in rows if readable(r) and any(a > 0.15 and b < 0.02 for a, b in zip(r["p"], r["q"]))]
    out = {"prompt": PROMPT, "reply": tok.decode(reply),
           "acceptance": mixed[0] if mixed else None, "gradient": blind[0] if blind else None,
           "candidates_acceptance": mixed[:6], "candidates_gradient": blind[:6]}
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "pq.json"), "w"), indent=1)
    print(out["reply"])
    for r in mixed[:6] + blind[:4]:
        print(round(r["alpha"], 2), repr(r["context"][-30:]), [(t, round(a, 2), round(b, 2))
                                                              for t, a, b in zip(r["tokens"], r["p"], r["q"])])


if __name__ == "__main__":
    main()

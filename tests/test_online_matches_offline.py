"""The online learner computes the offline training loss.

A stored request is supposed to be trained on exactly like an offline sequence. Here one sequence goes
through both code paths: the learner's `episode_loss`, and a reference built from `Head.unroll` and the
full-vocabulary divergence. With every probability stored (K = vocabulary) the two must agree.
"""
import json

import pytest
import torch

from conftest import PROMPTS
from slipstream.head import Head
from slipstream.train.offline import divergence
from slipstream.train.online import OnlineLearner

pytestmark = pytest.mark.slow
STEPS, DECAY = 3, 0.8


def test_episode_loss_is_the_offline_loss(small_fp32, tokenizer, dev, tmp_path):
    torch.manual_seed(0)
    head = Head(small_fp32).to(dev).float()
    head.start_from_target()
    with torch.no_grad():                               # away from the initialisation, so step outputs differ
        for p in head.parameters():
            p.add_(0.01 * torch.randn_like(p))
    prompt = tokenizer(PROMPTS[0]).input_ids
    response = tokenizer(" " + PROMPTS[2] + " " + PROMPTS[3]).input_ids
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"prompt": prompt, "response": response}) + "\n")

    vocab = small_fp32.cfg.vocab_size
    learner = OnlineLearner(head, "replay", replay_path=data, top_k=vocab, steps=STEPS, decay=DECAY,
                            positions=None, replay_pool=1)
    episode = learner.replay_episode()
    with torch.no_grad():
        online = learner.episode_loss(episode)

        ids = torch.tensor([prompt + response], device=dev)
        L = ids.shape[1] - 1                            # positions with features: one per token but the last
        out = small_fp32(ids[:, :-1], small_fp32.new_cache(1, L + 1))
        g = head.features([t.float() for t in out.taps], out.hidden.float())
        first_label = len(prompt) - 1                   # from this position on the next token is a response token
        total, weight = 0.0, 0.0
        for s in range(1, STEPS + 1):
            n = L - s                                   # anchors that still have a label s steps ahead
            feats = head.unroll(g[:, :n], ids[:, :n + s], s)[s - 1][0]
            rows = torch.arange(n, device=dev)
            rows = rows[rows + s >= first_label]
            step = divergence(out.logits[0, rows + s], head.logits(feats[rows]), "kl").mean()
            total, weight = total + DECAY ** (s - 1) * step, weight + DECAY ** (s - 1)
        offline = total / weight
    assert torch.allclose(online, offline, rtol=1e-3), (float(online), float(offline))

"""The per-round callback of the decode loop, on a tiny random model (no download, CPU)."""
import torch

from slipstream.decode import generate
from slipstream.drafters import DraftModel
from slipstream.model import Config, Qwen3


def tiny(seed: int) -> Qwen3:
    torch.manual_seed(seed)
    cfg = Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6, rope_theta=1e4,
                 tie_word_embeddings=False)
    return Qwen3(cfg).eval()


PROMPT = torch.tensor([3, 14, 15, 9, 26])


def test_rounds_add_up_to_the_output():
    target = tiny(0)
    seen, flags, rounds = [], [], []

    def on_round(r):
        assert len(r.tokens) == len(r.drafted) and r.tokens
        seen.extend(r.tokens)
        flags.extend(r.drafted)
        rounds.append(r)

    # The target drafts for itself, so every guess is right and rounds carry several tokens.
    # 32 tokens are eight full rounds of three guesses and one token from the target.
    drafter = DraftModel(target, depth=3, max_len=64)
    out = generate(target, PROMPT, 32, drafter=drafter, max_len=64, on_round=on_round)
    plain = generate(target, PROMPT, 32, max_len=64)
    assert seen == out.tokens == plain.tokens
    assert out.accepted == [4] * 8
    assert flags == [True, True, True, False] * 8
    # Each round carries its proposal: a chain of three guesses under the root, all of them kept.
    for r in rounds:
        assert r.tree.parents == [-1, 0, 1, 2] and r.path == [0, 1, 2, 3]
        assert r.tokens == r.tree.tokens[1:].tolist() + [r.token]
        assert r.tree.score[0] == 0 and all(a >= b for a, b in zip(r.tree.score, r.tree.score[1:]))
        assert r.seconds > 0


def test_a_wrong_guess_ends_the_round_at_the_node_before_it():
    """A different model drafts, so some guesses miss: the path stops, and the target's token is not a child."""
    target, rounds = tiny(0), []
    drafter = DraftModel(tiny(1), depth=3, k=2, width=3, max_len=64)
    out = generate(target, PROMPT, 24, drafter=drafter, max_len=64, on_round=rounds.append)
    assert out.tokens == generate(target, PROMPT, 24, max_len=64).tokens
    missed = 0
    for r in rounds:
        stop = r.path[-1]
        assert all(r.tree.parents[b] == a for a, b in zip(r.path, r.path[1:]))
        if r.tree.children[stop]:                          # the draft had guesses here, and all were wrong
            assert r.token not in [int(r.tree.tokens[c]) for c in r.tree.children[stop]]
            missed += 1
    assert missed > 0


def test_plain_rounds_are_single_target_tokens():
    rounds = []
    generate(tiny(0), PROMPT, 5, max_len=32, on_round=rounds.append)
    assert len(rounds) == 5 and all(len(r.tokens) == 1 and r.drafted == [False] for r in rounds)
    assert all(len(r.tree) == 1 and r.path == [0] and r.tree.score is None for r in rounds)


def test_the_app_can_trace_a_plain_round():
    """A plain round is a tree of the root alone, which has no depth tensor; the chat window still draws it."""
    from types import SimpleNamespace

    from demo.server import Engine

    rounds = []
    generate(tiny(0), PROMPT, 3, max_len=32, on_round=rounds.append)
    words = SimpleNamespace(decode=lambda ids: f"<{ids[0]}>")
    trace = Engine.trace(SimpleNamespace(tok=words), rounds[0], draft_passes=0)
    assert trace["nodes"] == [{"t": f"<{int(PROMPT[-1])}>", "p": -1, "d": 0}]
    assert trace["path"] == [0] and trace["kept"] == 0 and trace["written"] == 1


def test_returning_true_stops_generation():
    calls = []

    def on_round(r):
        calls.append(r.tokens)
        return len(calls) == 3

    out = generate(tiny(0), PROMPT, 50, max_len=64, on_round=on_round)
    assert len(calls) == 3 and len(out.tokens) == 3

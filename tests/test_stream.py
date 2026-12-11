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
    seen, flags = [], []

    def on_round(tokens, drafted):
        assert len(tokens) == len(drafted) and tokens
        seen.extend(tokens)
        flags.extend(drafted)

    # The target drafts for itself, so every guess is right and rounds carry several tokens.
    # 32 tokens are eight full rounds of three guesses and one token from the target.
    drafter = DraftModel(target, depth=3, max_len=64)
    out = generate(target, PROMPT, 32, drafter=drafter, max_len=64, on_round=on_round)
    plain = generate(target, PROMPT, 32, max_len=64)
    assert seen == out.tokens == plain.tokens
    assert out.accepted == [4] * 8
    assert flags == [True, True, True, False] * 8


def test_plain_rounds_are_single_target_tokens():
    rounds = []
    generate(tiny(0), PROMPT, 5, max_len=32, on_round=lambda tokens, drafted: rounds.append((tokens, drafted)))
    assert len(rounds) == 5 and all(len(t) == 1 and d == [False] for t, d in rounds)


def test_returning_true_stops_generation():
    calls = []

    def on_round(tokens, drafted):
        calls.append(tokens)
        return len(calls) == 3

    out = generate(tiny(0), PROMPT, 50, max_len=64, on_round=on_round)
    assert len(calls) == 3 and len(out.tokens) == 3

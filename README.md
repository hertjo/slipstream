<h1 align="center">Slipstream</h1>

<p align="center">
  <img src="docs/figures/hero.gif" width="860" alt="A draft tree is guessed, the target checks it in one pass, and the kept tokens join the sentence">
</p>

A big language model writes one token at a time, and for every token the GPU reads all of its
weights from memory. Most of the chip waits. So I wanted to know how much of that waiting you can
win back by guessing ahead, and I wrote the whole thing from scratch to find out: the model, the
cache, the guessing, the checking, and a small helper that learns to guess better while it serves.

## ▶ How it works

```text
 GUESS     A small helper (the draft head) looks at what the big model
           has already worked out and guesses the next few tokens.
           When it's unsure it keeps several guesses, so they form a tree.

 CHECK     The big model (the target) scores the whole tree in one pass.
           Checking thirty tokens costs about as much as writing one,
           because the pass is spent reading weights either way.

 KEEP      A rejection rule keeps the guesses the target agrees with
           and adds one token of its own. The text that comes out has
           exactly the distribution the target would have produced alone.
           A bad helper makes it slow, never wrong.

 LEARN     Every check computes what the target would have said at every
           guess. That is a free training label, so the helper keeps
           training on the traffic it actually sees.
```

<p align="center">
  <img src="docs/figures/method.png" width="820" alt="A draft tree, its attention mask, and the kept path">
</p>

## ▶ The question

A helper is trained once, on some fixed pile of text, and then real users show up. Train it on
chat, send it code or medical questions, and it guesses worse. The speedup fades even though the
big model hasn't changed at all.

Training the helper on live traffic isn't new
([Online Speculative Decoding](https://arxiv.org/abs/2310.07177) did it with a separate small
model). What I couldn't find measured, for the kind of head people use today:

- how fast it catches up when the traffic changes
- what it forgets about the traffic it left, and what replaying old data buys back
- what the learning costs on the same GPU that is busy serving

## ▶ Where it stands

This is a work in progress and I'd rather say so than round up.

```text
 DONE      Qwen3 written out by hand, loaded straight from the weights
 DONE      KV cache that never reallocates (a rejected guess costs nothing)
 DONE      chains, trees, both exact acceptance rules
 DONE      the draft head, its training, the benchmark harness
 RUNNING   heads for Qwen3-8B on an H100
 NEXT      the main speed table, ablations, speedup against batch size
 NEXT      the drift experiment: chat, then code, then medical
```

First numbers, on the small development pair (Qwen3-0.6B as the target, one L4, held-out chat,
greedy). They're here to show the machinery works. A 0.6B target is the worst case for this,
because the helper is barely cheaper than the model it helps.

| | tokens per target pass | speed against plain decoding |
|---|---|---|
| plain decoding | 1.00 | 1.00× |
| draft head, chain | 1.75 | 1.20× (1.11 to 1.32) |
| draft head, tree | 2.35 | 1.41× (1.30 to 1.54) |
| a separate draft model, tree | 4.74 | 0.74× (0.71 to 0.76) |

The last row is the interesting one. A second model of the target's own size guesses far better
and still loses, because every guess costs a full pass. The helper has to be cheap before it has
to be good. The brackets are 95% bootstrap intervals over prompts.

## ▶ How I know the output is right

Speed is easy to fake by being slightly wrong, so this part came first.

- The hand-written model matches the reference implementation to about 1e-4 in the logits, and its
  greedy text matches token for token on 20 prompts.
- With guessing switched on, greedy output is identical to plain decoding on every test prompt,
  for chains, trees and sampled trees.
- For sampling, a toy model with known probabilities goes through each acceptance rule 30,000
  times and a chi-squared test compares the result with the exact answer. The same test has to
  reject a rule I broke on purpose, and it does.

```sh
uv sync
uv run pytest
```

## ▶ The write-up

The maths is in [`paper/`](paper): why one token costs about as much as sixty, the proof that the
rule keeps the output exact, when guessing pays off, the two rules for trees, what to train the
helper on and why, and what learning online trades away. With small drawings next to the text.

## ▶ Try it

```sh
# guess with a small model, check with a bigger one (runs on a Mac)
uv run python -m slipstream.bench.run --target Qwen/Qwen3-1.7B \
    --draft-model Qwen/Qwen3-0.6B --domains chat --n 10 --out out.json

# train a head: data from the target itself, then the head
uv run python -m slipstream.train.data --target Qwen/Qwen3-0.6B --n 800 --out data/chat.jsonl
uv run python -m slipstream.train.offline --target Qwen/Qwen3-0.6B --data data/chat.jsonl --out runs/head
```

Nothing in the decode path comes from an inference library. `transformers` is the reference in
the tests and supplies the tokenizer.

## ▶ What's where

```text
 slipstream/model.py      Qwen3: RMSNorm, rotary, grouped-query attention, SwiGLU
 slipstream/cache.py      the KV cache: pending rows, commit, gather a tree path
 slipstream/tree.py       draft trees and their attention mask
 slipstream/verify.py     the acceptance rules
 slipstream/decode.py     one loop for plain, chain and tree decoding
 slipstream/head.py       the draft head
 slipstream/drafters.py   growing trees with a draft model or the head
 slipstream/train/        data from the target, head training
 slipstream/bench/        timing with warm-up and bootstrap intervals
 docs/plan.md             the experiments, in order
 docs/figures/            every figure, drawn from recorded runs
```

## ▶ Built on

```text
 SPECULATIVE SAMPLING      the accept / resample rule
 SPECINFER, MEDUSA         checking a tree of guesses in one pass
 EAGLE 1-3                 a head on the target's features, grown by confidence,
                           trained on its own predictions
 ONLINE SPECULATIVE        training the draft on served traffic
 DECODING
 QWEN3                     the models
```

Full references are in the write-up. The figures are drawn with [Splinx](https://github.com/hertjo/splinx).

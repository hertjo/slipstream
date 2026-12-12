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

 KEEP      The target keeps the guesses it agrees with and adds one token
           of its own. The text that comes out is exactly what the target
           would have written alone. A bad helper makes it slow, never wrong.

 LEARN     Every check computes what the target would have said at every
           guess. That is a free training label, so the helper keeps
           training on the traffic it actually sees.
```

<p align="center">
  <img src="docs/figures/method.png" width="820" alt="A draft tree, its attention mask, and the kept path">
</p>

## ▶ The question

A helper is trained once, on some fixed pile of text, and then real users show up. Train it on
chat, send it German, and it guesses worse. The speedup fades even though the big model hasn't
changed at all.

Training the helper on live traffic isn't new
([Online Speculative Decoding](https://arxiv.org/abs/2310.07177) did it with a separate small
model). What I couldn't find measured, for the kind of head people use today: how fast it catches
up, what it forgets while it does, and what the learning costs on the GPU that is busy serving.

## ▶ What I found so far

All of this is the small setup: Qwen3-0.6B as the big model, a head trained on 20,000 chat answers,
one L4. The Qwen3-8B runs are still training.

**The helper pays off, a second model doesn't.** Speed against plain decoding, held-out prompts:

| | chat | code |
|---|---|---|
| head, one guess per position | 1.11× | 1.11× |
| head, a tree of guesses | 1.43× | 1.41× |
| head, a tree, sampling at temperature 1 | 1.17× | 1.34× |

The tree keeps 2.3 tokens per pass of the big model. A separate draft model of the same size
guessed far better (4.7 tokens per pass) and was still slower than doing nothing (0.74×), because
every one of its guesses costs a full pass. The helper has to be cheap before it has to be good.

**Send it German and half of that is gone. Learning brings some back.** Tokens per pass over a
stream that is chat, then 600 German requests, then chat again:

| | German | chat afterwards |
|---|---|---|
| frozen head | 1.30 | 2.27 |
| learns from recent traffic | 1.52 | 2.07 |
| learns, and replays old data | 1.51 | 2.17 |

It takes 200 to 300 requests to get there. Learning from recent traffic alone forgets chat;
mixing a third of the old training data back in keeps most of it and costs almost nothing on
German. The updates take about a tenth of the decoding time. One seed so far.

<p align="center">
  <img src="docs/figures/drift.png" width="760" alt="Tokens per pass over 680 requests for a frozen head, a learning head and a learning head with replay">
</p>

**Where the engine stands.** Tokens per second for one request, plain decoding, same L4:

| big model | mine | transformers | vLLM |
|---|---|---|---|
| Qwen3-0.6B | 26.9 | 23.9 | 173 |
| Qwen3-1.7B | 25.7 | 22.9 | 68 |
| Qwen3-8B | 15.3 | 15.1 | 16.7 |

On small models vLLM runs circles around a Python loop. At 8B everyone is waiting for the same
15 GB of weights to come out of memory, and that is the size this is built for.

Every number is in [`docs/results/`](docs/results), and the bookkeeping behind "when does guessing
pay" is in [the write-up](paper/slipstream.pdf).

## ▶ How I know the output is right

Speed is easy to fake by being slightly wrong, so this part came first.

- The hand-written model matches the reference implementation to about 1e-4 in the logits, and its
  greedy text matches token for token on 20 prompts.
- With guessing switched on, greedy output is identical to plain decoding on every test prompt,
  for chains, trees and sampled trees. With the learner switched on, too.
- For sampling, a toy model with known probabilities goes through each acceptance rule 30,000
  times and a chi-squared test compares the result with the exact answer. The same test has to
  reject a rule I broke on purpose, and it does.

```sh
uv sync
uv run pytest          # 46 tests; they also pass on the GPU
```

## ▶ Watch it guess

There's a small chat window that runs on your machine. Ask something, switch on the comparison,
and open the trace: every pass of the big model with the whole tree the helper guessed, the path
that was kept, and the spot where it guessed wrong.

<p align="center">
  <img src="docs/readme/app.gif" width="860" alt="The chat window: the comparison and the kept-guess marks are switched on, a coding question is answered by plain decoding and by the helper side by side with identical text, then the trace is opened and stepped through pass by pass">
</p>

That's a real run, with only the waiting sped up. Plain decoding is on the left and the helper on
the right, the tinted words are the ones the helper wrote, and the trace shows every guess it made.
The same clip, sharper: [`app.mp4`](docs/readme/app.mp4).

```sh
uv run python -m demo.server --device mps --port 8756     # or cuda, or cpu
```

It needs a trained head in `runs/` (see below). `--no-model` plays a recorded conversation at
`/?demo=1&trace=1`.

## ▶ Try it

```sh
# guess with a small model, check with a bigger one
uv run python -m slipstream.bench.run --target Qwen/Qwen3-1.7B \
    --draft-model Qwen/Qwen3-0.6B --domains chat --n 10 --out out.json

# train a head: answers from the target itself, then the head
uv run python -m slipstream.train.data --target Qwen/Qwen3-0.6B --n 800 --out data/chat.jsonl
uv run python -m slipstream.train.offline --target Qwen/Qwen3-0.6B --data data/chat.jsonl --out runs/head

# let it learn on a stream that changes
uv run python -m slipstream.bench.drift --target Qwen/Qwen3-0.6B --head runs/head \
    --replay data/chat.jsonl --phases chat german chat --out drift.json
```

Nothing in the decode path comes from an inference library. `transformers` is the reference in
the tests and supplies the tokenizer; vLLM only writes training data.

## ▶ The write-up

The maths is in [`paper/slipstream.pdf`](paper/slipstream.pdf) (source in [`paper/`](paper)): why one token costs about as much as sixty, the proof that the
rule keeps the output exact, when guessing pays and what a round costs, the two rules for trees,
what to train the helper on and why, and what learning online trades away. With small drawings
next to the text.

## ▶ What's where

```text
 slipstream/model.py           Qwen3: RMSNorm, rotary, grouped-query attention, SwiGLU
 slipstream/cache.py           the KV cache: pending rows, commit, gather a tree path
 slipstream/tree.py            draft trees and their attention mask
 slipstream/verify.py          the acceptance rules
 slipstream/decode.py          one loop for plain, chain and tree decoding
 slipstream/head.py            the draft head
 slipstream/drafters.py        growing trees with a draft model or the head
 slipstream/train/offline.py   training a head on the target's own answers
 slipstream/train/online.py    the learner that trains it while it serves
 slipstream/bench/             speed, the drifting stream, timing with intervals
 demo/                         the chat window and its trace
 cloud/                        one job on a spot GPU, with a budget cap
 docs/plan.md                  the experiments, in order
 docs/preflight.md             what was checked before the long runs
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

## ▶ Licence

The code is MIT, see [LICENSE](LICENSE). What it loads or carries along:

```text
 QWEN3 WEIGHTS       Apache-2.0, downloaded from Hugging Face, not in this repo
 TEMML               MIT, in demo/vendor/, draws the maths in the chat window
 ULTRACHAT           MIT, the chat prompts
 HUMANEVAL, GSM8K    MIT, code and maths prompts
 MAGICODER OSS       MIT, code prompts for training
 MEDQA               CC BY 4.0, medical prompts (Jin et al., 2020)
 MT-BENCH            Apache-2.0, chat prompts
```

`demo/examples.json` holds a few prompts from the test splits of these sets so the chat window has
something to click on.

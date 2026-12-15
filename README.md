<h1 align="center">Slipstream</h1>

<p align="center">
  <img src="docs/figures/hero.webp" width="100%" alt="Three recorded rounds of tree drafting: the draft's guesses grow level by level with branch width set by their probability, the target scores every branch in one pass, the path it agrees with lights up, and the formula for each step appears beside the node it acts on">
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
  <img src="docs/figures/explainer.gif" width="860" alt="A draft tree is guessed, the target checks it in one pass, and the kept tokens join the sentence">
</p>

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

## ▶ What I found

The big model is Qwen3-8B, the helper has 277M parameters of its own and was trained on 20,000 chat
answers the big model wrote. Everything ran on one L4, a small 22 GB card.

**The helper pays off.** Speed against plain decoding (15 tokens a second), 40 held-out prompts each:

| | chat | code | math | medical |
|---|---|---|---|---|
| head, one guess per position | 1.05× | 1.20× | 1.23× | 1.05× |
| head, a tree of guesses | 1.27× | 1.46× | 1.52× | 1.22× |
| head, a tree, sampling at temperature 1 | 1.25× | 1.42× | 1.50× | 1.16× |
| a separate small model, a tree | 0.96× | 1.24× | 1.27× | 1.07× |

The tree keeps 2.3 to 2.8 tokens per pass of the big model, and the text is the big model's own.
The separate model (Qwen3-0.6B) keeps almost twice as many and still loses in every column, because
a round of its guesses costs 4.4 passes and a round of the head's costs 1.9. The helper has to be
cheap before it has to be good. It's also well short of 2×: for that the head would have to keep
3.7 tokens per pass, and its guesses get worse the further ahead it looks.

**How you train it decides everything.** A head that only ever saw the big model's real state,
and never practised on its own guesses, comes out at 0.93×. Slower than not guessing at all. Same
data, same size, same number of updates. And the loss I expected to help, training directly on
the quantity acceptance is made of, changed nothing.

**Send it German and half of what it kept is gone. Learning brings some back.** Tokens per pass
over a stream that is chat, then 400 German requests, then chat again, two seeds:

| | chat | German | chat afterwards |
|---|---|---|---|
| frozen head | 2.60, 2.63 | 1.30, 1.31 | 2.57, 2.57 |
| learns from recent traffic | 2.47, 2.48 | 1.60, 1.59 | 2.32, 2.35 |
| learns, and replays old data | 2.47, 2.49 | 1.58, 1.58 | 2.42, 2.44 |

<p align="center">
  <img src="docs/figures/drift.png" width="760" alt="Tokens per pass over 600 requests for a frozen head, a learning head and a learning head with replay: all three drop when the traffic turns German, and the two learning heads climb back part of the way">
</p>

Learning wins back a bit under a quarter of the loss, and it's still climbing after 400 requests.
It isn't free: the learning head is a little worse on chat it already knew, and it forgets some
more while it's away. Replaying a third of the old training data gets part of that back.

**On traffic that's merely narrower, it doesn't recover. It overtakes.** Chat, then code, then
medical questions, then chat (one seed):

| | chat | code | medical | chat |
|---|---|---|---|---|
| frozen head | 2.60 | 2.75 | 2.32 | 2.58 |
| learns from recent traffic | 2.47 | 3.03 | 2.57 | 2.38 |
| learns, and replays old data | 2.49 | 3.04 | 2.59 | 2.44 |

<p align="center">
  <img src="docs/figures/drift2.png" width="760" alt="Tokens per pass over chat, code, medical and chat: on code and medical the learning heads rise well above the frozen head">
</p>

A head trained on chat leaves guesses on the table for code and medicine, and the checks hand them
back within a few dozen requests.

**What the learning costs.** An update fits next to the 8B model, just: 20.7 of 22 GB. But the
updates take about a fifth of the decoding time, more than the better guesses save. On one card,
with the updates in between requests, the stream with learning takes 9 to 11% longer overall, and 29% on the second stream, whose requests are shorter. It
buys tokens per pass and loses wall time. It would pay with the updates off to the side or less
often, and I haven't measured that.

**Where the engine stands.** Tokens per second for one request, plain decoding, same L4:

| big model | mine | transformers | vLLM |
|---|---|---|---|
| Qwen3-0.6B | 26.9 | 23.9 | 173 |
| Qwen3-1.7B | 25.7 | 22.9 | 68 |
| Qwen3-8B | 15.3 | 15.1 | 16.7 |

On small models vLLM runs circles around a Python loop. At 8B everyone is waiting for the same
15 GB of weights to come out of memory, and that is the size this is built for. I ran everything
on a small pair first (Qwen3-0.6B): the same picture, 1.4× with a tree, and German needed 200 to
300 requests to come back there.

```text
 DONE      the engine, the head, online learning, the chat window with its trace
 DONE      Qwen3-8B on one L4: speed, the two training ablations, two drift streams
 NOT RUN   speed against batch size (the engine serves one request at a time)
 NOT RUN   a head without the three-layer fusion; a separate draft model that learns online
```

Every number is in [`docs/results/`](docs/results), the log of the runs is
[`docs/results/8b/RUNLOG.md`](docs/results/8b/RUNLOG.md), and the bookkeeping behind "when does
guessing pay" is in [the write-up](paper/slipstream.pdf).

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

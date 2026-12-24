# vgc_bot: a transformer bot for Pokémon VGC

A bot for VGC doubles in the current format, **Pokémon Champions VGC 2026 Reg M-D**
(`gen9championsvgc2026regmd`, Mega Evolution), built the way the strongest transformer
Pokémon bots of 2026 are built, Jaxcalibur above all: Pokémon and their moves as tokens in
a transformer, a win-probability value and an opponent-action head, behaviour cloning as
an optional warm start, then PPO self-play against a league. It trains on
[pikapro](https://github.com/spedr/pikapro-engine), Showdown's simulator ported to Rust
(MIT, no use restrictions), in-process and over as many cores as there are; it plays on
Pokémon Showdown through [poke-env](https://github.com/hsahovic/poke-env); it runs on a
GPU (or a CPU for small runs).

- [What it is based on](#what-it-is-based-on)
- [How the bot works](#how-the-bot-works)
- [Results so far](#results-so-far)
- [Quick start](#quick-start)
- [Running on a GPU](#running-on-a-gpu)
- [Playing against people and bots](#playing-against-people-and-bots)
- [What to build next](#what-to-build-next)
- [Layout](#layout)

## What it is based on

The bots this design draws on (studied 2026-12-17):

| Bot | Format | Model and training | Reported strength |
|---|---|---|---|
| [Jaxcalibur](https://jaxcalibur.github.io/) | Gen 9 Random Battle (singles) | 8.5M non-causal transformer, pre-RMSNorm, separate MLP weights per token kind; tokens for the field, actives, each candidate move, both teams, the last 16 events and 24 damage-calc matchups; heads for the policy, p(win), the opponent's next action and the opponent's hidden set. Pure self-play PPO + GAE (reward 1/0, undiscounted), entropy + "zero-avoiding" KL-to-uniform; ~100M games in a week on one H100 using a battle engine rewritten in JAX that runs on the GPU. pUCT search at play time only (+100–150 Elo). Code and weights not released. | #1 on the Showdown ladder on and off in August 2026, peak 2557 Elo, GXE 95.3 |
| [Wisp Coach](https://wispcoach.com) | Champions VGC Reg M-D | An AI coach built on a VGC-playing AI: play it from Easy to Hard (open sheets, hidden spreads); replay analysis with your win chance after every decision, your costliest mistakes and what it would have played; a Lab to replay any position; team tests and a meta ranking made by the AI playing the most used teams against each other. Its model is not published. | n/a |
| [MewsTruck](https://github.com/pkmnbotguy/mewstruck-vgc) | Champions VGC Reg M-C / M-D | 17.4M entity-token transformer (16 layers, d=256); joint two-slot policy (38×38 with a low-rank interaction head), 90-option preview head, 128-bin HL-Gauss value; League PPO + expert iteration on a Rust simulator (180M+ games on one RTX 5090); light 1–2 ply search and a Bayesian belief over hidden sets at play time | #3 on the [vgc.bot](https://vgc.bot) Reg M-D ladder (1726) |
| [mikumiku37](https://github.com/rickyegl/vgc-miku-l4) (a replication) | Champions VGC Reg M-C | ~10M entity transformer, autoregressive two-slot head, preview head; league self-play PPO on [pikapro](https://github.com/spedr/pikapro-engine); belief sampling and Nash search at play time | #1 on the Showdown Reg M-C ladder |
| [openVGCengine](https://github.com/HibikiDev/openVGCengine) | Every VGC format | Rust port of Showdown, transformer trained by PPO against a league; slot 2 chooses knowing slot 1; one-turn search against a human-reply model trained on replays; a coach panel | n/a |
| [ps-ppo](https://github.com/Nebraskinator/ps-ppo) | Gen 9 Random Battle | Transformer over 15 tokens (actor, critic, field, 12 Pokémon) with an attention mask that keeps the board tokens apart from the heads; BC on a heuristic, then PPO self-play, no search | 1900+ |
| [pokemon-showdown-rl](https://github.com/GuraseesWasNotAvailable/pokemon-showdown-rl) | Gen 9 Random Battle | 14.5M transformer, 64 turns of history, imitation then PPO self-play with a league | peak 2466 |
| [Metamon](https://github.com/UT-Austin-RPL/metamon) | Singles OU, Gens 1–4 and 9 | Transformers up to 200M parameters, offline RL on human replays and self-play | #1 on the Gen 1 OU ladder |
| [VGC-Bench](https://github.com/cameronangliss/vgc-bench) | VGC Reg formats | Benchmark: BC on open-team-sheet replays, PSRO self-play, LLM and heuristic players; [battle logs](https://huggingface.co/datasets/cameronangliss/vgc-battle-logs) on Hugging Face | n/a |

### Jaxcalibur in detail

Jaxcalibur's [write-up](https://jaxcalibur.github.io/) is the clearest account of how a
transformer Pokémon bot reaches the top of a ladder. The parts that matter here:

- **Design like AlphaGo Zero.** A network predicts the best action and the win chance;
  self-play makes it better; search at play time adds a little on top. The author's view:
  most of the strength is the network (search adds 100–150 Elo), and smaller networks
  trained longer beat larger ones trained less.
- **Tokens.** 1 field, 2 active Pokémon, 5 candidate moves, 6 + 6 team tokens (unknown
  opponents masked), 16 recent events, and 24 matchup tokens with damage calcs that join
  half-way through the network. Each team token emits its "switch here" logit and each
  move token its "use" and "Tera + use" logits. Token kinds have their own MLP weights.
- **Training.** PPO + GAE, reward 1 for a win and 0 for a loss, no discount. Entropy bonus
  plus a zero-avoiding term (KL from the uniform policy) so situational moves such as
  Encore never fall to probability 0. Auxiliary losses: p(win) (the value), the
  opponent's item/ability/moves/Tera, and the opponent's next action, which "made the bot
  substantially stronger".
- **Engine.** Battles reimplemented in pure JAX, vmapped and jitted on the GPU; every step
  type is always computed and only the relevant result kept, so a whole batch has one
  shape. About 100M self-play games in a week on one H100. No search during training.
- **Search.** pUCT adapted to Pokémon: simultaneous moves (edges sampled from positive
  regret plus the prior, which tends to regret matching, a mixed Nash strategy);
  randomness re-rolled on every rollout with nodes stored by state hash (HP in 10
  buckets); 32 sampled "worlds" for the opponent's hidden information; the simulated
  opponent stops searching when we do something it could not foresee, so hidden
  information does not leak. Depth 4 (two turns), 20,480 rollouts in a few seconds on a GPU.

What this bot took from it: move tokens that emit their own logits, MLP weights per token
kind with pre-RMSNorm, the value as a win probability trained on 1/0 results, the
opponent-action head (labels read from the battle log), and the zero-avoiding term. Still
to take: event-history and damage-calc matchup tokens, hidden-set prediction (for closed
team sheets), a GPU or Rust simulator, and search.

Wisp's YouTube videos ("We Trained an AI to Play Pokémon Doubles" and later ones) report
11–170 million games per study, which also points to a fast custom engine.

What they agree on, and this bot copies:

1. **Pokémon as tokens.** A battle is a set of entities, and attention lets each Pokémon
   look at the others (a switch-in at the threat, a move at its target). Flattened MLPs
   plateau much lower (ps-ppo: about 1100 against 1900+).
2. **Coordinated slots.** In doubles the two actions depend on each other (Fake Out +
   Trick Room, Protect + Earthquake). MewsTruck measured 8.7 points lost when slots were
   chosen independently.
3. **Self-play against a league** (from a warm start, or from scratch as Jaxcalibur), so
   the policy does not overfit to its latest self.
4. **Auxiliary predictions** (win chance, the opponent's next action, hidden sets) shape
   what the network learns.
5. **A fast simulator** is what scales: the top bots play hundreds of millions of games on
   Rust or JAX engines, not on Showdown itself.

## How the bot works

**Input** (`vgcbot/encoder.py`). Our six Pokémon (in `battle.team` order), their six
(team preview order, merged with what is known), the four moves of each of our two
active Pokémon and the field.
Each Pokémon token has embeddings for species, item, ability and four moves, plus HP,
status, boosts, types, base stats, our real stats, 61 volatile effects, Protect counter
and Mega state. Each move adds power, accuracy, priority, type, category, target kind,
effect flags, STAB and how well it hits each foe in front. The field token has weather,
terrain, Trick Room, both sides' conditions (Tailwind with turns, screens, ...), turn and
Mega use. Only what a player can see goes in: hidden moves, items and abilities stay
"unknown" until revealed or shown on an open team sheet. Opponent Pokémon count as
brought, and for the HP balance, only once they have come onto the field.

Before a Mega Evolution the network also sees what it would become: the Mega form's stats,
types and ability on the token of whoever holds the matching stone (until that side has used
its Mega), and its moves' damage with the user or the target Mega Evolved (`forms` in
`vgcbot/model.py`, the last 12 numbers of `dmg_x`). Tera types go in the same way in
Scarlet/Violet, which `VGCBOT_GAME=sv` turns on for every command (default: `champions`;
`vgcbot/game.py`). There every stat may also have any hidden IV from 0 to 31. Its teams, from
[VGC-Bench](https://github.com/cameronangliss/vgc-bench) (MIT), are `data/teams_sv.packed`, made of `data/teams_sv_regf.packed`
and `data/teams_sv_regg.packed`; the Ruin abilities, Protosynthesis and Quark Drive are not in
the damage calculator. Z-Moves and
Dynamax have a place but no inputs. Older checkpoints load and play as before. Needs a
pikapro built from this version (`rust/vgcbot_belief.rs`).

**Model** (`vgcbot/model.py`, version 2). A pre-RMSNorm transformer (default 6 layers,
d=256, 8 heads, 9.6M parameters; `--model small` is 1.6M for CPU tests, `--model large`
is 8 layers and 12.2M) over 25 tokens: 4 query tokens (slot 1, slot 2, critic, preview),
12 Pokémon, 8 moves and the field. Attention is shared; each kind of token (query,
Pokémon, move, field) has its own feed-forward weights. Board tokens attend only to each
other; each query token reads the board.

- **Slot policy, 107 actions per slot** (poke-env's layout): pass, switch (a pointer over
  our six), and each move token scores its move for every target and gimmick, plus a term
  comparing it with the token of the Pokémon it would hit.
- **Joint choice.** Slot 2 is sampled after slot 1 with slot 1's action added to its
  query, and rules remove what Showdown refuses: both switching to the same Pokémon, both
  Mega Evolving, both passing when a replacement must come in.
- **Team preview.** A pointer network picks 4 of our 6 in order; the first two lead.
- **Value.** The critic token predicts the win probability (sigmoid, trained with
  cross-entropy), which is also what a coach would show after every decision.
- **Opponent action** (auxiliary). For each opposing active Pokémon: which of its four
  moves it uses, or whether it switches. Labels come from the battle log (each opposing
  slot's first action of the turn), so they exist against any opponent; with open team
  sheets about three quarters of the opponent's choices get a label.

**Batched inference** (`vgcbot/batcher.py`). Every live battle sends its decision to one
queue; the queue goes through the model in one forward pass (bf16 on a GPU, see
`vgcbot/amp.py`). With hundreds of battles at once, the GPU sees large batches.

**Battles** (`vgcbot/sim.py`, `vgcbot/workers.py`). Training and evaluation play on
pikapro 0.3.0 (`championsvgc` is Reg M-D), in the Python process, with no server. Each
side's client is a poke-env `DoubleBattle` that pikapro's `Feeder` keeps in sync from that
side's protocol lines and requests, as a websocket client is. So the encoder, the
opponent-action labels and the action layout are the ones used on Showdown, and a model
trained on pikapro plays on Showdown unchanged (the same checkpoint scores the same
against the heuristic on both; see the results). One round of every live battle goes
through the model in one forward pass. Per decision, Python costs about 1 ms (encoding
0.55 ms, poke-env reading the protocol, the order) and the engine a few percent of that,
so `train_ppo --workers N` splits the battles over N processes, each with a copy of the
learner and the league; the learner trains on all their episodes. `--engine showdown`
still trains on local Showdown servers.

**Training.**
1. `train_bc`: the heuristic teacher (poke-env's `SimpleHeuristicsPlayer`) plays itself
   on pikapro (about 50 games a second on one core); the policy learns its joint actions,
   the value head the win probability and the opponent head what the other side did.
2. `train_ppo`: PPO with the learner playing itself (both seats learn), frozen past
   snapshots (the league) and the heuristic bot. Reward: 1 for a win, 0 for a loss, plus
   potential-based shaping on the HP balance (`--shaping 0` for Jaxcalibur's pure
   result). GAE with γ=1, λ=0.95. Loss: clipped PPO, value cross-entropy, entropy bonus,
   zero-avoiding KL-from-uniform (`--za-coef`) and opponent-action cross-entropy
   (`--opp-coef`). Updates run on the GPU.
3. `evaluate`: win rate against a fixed opponent on 50 held-out teams, with a 95%
   interval, on pikapro or (`--engine showdown`) on local Showdown servers.

**Teams** (`data/teams_regmd.packed`). 300 Reg M-D teams, built from Showdown's own
Champions random-doubles sets (Species Clause, Item Clause, at most two Mega Stones) and
each checked with Showdown's validator for Reg M-D. They are plausible, not
tournament-tuned; real teams (pokepast.es, tournament data) should be mixed in.

## Results so far

Measured in a cloud session **without a GPU** (4 CPU cores), with the small models, so
these numbers show that the pipeline learns, not how strong it can get. Win rates are on
the 50 held-out teams, with 95% Wilson intervals; no game needed an illegal-move fallback.

Version 1 (17 tokens, tanh value, 1.0M parameters):

| Model | vs random | vs heuristic teacher | vs its BC start |
|---|---|---|---|
| Untrained | ~50% | n/a | n/a |
| BC on 600 teacher games, 3 epochs | 87.5% (200 games) | 27.5% (200 games) | n/a |
| BC on 4,000 teacher games, 8 epochs (joint accuracy 82%) | | 51.5% [46.6, 56.4] (400) | n/a |
| + PPO, 40 iterations of 256 battles | | **59.3%** [54.4, 64.0] (400) | **65.3%** [60.5, 69.8] (400) |

Version 1's PPO run still had the open-team-sheet bug fixed in version 2 (the HP-balance
shaping counted the wrong four opposing Pokémon).

Version 2 (25 tokens, win probability, opponent-action head, 1.6M parameters), BC on
4,000 teacher games (joint accuracy 83%), then PPO. "Showdown" columns are 400 games on
local Showdown servers, "pikapro" columns 1,000 games on pikapro:

| Model | vs heuristic, Showdown | vs heuristic, pikapro | head to head, pikapro |
|---|---|---|---|
| BC start | 54.0% [49.1, 58.8] | 54.2% [51.1, 57.3] | n/a |
| + PPO on Showdown, 40 iterations of 256 battles, zero-avoid weight 0.005 | 55.5% [50.6, 60.3] | 58.8% [55.7, 61.8] | 52.0% [47.1, 56.9] vs BC start (Showdown) |
| + PPO on pikapro, 50 iterations of 512 battles, zero-avoid 0.0005 | | 65.0% [62.0, 67.9] | |
| + PPO on pikapro, 100 iterations | | 69.6% [66.7, 72.4] | |
| + PPO on pikapro, **150 iterations** (30 minutes) | **67.5%** [62.8, 71.9] | **72.4%** [69.5, 75.1] | **65.6%** [62.6, 68.5] vs BC start, **68.3%** [65.4, 71.1] vs PPO on Showdown, 98.4% vs random |

- **pikapro and Showdown agree.** The same checkpoints score the same against the
  heuristic on both engines (54.0% and 54.2%, 55.5% and 58.8%, 67.5% and 72.4%: every
  pair of intervals overlaps), so what is learned on pikapro holds on Showdown.
- **The zero-avoiding term needs a small weight here.** At 0.005 (the first v2 run) it
  pushed the policy toward uniform (turn entropy 0.5 → 1.0 in 40 iterations) and PPO
  gained nothing over the BC start; at 0.0005 entropy stayed at 0.5–0.9 and PPO kept
  improving to the end of the run (`--za-coef`, default now 0.0005).
- No game in any of these evaluations, and none of the 76,800 training battles on pikapro,
  ended in an error, a rejected choice or an illegal-move fallback.
- Since these were measured, pikapro evaluations also seed Python's `random`, which
  poke-env's heuristic draws from, so the same `--seed` now gives the same games and the
  same result. Re-measured that way, the 150-iteration bot scores 71.8% [68.9, 74.5].

The **base model** (9.6M parameters, about Jaxcalibur's size) was trained by
`scripts/train_base.sh` in 2 hours on the same 4 CPU cores. BC used 8,000 teacher games on
pikapro (joint accuracy 79.5%). PPO used the same settings as the small model: 150
iterations of 512 battles, about 37 s each (10 s of battles, 27 s of updates). All
results below are 1,000 seeded games on pikapro:

| Model | vs heuristic | head to head |
|---|---|---|
| Base, BC start | 44.8% [41.7, 47.9] | n/a |
| + PPO, 50 iterations | 65.1% [62.1, 68.0] | n/a |
| + PPO, 150 iterations | **72.3%** [69.4, 75.0] | 77.1% [74.4, 79.6] vs its BC start; **50.3%** [47.2, 53.4] vs the small bot after 150 iterations; 98.8% vs random |

- **The bigger model is not stronger yet at this budget.** Both models reached the same
  strength after the same 76,800 training battles (72.3% and 71.8% against the heuristic,
  50.3% head to head). The base model started 10 points lower from BC and caught up.
  Whether it pulls ahead with more training is untested. More training per hour is what a
  GPU buys: on this CPU a base-model iteration took 3.1 times as long as a small-model one
  (37 s against 12 s).
- No battle ended in an error or a fallback. The engine rejected 26 choices, for example
  a move that turned out to be unavailable, which Showdown also reports. Each time the bot
  was asked again and chose again.

**Throughput** on 4 shared CPU cores, the 1.6M model, no GPU: PPO rollouts on pikapro with
3 worker processes play about 105 battles a second (512 battles in 5 s; one process: 256
in 8.5 s; Showdown servers: 256 in 14–16 s); the PPO update on the CPU (6–7 s an
iteration) is now the larger part, which a GPU takes over. Evaluation plays about 60
games a second in one process; the teacher about 50.

## Quick start

Needs Linux, macOS or Windows (WSL), git, Python 3.10+; Node.js 22.18+ for Showdown.

```bash
git clone https://github.com/wvanderharst/pokemon.git
cd pokemon
bash setup.sh                     # .venv with torch, poke-env, pikapro + Showdown at a pinned commit
source .venv/bin/activate
export SHOWDOWN_DIR=$PWD/pokemon-showdown
python -m pytest                  # unit tests + pikapro battles (+ Showdown battles if a server runs on 8000)

# 1. Behaviour cloning (the teacher plays itself on pikapro, then the model learns from it)
python -m vgcbot.train_bc --games 4000 --model small --epochs 8 --out runs/bc

# 2. PPO self-play from the BC model, with 3 rollout processes
python -m vgcbot.train_ppo --init runs/bc/bc.pt --workers 3 --battles-per-iter 512 --iters 150 --out runs/ppo

# 3. Evaluate on held-out teams: on pikapro, then on Showdown itself
python -m vgcbot.evaluate --ckpt runs/ppo/latest.pt --opponent heuristic --n 1000
python -m vgcbot.evaluate --ckpt runs/ppo/latest.pt --opponent ckpt:runs/bc/bc.pt --n 1000
python -m vgcbot.evaluate --ckpt runs/ppo/latest.pt --opponent heuristic --n 400 --engine showdown --ports 8000 8001
```

`bash scripts/train_small.sh` runs these three steps as in the results above (about 45
minutes on 4 CPU cores); `bash scripts/train_base.sh` does the same for the 9.6M base model
(about 2.5 hours on 4 CPU cores).

**Interrupted runs continue where they stopped.** With `--resume`, `train_ppo` continues
from the last finished iteration. It saves the model, the optimizer, the random states and
the league to `resume.pt` every iteration, and the result has exactly the weights of an
uninterrupted run. `train_bc --resume` reuses the games it collected and its finished
epochs. Both scripts pass `--resume` and skip finished steps, so after a crash, a reboot or
a closed terminal, run the same command again. Checkpoints are written to a temporary file
and renamed, so a kill during a save leaves the previous file intact. To keep a long run
alive when the terminal closes: `nohup bash scripts/train_base.sh > train.log 2>&1 &`.

With `--engine showdown` the scripts start the Showdown servers they need on the given
ports and stop them at the end (servers already running are left alone). `runs/` is
git-ignored.

## Running on a GPU

Everything picks the device itself (`--device auto`: CUDA, then Apple MPS, then CPU).
On a Linux machine with an NVIDIA GPU, `setup.sh` installs PyPI's torch, which is the CUDA
build; it prints the GPU it found at the end.

The learner's PPO updates run on the GPU. The battles run on the CPU, in pikapro, and
the Python around each decision is what limits them, so use the cores: `--workers` rollout
processes (about one per two cores), each playing `--concurrency` battles at once. The
workers run their copy of the network on the CPU by default; `--worker-device cuda`
puts it on the GPU too (each worker has its own CUDA context).

`--remote-inference` is the better use of a small GPU: the workers send every forward
pass of their games to the learner's process (idle while they play), which batches all
workers' requests together and runs them on its GPU, with one CUDA context. The workers
keep a CPU copy of the network only for search. The log row's `inference` gives the
passes, requests and rows served, and `mean_batch` becomes the GPU's batch size.

Searched and branched games run on the engine's own observation too (vgcbot.fast and
the Rust belief), and a worker plays all its games in one go, the hook picking the ones
it searches: in a 256-game test the rollout took 11-12 s instead of 22-23 s, with GPU
batches of 56 instead of 34.

`--overlap` lets the workers play the next iteration's battles while the learner trains
on this one's: the learner then waits for no battles, but they come from the weights one
update older. In a CPU-only test that roughly doubled PPO's KL (0.04 to 0.08-0.11) and
raised the clipped share (0.25 to 0.31-0.38), so it is off by default; `wait_s` and
`iter_s` in the log row show what it saves.

```bash
# e.g. a 16-core machine with one GPU
python -m vgcbot.train_bc --model base --games 40000 --epochs 10 --batch 1024 --out runs/bc
python -m vgcbot.train_ppo --init runs/bc/bc.pt --workers 8 --worker-device cuda \
    --battles-per-iter 4096 --concurrency 512 --max-batch 2048 --minibatch 4096 --iters 2000 --out runs/ppo
```

Watch `rollout_s`, `update_s`, `battles_per_s` and `mean_batch` in `runs/ppo/log.jsonl`.
Checkpoints are `runs/ppo/latest.pt` and `runs/ppo/iter_*.pt`.

### Older GPUs (GTX 10-series)

Current torch builds (CUDA 13) only have kernels for the RTX 20-series and T4 onwards
(sm_75+). A GTX 1050 Ti or 1080 Ti (Pascal, sm_61) shows up as a GPU but fails at the
first kernel. `--device auto` now detects this, prints what to install and uses the CPU;
`--device cuda` stops with the same message. torch 2.14 from the CUDA 12.6 index is the
last prebuilt torch for these cards: `TORCH_CUDA=cu126 bash setup.sh` installs it.
(PyPI's torch 2.14 is a CUDA 13 build, so it needs that index.) On torch 2.14.1 the tests
pass and the trained bot's seeded evaluation is identical (718 of 1,000), run on the CPU
here; the cu126 build on a Pascal card is untested. Pascal has no bf16, so `auto`
precision trains in fp32.

What a training step needs, measured on the CPU (FLOPs and the activations autograd keeps), per PPO minibatch of 1,024 turns:

| Model | Compute, forward + backward | Activations | Weights, gradients, AdamW |
|---|---|---|---|
| small (1.6M, the trained bot) | 83 GFLOP | 0.8 GiB | 0.02 GiB |
| base (9.6M, Jaxcalibur's size) | 559 GFLOP | 2.6 GiB (1.3 at minibatch 512) | 0.14 GiB |

A PPO iteration of 512 battles updates on about 12.5 such minibatches. The update times
for the two cards are estimates, at half their peak fp32 speed (2.1 and 11.3 TFLOPS):

| PPO update per iteration | 4 CPU cores (here) | GTX 1050 Ti | GTX 1080 Ti |
|---|---|---|---|
| small | 6.5–7 s (measured) | ~1 s | well under 1 s |
| base | ~26 s | ~7 s | ~1.5 s |

The battles themselves stay on the CPU cores: about 5 s per 512 battles with the small
model and 3 workers on 4 cores. So on a 1050 Ti machine, the small model's 150
iterations take about 15 minutes instead of 30, and the base model becomes practical.
On its 4 GB, train the base model with `--minibatch 512` and keep the rollout workers
on the CPU: each worker on the GPU needs its own CUDA context.

### Checked without a GPU

This project has not run on a real GPU yet. These checks run on a CPU (`tests/test_gpu.py`):

- **Fake CUDA.** The model, sampling, the joint-action mask and the losses run on
  FakeTensorMode `cuda` tensors. A fake tensor has a device, shape and dtype but no
  values, so any step that would make the GPU wait for the host (boolean indexing,
  `.item()`, `Categorical`'s argument checks) fails. Three such steps were found and
  replaced with elementwise code. Sampling now uses the Gumbel-max trick. PPO's logging
  reads all its numbers in one transfer per minibatch.
- **Training step on the meta device.** Backward, gradient clipping and an AdamW step.
  Autograd needs a real CUDA device, so this part of the check runs on the meta device.
- **bf16 for real, on the CPU.** `VGCBOT_AMP=bf16` turns on the GPU's mixed precision on
  any device. Rollout workers inherit the setting. Its first run found a crash that the
  first bf16 batch on a GPU would also have hit: the move logits came out of the heads in
  bf16 while the logit table was fp32, and `scatter` needs one dtype. This is fixed.
- **A real GPU**, when there is one: `pytest tests/test_gpu.py` runs a CPU-vs-GPU
  comparison and a bf16 training step on it.

The whole pipeline, run in bf16 on the CPU with the same data, seeds and battles as fp32:

| Step | fp32 | bf16 |
|---|---|---|
| Greedy decisions of the 150-iteration bot (4,178 stored turns) | | same joint action 99.4%; p(win) differs by 0.001 on average |
| Same bot vs heuristic, the same 1,000 battles | 71.8% [68.9, 74.5] | 74.4% [71.6, 77.0] |
| BC: 1,000 teacher games, small model, 4 epochs | loss 1.767, joint accuracy 51.3% | loss 1.768, joint accuracy 51.2% |
| PPO: 6 more iterations from that bot, learner and 3 rollout workers in bf16 | | 0 errors; entropy, KL and clip fraction in the fp32 run's range; 69.1% [66.2, 71.9] vs heuristic |

On these CPUs bf16 is not faster: a PPO update took 7.3–8.3 s, against 6.6–7.4 s in
fp32. Only a GPU makes bf16 pay.

The default, `VGCBOT_AMP=auto`, uses bf16 only on GPUs with native bf16 (NVIDIA Ampere
or newer: A100, H100, L4, RTX 30xx/40xx). Elsewhere it uses fp32: on the CPU, and on a
T4, Colab's and Kaggle's free GPU, which only emulates bf16. `VGCBOT_AMP=off` forces fp32.

None of this measures speed or memory on a GPU, or checks several CUDA processes
sharing one GPU (`--worker-device cuda`). A free Colab or Kaggle T4 would answer that:
`bash setup.sh`, `pytest tests/test_gpu.py`, then `scripts/train_small.sh`.

**The next ceiling is Python per decision** (about 1 ms: encoding and poke-env), not the
engine (pikapro plays about 20,000 Champions VGC battles a second per thread). Moving the
encoder into Rust (pikapro's `Encoder` trait, run on its worker threads by its `VecEnv`)
removes it; beyond that is Jaxcalibur's end state, the engine itself on the GPU.

## Playing against people and bots

### Play against it in your browser

```bash
git clone https://github.com/wvanderharst/pokemon.git && cd pokemon
TORCH_CUDA=cpu bash setup.sh   # once: the Python packages and Showdown (needs Node.js); drop TORCH_CUDA=cpu on an NVIDIA GPU
source .venv/bin/activate
python -m vgcbot.play          # the newest trained bot, checkpoints/base.pt
```

This starts a Showdown server on your machine, logs the bot in as `vgcbot` and prints
the steps:

1. Open http://localhost:8000. It forwards to https://localhost.psim.us, which is
   Showdown's own client connected to your server.
2. Pick any name.
3. In the Teambuilder, import a team for "[Gen 9 Champions] VGC 2026 Reg M-D".
   `data/teams_regmd.txt` has 300 of them.
4. Find the user `vgcbot` and challenge it.

The bot brings a random team from its pool each battle. It accepts challenges from anyone
until you press Ctrl+C. Options:

- `--ckpt runs/ppo/latest.pt` plays a bot you trained.
- `--sample` makes it less predictable.
- `--port` uses another port.

Running it on another computer, such as a GPU server, works the same way: open that
computer's address instead of localhost.

Two trained bots ship in `checkpoints/`:

- `base.pt` (19 MB), the default and the newest: the 9.6M-parameter bot.
- `small.pt` (6 MB): the 1.6M one, played with `--ckpt checkpoints/small.pt`.

Both have had 150 PPO iterations, win about 72% against the heuristic and are even
against each other. `base.pt` is stored in float16 (`python -m vgcbot.export`), which
changed 2 of 4,178 decisions.

### The analysis board: put in a position, see the best move

    python -m vgcbot.board --ckpt checkpoints/base.pt     # then open http://localhost:8100

As in chess: fill in both teams (paste them from Showdown, or a Showdown share, pokepast.es or pastebin.com link, or take a random tournament team), who is on
the field and on the bench, HP, status, stat stages, used items, Mega Evolution, each
Pokémon's last move, Encore, Disable and Perish Song's count, weather, terrain, Trick Room, Tailwind and screens. It shows the move
to play, the mix that keeps you from being read, your win chance against an opponent who
knows it, and the answers to fear. With nobody on the field it says which four to bring.

**Play it out:** choose the moves of both sides (or click a move in the advice to fill it in)
and the board becomes the position after the turn, with average luck: what has a chance of
50% or more happens, the rest does not, damage is the middle roll. Then ask for the best
move of either side, play on, or go a step back and try something else. Played-out
positions are the engine's own, so they do count hazards and Substitute; changing the
board by hand starts again from what the board shows.

**On your phone:** add `--home` and open the printed link on a phone on the same Wi-Fi. The link
has a secret code, kept in `board.code`; delete that file and restart for a new one.

**As a web page:** `web/board/` is the same board without Python. The engine and the network
(`web/engine/` and `rust/vgcbot_net.rs`, built by `web/build.sh`) run in the page as WebAssembly, on
a phone too. "Ask the network" shows its first idea at once, then searches as the secure search does
(`net.js`): our likeliest moves against every legal reply, spread over a few web workers, with a
progress bar. With nobody on the field it searches the leads. The simple heuristic is there as a
second opinion. Teams are built by searching Pokémon, items and moves (`build.js`; a new Pokémon gets
its most used tournament set), pasted as text, or drawn from the tournament teams. The builder's lists
come from `node scripts/export_builder.js ../vgc_deps/pokemon-showdown web/board/dex.json`. Write the network's file (17 MB, not in the repository) with
`python scripts/export_web_net.py <checkpoint> web/board/net.b64.txt`, then serve the folder with any
web server. The search looks one turn ahead; once a side has two or fewer Pokémon left it also
plays each outcome on to the end, 24 times with the heuristic, because the network says 94% where the
side ahead really wins 99%. Its weights are rounded to 8 bits, which moves win chances by about 0.1 to 0.2 points;
`tests/test_web_net.py` holds the page's network against PyTorch's.

`vgcbot/board.py` plays a short quiet history that ends in the position, because the
network reads the log of a battle. On positions from real games the board shows the network
the same Pokémon, items and possible moves (`tests/test_board.py`). Not on the board: hazards, a
move being charged, Substitute, Taunt, moves before the last turn,
and a Mega Evolved Pokémon that has just come back in. It is for studying, not for use
during a game against someone else.

### On a phone, free: GitHub Codespaces

A codespace is a computer at GitHub that you open in the browser, a phone's included.
Free GitHub accounts get 120 core hours a month, 60 hours on the 2-core machine this
uses; without a payment method on the account GitHub stops it at that limit instead of
billing (check github.com/settings/billing).

1. Open https://codespaces.new/wvanderharst/pokemon (on a phone, switch the browser to
   "Desktop site" if GitHub says it is not supported) and create the codespace.
2. The first start installs everything, about 5 minutes (`.devcontainer/`). Then the bot
   starts and the terminal prints `Play at: https://NAME-8000.app.github.dev`.
3. If it says so, make port 8000 public: Ports tab > right-click (long-press) port 8000 >
   Port Visibility > Public. Showdown's client cannot reach a private port.
4. Open that address and play as described above.

GitHub stops an idle codespace after 30 minutes; opening it again starts the bot again.
Delete it at https://github.com/codespaces when you are done. This setup has not been run
on GitHub yet.

The `space/` folder holds a Docker image of the same thing, for any Docker host. It was
written for a free Hugging Face Space, but since December 2026 Hugging Face asks for a PRO
subscription for Docker Spaces.

### On ladders

```bash
# vgc.bot, a rated ladder for VGC bots (register at https://vgc.bot/account first)
export ARENA_BOT_NAME="My Bot" ARENA_BOT_TOKEN=...   # never commit the token
python -m vgcbot.play --ckpt runs/ppo/latest.pt --server vgcbot \
    --format gen9championsvgc2026regmdots --team my_team.txt
```

On the public Showdown server, bots must use a registered bot account and are only
matched against players who opted in with `/allowbots`; a bot playing rated games on a
normal account breaks Showdown's rules. `--server showdown --accept-from NAME` only
accepts challenges from that user.

### Search at play time

`python -m vgcbot.search` plays the network with a lookahead: for each decision it tries
the policy's top joint actions against the opponent's likely replies, simulates two turns
ahead on forks of the pikapro battle, and scores the leaves with the value head. The
bot is the 9.6M meta-teams model after 250 PPO iterations; all games on pikapro.

| Matchup | Games | Score |
|---|---|---|
| Network alone vs heuristic | 400 | 76.0% [71.6, 79.9] |
| **Depth-2 search vs heuristic** | 400 | **83.5%** [79.6, 86.8] |
| Depth-2 search vs the same network alone | 600 | 68.8% |
| MCTS, 32 simulations, vs the network alone | 400 | 63.5% [58.7, 68.1] |

What the search changes (`h2_changes.json`, 1,683 slot decisions): it changed 467 of the
network's choices (62 only in target). It plays Protect far more often (12 → 64) and
switches more (16 → 37), and swaps spread moves for single-target ones (Hyper Voice →
Moonblast, Dazzling Gleam → Draining Kiss, Close Combat → Dire Claw). Follow Me and
Parting Shot barely change: what they set up pays off after more than two turns, which
only the value head sees. MCTS still reports search errors (352 in 400 games) and is
not yet better than the depth-2 lookahead.

### Search during training

`train_ppo --search-frac 0.25` (`SEARCH=0.25` for `scripts/train_scratch.sh`) also
searches while training, as expert iteration does (AlphaZero, and KataGo's idea of
searching only part of the moves to keep it cheap). In that share of the learner's games,
each turn decision is searched with chance `--search-p` (0.3), at most `--search-max` (4)
per game:

- the candidates are the policy's 3 most likely pairs (`--search-options`), pruned as
  Leela's search is, by the network's own policy;
- each is played from 2 copies of the battle (`--search-playouts`), so 2 sampled replies
  of the opponent's network, one turn ahead (`--search-horizon`), and scored there with
  the value head;
- the branch loss then moves the policy, among those pairs, towards the ones that did
  better (the same loss as branching, `--branch-coef`, `--branch-temp`).

The games themselves are played by the policy as before, so PPO stays on-policy and the
search only teaches. Only the searched games are played on poke-env battles (forking
needs them); the rest keep the engine's own observation. The log row's
`branch.search` gives the points, how often the search's best pair was not the
policy's first choice (`changed`) and by how much it did better (`gain`, in win
probability).

### Counted search

`vgcbot/counted.py` searches without sampling. In a turn, what changes the game is which
Pokémon faint; everything else either happens or not by choice. So each pairing of our
candidate and an opponent reply is played on a copy of the battle under a *fate*
(`Battle.set_fate`, added to pikapro by `rust/pikapro-py.patch`): the median damage
roll, no random critical hits, every move hits, and only certain (100%) secondary
effects. For every Pokémon that a move might or might not knock out, the damage
calculator counts the chance it faints, over damage rolls, the opponent's possible stats
and accuracy. The (at most 2) uncertain ones between 3% and 97% are branched: the copy
is played again with the engine told to knock them out or keep them at 1 HP, weighted by
that chance. Each outcome is scored by the value head, or with `--depth 2` searched
once more.

- one turn: our 4 likeliest pairs against the opponent's 8 likeliest (their own policy,
  seen from their side, with their stats drawn from what is still possible);
- play, depth 2: 6 pairs against 8, then 3 against 3 on the next turn:
  `python -m vgcbot.search --mode counted --depth 2 --candidates 6 --opponent-options 8 --candidates2 3 --opponent-options2 3`;
- training: `train_ppo --search-mode counted --search-start 300 --search-opponent-options 8`
  plays without search for the first 299 iterations, then scores the search points
  (`--search-frac`, 4 pairs with `--search-options 4`) this way instead of with playouts.
  The heuristic check then reports the network alone and with counted search.

`--robust` (`counted.Robust`; `vgcbot.play --search --search-style robust`) chooses as Xatu
(arXiv 2612.20094) does. The pairings, 6 against 6, form a matrix game. Regret matching+
solves the opponent's reply mix; a candidate scores half its average against that mix and half
its worst case over the plausible replies (at least 0.2 of the likeliest one's probability).
The network's own choice stays unless another scores 0.05 more, and options within 0.02 of
the one chosen are mixed. `--reply prior` uses the network's guess of the reply instead. Not
taken over: search at team preview, the opponent record and endgame rollouts.

With `--search-preview` it also searches team preview (`vgcbot/preview_search.py`): its 8
likeliest line-ups against the opponent's 8 likeliest, each pairing started in a copy of the
battle and scored at turn 1. Without search in the turns it won 56.2% ±4.0 of 600 games against
the same network without it; together with the turn search it has not been measured.

Where pikapro is built with it (`scripts/build_pikapro.sh`), everything the counted and the
preview search do between two calls of the network runs in Rust (`rust/vgcbot_search.rs`), on
as many threads as torch uses: copying the battle, playing the pairings, reading the log,
counting the knockout chances, writing the inputs. One searched turn (robust, 6 against 6) went
from 1.42 s to 0.24 s on one CPU core and takes 0.12 s on four; 85% of that is now the network.
The Python search stays as the reference: `tests/test_rust_search.py` holds the two to the same
options, copies and win chances. `VGC_PY_SEARCH=1` switches back to it.

`--search-punish 14` (off by default, only in play) looks for moves the network likes but a
reply it does not expect punishes (`vgcbot/punish.py`). For each of the four best moves it lets
the opponent know the move and tries every legal reply, one copy each with average damage.
Replies that cost at least 0.1 of win chance are checked again with two new guesses of the
hidden stats; half of what is left comes off the move's score. The number is the time in seconds
after which it starts on no further move. When a reply costs 0.2 or more and leaves at
most 0.3, the whole drop comes off and the network's favourite loses its head start; if all six
options are lost so, the next six are searched too. In the 18 of 640 positions where this check
changed the move, the new one won 37 ±11 points more against the punishing reply and 7 ±8
fewer against the network's normal play (40 games to the end each). Flagged replies played out to the end with real dice:
drops of 0.2 or more were real in 10 of 10 cases, those of 0.05 to 0.1 often not.

`--search-style secure` (`vgcbot/secure.py`) does not lean on the network's guess of the reply,
which a person has no reason to follow. The opponent is taken to know the bot's mix of moves
and may do anything legal; the bot draws from the mix whose worst answer costs it the least.

For training there is the same opponent (`vgcbot/abuser.py`, `train_ppo --abuse-frac 0.1`): it
reads how likely the learner is to play what this turn, and plays the best answer to that. It
needs no training of its own. The network of iteration 1455 won 12 of 48 games against it.
`--league-old 3` adds three past versions from the whole run to the opponents, next to the
latest ones, so that beating last hour's self is not enough.

After each turn, `vgcbot.play --search` posts in the battle chat what it considered
(`vgcbot/commentary.py`): its likeliest moves before the search, their scores after it, and
the replies it expected. It waits until the turn is over, so it gives nothing away.

Search when playing on Showdown (`vgcbot.play`) is not there yet: the bot has no engine
copy of a Showdown battle to search on.

### Observation in Rust

The network's seats no longer go through poke-env. `rust/vgcbot_obs.rs`, compiled into
pikapro's Python module (`scripts/build_pikapro.sh`, run by `setup.sh` when `cargo` is
there), builds the model's input straight from pikapro's player view:
`battle.vgc_obs(side, tables)` returns the same arrays as `encoder.encode_battle`, plus
what turning the network's action into a Showdown choice needs (`vgcbot/fast.py`). With
it, `sim.play` uses no poke-env battle for those seats; the heuristic and Showdown play
still use poke-env.

- **Speed:** 0.031 ms per observation against 0.59 ms (19 times faster). On the CPU,
  self-play is then limited by the network (90% of the time), not by Python.
- **Same input as poke-env, checked feature by feature** (`tests/test_fast.py`): 4,454
  positions of heuristic games and 2,964 of the trained bot (with Megas) give identical
  arrays. The only exception is Illusion, where poke-env merges Zoroark with the
  Pokémon it poses as (two games in 200) and the Rust view is the more accurate. The
  choices sent to the engine are the same in all 1,808 turns checked.
- Getting there meant reproducing what poke-env does, also where it's odd: Perish counts
  add up (perish 2 keeps perish 3), Protect and Follow Me last until the next `|turn|`,
  Helping Hand and Endure until the Pokémon leaves, a foe keeps the species its team sheet
  names (Greninja-Bond) and Aegislash its last forme's stats.

The opponent-stat belief and its damage calculator (`vgcbot/belief.py`,
`vgcbot/damage.py`) are in Rust too: `rust/vgcbot_belief.rs`, built into the same module.
It reads the engine's log without passing it through Python and computes `est_x` and
`dmg_x` itself. The Python tracker stays the reference and the fallback (Showdown play,
or `VGC_PY_BELIEF=1`).

- **Speed:** an observation with its belief features takes 0.77 ms against 3.1 ms (4
  times faster); in 64 network games the whole game loop took half the time.
- **Same as Python, exactly** (`tests/test_belief_fast.py`): over 2,188 decisions of
  128 games (tournament and meta teams), every feature, every ruled-out stat option and
  every piece of evidence is identical. Getting there fixed one thing in Python: our own
  stats were float32 there, which put a damage estimate one HP off now and then; both
  now compute in float64, where the formula is exact.
- Where poke-env or pikapro were wrong, they were fixed rather than copied:
  - `vgcbot/pokeenv_fixes.py`, loaded with the encoder: Mega Z and X/Y formes (poke-env
    turned Absol-Mega-Z back into Absol-Mega); Champions' move changes (62 moves:
    power, accuracy, PP, type, Milk Drink's ally target), exported from Showdown's
    Champions mod into `data/champions_moves.json`; Champions Mega abilities missing from
    poke-env's Pokédex (Heatran-Mega, the Tatsugiri Megas).
  - pikapro's view (`rust/pikapro-py.patch`): a foe's ability comes from its open team
    sheet rather than from a guess on its species; a Focus Sash used up earlier in the same
    move no longer hides an item stolen with Pickpocket. pikapro's own view checker passes
    400 of 400 battles with these changes.
- **Team pools:** 23% of the meta pool's Pokémon (2,792) and 67 tournament ones carried
  their Mega's ability on the base form (Charizard with Drought, Gengar with Shadow Tag).
  Showdown's validator allows it, but the game does not. Each now has one of its own
  abilities, the most used one (`teams.fix_team`, also applied by both team generators),
  and `tests/test_abilities.py` keeps it that way.
- **More fixes found by longer checks:** poke-env resets the Protect counter at every
  `|cant|` line, Queenly Majesty's too; a Ditto that faints while Transformed keeps its
  target's types (a Double Shock type change does not stay). Still open, in the Reg M-D
  pool only: Illusion and a few Castform and item cases in under 3% of positions. The
  meta and tournament pools used for training check clean.

### What a move does, spelled out

Before, a move token said only "changes stats: yes/no", "user switches: yes/no". The bot
had to learn from the move's name alone what Parting Shot or Follow Me does. In 20 games
each it gave Follow Me a 3% chance and Parting Shot 2% when they could be used, and its
team preview never brought Indeedee or Incineroar.

Each move token now also carries `encoder.move_extra` (86 numbers, in Rust too): the stat
stages it changes on the target and on the user, sure or by chance (Parting Shot: foe −1
Atk/−1 SpA; Close Combat: own −1 Def/SpD; Icy Wind: foe −1 Spe); the status and volatile
it starts (Follow Me, Helping Hand, Taunt, Encore, flinch at 20% for Rock Slide); the
weather, terrain, side condition or room; contact/sound/punch/... flags; groups for effects
Showdown writes in code (redirection, first-turn-only, Perish Song, turn order, swaps);
heal, drain and recoil. A checkpoint saved before loads with zero weights on these inputs
and plays exactly as it did (`model.upgrade_state_dict`, `tests/test_effects.py`).

Team preview gets its own zero-avoiding weight (`--za-preview-coef`); with `--za-adapt`
it rises while the bot brings fewer than 40% of its Pokémon that have a support move
(protections aside), and falls over 60%.

### Damage matchups and what the opponent's stats could be

The opponent's stat points and nature are hidden. The bot keeps track of what they
could still be and reads damage matchups from that, as players do with a damage
calculator:

* `vgcbot/damage.py` is a damage calculator (Showdown's formula: types and immunities,
  STAB, weather and terrain, screens, spread moves, crits, burn, the common items and
  abilities, boosts; the 16 random rolls).
* `vgcbot/belief.py` assumes nothing about which spreads people use. For each opponent
  Pokémon every legal option counts as possible (each stat 0-32 points, 66 in all, and
  a nature: about 210 million spreads), kept per stat as 33 point values × the nature's
  effect on it. Each hit it sees (the damage dealt, or taken: HP percentages on one
  side, exact HP on ours) is checked for every option of the stats it depends on, and
  each turn order (with Trick Room, Tailwind, Choice Scarf, paralysis and speed
  abilities in mind) for every Speed option. An option goes once two separate
  observations contradict it; the 66-point and one-nature rules then remove what no
  legal spread allows any more. Hits the calculator does not model (Helping Hand,
  Protosynthesis and Quark Drive, the Ruin abilities, Rage Fist and other moves whose
  power changes, multi-hit moves after their first hit) rule nothing out.
* Two inputs per decision come from it: `est_x`, each Pokémon's six stats (lowest
  possible, middle, highest possible; ours exact) on its token, and `dmg_x`, for each
  move of the Pokémon in front: the least and most share of HP it can take off each
  opponent in front (over everything still possible for both sides and the rolls) and
  the chance it knocks out. The network gets the ranges, not a guess, and learns how
  to play around them.
* Read from the same log: for every Pokémon on both sides, the last move it used since
  it came in (a flag on that move's token: a Choice item's lock, what Encore or
  Disable would hold), the turns it has tried to act asleep and the turns of toxic
  damage it has taken (on its token, next to the stats). Checked against the engine:
  the last move agrees every time, the toxic count is the engine's counter. Both are computed the same way from the engine's log and from
  poke-env's (`tests/test_fast.py` checks they agree).

Checked on 100 games on tournament teams with the true stats known: the real spread
stayed possible for 99.5% of the opponent's Pokémon (`tests/test_belief.py`), and when
a stat narrows, about a third of its options are gone.

Search no longer peeks either: every copy of a battle a search plays out (one-turn
search, branching, MCTS) first gives the opponent's Pokémon a spread and nature drawn
from what the searching side still thinks possible (pikapro's `Battle.respec`, added by
`rust/pikapro-py.patch`), keeping their HP fractions. It also guesses which of
the opponent's six they brought: each back Pokémon the searching side has not seen yet
is replaced by one drawn from the team sheet's unseen ones (`Battle.swap_member`,
`sim.guess_back`), so a copy can no longer switch in their real back line before it is
revealed. Moves, items and abilities stay as they are: they are on the open team sheet.

A checkpoint saved before these inputs loads with zero weights on them and plays as it
did. Computing them costs a few milliseconds a decision on one core.

## What to build next

In order of expected gain:

1. **No Python per decision.** The observation is in Rust now (above); next, pikapro's
   `VecEnv` worker threads running the battles too, so the model sees batches of thousands
   from one process, and the search and branching on the Rust path. The end state for GPU
   scale is Jaxcalibur's: the battle engine itself on the GPU.
2. **Human data.** Behaviour cloning on VGC-Bench's open-team-sheet replays (or freshly
   scraped Reg M-D replays) instead of the heuristic teacher, weighted by rating.
3. **Deeper search.** The depth-2 lookahead adds 7.5 points against the heuristic (above);
   Jaxcalibur's regret-matching pUCT, and training on the search's choices (as AlphaZero
   does), are next.
4. **Closed team sheets.** A belief over the opponent's hidden sets from usage stats or
   tournament teams, fed into the encoder (CTS is half of the vgc.bot ladders).
5. **Model upgrades that were measured elsewhere:** Jaxcalibur's event-history tokens
   (last 16 moves and switches) and damage-calc matchup tokens joining half-way; hidden
   set prediction (item, ability, moves) for closed team sheets; a low-rank joint-action
   term between the two slots; an HL-Gauss distributional value head.
6. **Real teams** from tournaments in the pool, with a held-out set for evaluation.
7. **Coach tools like Wisp's**, which only need what this bot already has: the value head
   gives a win chance after every decision of a replay, the policy gives "what the bot
   would have played", and the gap between the two values marks the costliest mistakes.
   Self-play between the most used teams gives a meta ranking and a team test.

## Layout

```
(repository root)
  setup.sh, requirements.txt
  data/teams_regmd.packed   300 validated Reg M-D teams (one packed team per line)
  data/teams_regmd.txt      the same, readable
  data/vocab.json           species, moves, items, abilities (Showdown + Champions)
  scripts/gen_teams.js      builds and validates a team pool for a format
  scripts/gen_vocab.js      writes the vocabularies
  scripts/train_small.sh    BC, PPO and evaluation on pikapro, as in the results
  scripts/train_base.sh     the same for the 9.6M base model (resumable, like train_small.sh)
  scripts/build_pikapro.sh  builds pikapro with the Rust observation and belief (rust/)
  data/champions_moves.json Champions' changes to moves, from Showdown's Champions mod
  checkpoints/base.pt       the trained 9.6M bot, stored in float16 (vgcbot/export.py); python -m vgcbot.play plays it
  checkpoints/small.pt      the trained 1.6M bot
  .devcontainer/            GitHub Codespaces: installs everything, starts the bot, prints the address
  space/                    Docker image that runs the bot (written for a Hugging Face Space)
  vgcbot/
    encoder.py   battle -> tokens + legal-action masks
    damage.py    damage calculator
    belief.py    opponent stat belief from the log; damage-matchup inputs
    actions.py   per-slot action space and joint rules
    model.py     the transformer and its heads
    policy.py    sampling and log-probs (play, PPO, BC)
    amp.py       mixed precision: bf16 on GPUs that have it, VGCBOT_AMP to force or turn off
    batcher.py   one GPU forward pass for many live battles
    player.py    poke-env players (neural, recording teacher)
    sim.py       battles in-process on pikapro, every decision of a round in one batch
    fast.py      the observation from pikapro's Rust side (rust/vgcbot_obs.rs), and choices from it
    pokeenv_fixes.py  corrections to poke-env (Mega formes, Champions moves and abilities)
    search.py    lookahead and MCTS at play time
    workers.py   rollout processes for PPO on pikapro
    arena.py     running many matchups on local Showdown servers
    train_bc.py, train_ppo.py, evaluate.py, play.py, export.py
    teams.py, servers.py, vocab.py
  engine/        a Rust engine of our own, started then put on hold for pikapro (data layer only)
  scripts/gen_engine_data.js   exports Showdown's Champions data for engine/
  tests/         action layout, model consistency, battle-log labels, pikapro battles, live Showdown battles,
                 resuming interrupted training, browser play (a scripted challenger),
                 GPU readiness (fake CUDA, bf16 on the CPU, a real GPU when there is one)
```

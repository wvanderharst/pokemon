# vgc_bot: a transformer bot for Pokémon VGC

A bot for VGC doubles in the current format, **Pokémon Champions VGC 2026 Reg M-D**
(`gen9championsvgc2026regmd`, Mega Evolution), built the way the strongest transformer
Pokémon bots of 2026 are built: Pokémon as tokens in a transformer, behaviour cloning as a
warm start, then PPO self-play against a league. It plays on Pokémon Showdown through
[poke-env](https://github.com/hsahovic/poke-env), trains on local Showdown servers, and
runs on a GPU (or a CPU for small runs).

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
| [Wisp Coach](https://wispcoach.com) | Champions VGC Reg M-D | An AI coach built on a VGC-playing AI: play it from Easy to Hard (open sheets, hidden spreads); replay analysis with your win chance after every decision, your costliest mistakes and what it would have played; a Lab to replay any position; team tests and a meta ranking made by the AI playing the most used teams against each other. Its model is not published. | n/a |
| [MewsTruck](https://github.com/pkmnbotguy/mewstruck-vgc) | Champions VGC Reg M-C / M-D | 17.4M entity-token transformer (16 layers, d=256); joint two-slot policy (38×38 with a low-rank interaction head), 90-option preview head, 128-bin HL-Gauss value; League PPO + expert iteration on a Rust simulator (180M+ games on one RTX 5090); light 1–2 ply search and a Bayesian belief over hidden sets at play time | #3 on the [vgc.bot](https://vgc.bot) Reg M-D ladder (1726) |
| [mikumiku37](https://github.com/rickyegl/vgc-miku-l4) (a replication) | Champions VGC Reg M-C | ~10M entity transformer, autoregressive two-slot head, preview head; league self-play PPO on [pikapro](https://github.com/spedr/pikapro-engine); belief sampling and Nash search at play time | #1 on the Showdown Reg M-C ladder |
| [openVGCengine](https://github.com/HibikiDev/openVGCengine) | Every VGC format | Rust port of Showdown, transformer trained by PPO against a league; slot 2 chooses knowing slot 1; one-turn search against a human-reply model trained on replays; a coach panel | n/a |
| [ps-ppo](https://github.com/Nebraskinator/ps-ppo) | Gen 9 Random Battle | Transformer over 15 tokens (actor, critic, field, 12 Pokémon) with an attention mask that keeps the board tokens apart from the heads; BC on a heuristic, then PPO self-play, no search | 1900+ |
| [pokemon-showdown-rl](https://github.com/GuraseesWasNotAvailable/pokemon-showdown-rl) | Gen 9 Random Battle | 14.5M transformer, 64 turns of history, imitation then PPO self-play with a league | peak 2466 |
| [Metamon](https://github.com/UT-Austin-RPL/metamon) | Singles OU, Gens 1–4 and 9 | Transformers up to 200M parameters, offline RL on human replays and self-play | #1 on the Gen 1 OU ladder |
| [VGC-Bench](https://github.com/cameronangliss/vgc-bench) | VGC Reg formats | Benchmark: BC on open-team-sheet replays, PSRO self-play, LLM and heuristic players; [battle logs](https://huggingface.co/datasets/cameronangliss/vgc-battle-logs) on Hugging Face | n/a |

**Baxcalibur:** I found no Pokémon bot of that name: not on GitHub, the vgc.bot bot list,
the PokéAgent paper or the search results. A link would settle it.

What they agree on, and this bot copies:

1. **Pokémon as tokens.** A battle is a set of entities, and attention lets each Pokémon
   look at the others (a switch-in at the threat, a move at its target). Flattened MLPs
   plateau much lower (ps-ppo: about 1100 against 1900+).
2. **Coordinated slots.** In doubles the two actions depend on each other (Fake Out +
   Trick Room, Protect + Earthquake). MewsTruck measured 8.7 points lost when slots were
   chosen independently.
3. **Warm start, then self-play against a league,** so the policy neither starts from
   nothing nor overfits to its latest self.
4. **A fast simulator** is what scales: the top bots play hundreds of millions of games on
   Rust engines, not on Showdown itself.

## How the bot works

**Input** (`vgcbot/encoder.py`). Thirteen tokens: our six Pokémon (in `battle.team`
order), their six (team preview order, merged with what has been seen) and the field.
Each Pokémon token has embeddings for species, item, ability and four moves, plus HP,
status, boosts, types, base stats, our real stats, 61 volatile effects, Protect counter
and Mega state. Each move adds power, accuracy, priority, type, category, target kind,
effect flags, STAB and how well it hits each foe in front. The field token has weather,
terrain, Trick Room, both sides' conditions (Tailwind with turns, screens, ...), turn and
Mega use. Only what a player can see goes in: hidden moves, items and abilities stay
"unknown" until revealed or shown on an open team sheet.

**Model** (`vgcbot/model.py`). A pre-norm transformer encoder (default 6 layers,
d=256, 8 heads, 6.2M parameters; `--model small` is 1.0M for CPU tests) over 17
tokens: 4 query tokens (slot 1, slot 2, critic, preview) plus the 13 above. Board tokens
attend only to each other; each query token reads the board.

- **Slot policy, 107 actions per slot** (poke-env's layout): pass, switch (a pointer over
  our six), and for each move of the active Pokémon a score per target and gimmick, plus a
  term comparing the move with the token of the Pokémon it would hit.
- **Joint choice.** Slot 2 is sampled after slot 1 with slot 1's action added to its
  query, and rules remove what Showdown refuses: both switching to the same Pokémon, both
  Mega Evolving, both passing when a replacement must come in.
- **Team preview.** A pointer network picks 4 of our 6 in order; the first two lead.
- **Value.** The critic token predicts the result in [-1, 1].

**Batched inference** (`vgcbot/batcher.py`). Every live battle sends its decision to one
queue; the queue goes through the model in one forward pass (bf16 on CUDA). With
hundreds of battles at once, the GPU sees large batches.

**Training.**
1. `train_bc`: the heuristic teacher (poke-env's `SimpleHeuristicsPlayer`) plays itself
   on local Showdown servers; the policy learns its joint actions and the value head
   learns the results.
2. `train_ppo`: PPO with the learner playing itself (both seats learn), frozen past
   snapshots (the league) and the heuristic bot. Reward: +1/-1 at the end, plus
   potential-based shaping on the HP balance (it does not change the best policy). GAE
   with γ=1, λ=0.95. Updates run on the GPU.
3. `evaluate`: win rate against a fixed opponent on 50 held-out teams, with a 95%
   interval.

**Teams** (`data/teams_regmd.packed`). 300 Reg M-D teams, built from Showdown's own
Champions random-doubles sets (Species Clause, Item Clause, at most two Mega Stones) and
each checked with Showdown's validator for Reg M-D. They are plausible, not
tournament-tuned; real teams (pokepast.es, tournament data) should be mixed in.

## Results so far

Measured in a cloud session **without a GPU** (4 CPU cores), with the small 1M-parameter
model, so these numbers show that the pipeline learns, not how strong it can get:

| Model | vs random | vs heuristic teacher |
|---|---|---|
| Untrained | ~50% | n/a |
| BC on 600 teacher games, 3 epochs | 87.5% (200 games) | 27.5% (200 games) |

(Longer runs are filled in below as they finish.)

Throughput on 4 CPU cores: about 20–40 battles a second with 2–3 local Showdown servers;
the Python encoder and Showdown's simulator are the limits, not the model.

## Quick start

Needs Linux or macOS, git, Node.js 18+, Python 3.10+.

```bash
cd vgc_bot
bash setup.sh                     # Showdown at a pinned commit + .venv with torch, poke-env
source .venv/bin/activate
export SHOWDOWN_DIR=$PWD/pokemon-showdown

node pokemon-showdown/pokemon-showdown start 8000 --no-security &   # for the live test
python -m pytest                  # unit tests + live battles

# 1. Behaviour cloning (collects teacher games, then trains)
python -m vgcbot.train_bc --games 4000 --ports 8000 8001 --model small --epochs 8 --out runs/bc

# 2. PPO self-play from the BC model
python -m vgcbot.train_ppo --init runs/bc/bc.pt --ports 8000 8001 --iters 50 --out runs/ppo

# 3. Evaluate on held-out teams
python -m vgcbot.evaluate --ckpt runs/ppo/latest.pt --opponent heuristic --n 400
python -m vgcbot.evaluate --ckpt runs/ppo/latest.pt --opponent ckpt:runs/bc/bc.pt --n 400
```

The training scripts start the Showdown servers they need on the given ports and stop
them at the end (servers already running are left alone). `runs/` is git-ignored.

## Running on a GPU

Everything picks the device itself (`--device auto`: CUDA, then Apple MPS, then CPU).
On a Linux machine with an NVIDIA GPU, `setup.sh` installs PyPI's torch, which is the CUDA
build; it prints the GPU it found at the end.

The GPU does inference for all live battles and the PPO updates; the battles themselves
are simulated by Showdown on the CPU. So on a GPU machine, give it many cores' worth of
servers and many battles at once:

```bash
# e.g. a 16-core machine with one GPU: 8 servers, 64 player pairs, 1024 battles an iteration
PORTS="8000 8001 8002 8003 8004 8005 8006 8007"
python -m vgcbot.train_bc --model base --games 40000 --ports $PORTS --pairs 32 --epochs 10 --batch 1024 --out runs/bc
python -m vgcbot.train_ppo --init runs/bc/bc.pt --ports $PORTS --pairs 64 \
    --battles-per-iter 1024 --max-batch 2048 --minibatch 4096 --iters 2000 --out runs/ppo
```

Rules of thumb: one server per two cores; `battles-per-iter` = pairs × battles per pair;
watch `battles_per_s` and `mean_batch` in `runs/ppo/log.jsonl` (a mean batch far below
`max-batch` means the CPU side is the limit; add servers or pairs). Checkpoints are
`runs/ppo/latest.pt` and `runs/ppo/iter_*.pt`.

**The ceiling of this setup is Showdown's speed.** A few hundred battles a second is
enough for millions of games, not the hundreds of millions the top bots trained on. The
step to that scale is a Rust simulator: [pikapro](https://github.com/spedr/pikapro-engine)
(`pip install pikapro`, MIT) plays Champions VGC exactly as Showdown does at about 20,000
battles a second per thread and has a vectorised RL environment. Porting `encoder.py` to
read pikapro battles is the main piece of work to get there (see below).

## Playing against people and bots

```bash
# Practice on your own machine: start a local server, open the Showdown client against it,
# and challenge the bot.
python -m vgcbot.play --ckpt runs/ppo/latest.pt --server local --accept-from yourname

# vgc.bot, a rated ladder for VGC bots (register at https://vgc.bot/account first)
export ARENA_BOT_NAME="My Bot" ARENA_BOT_TOKEN=...   # never commit the token
python -m vgcbot.play --ckpt runs/ppo/latest.pt --server vgcbot \
    --format gen9championsvgc2026regmdots --team my_team.txt
```

On the public Showdown server, bots must use a registered bot account and are only
matched against players who opted in with `/allowbots`; a bot playing rated games on a
normal account breaks Showdown's rules. `--server showdown --accept-from NAME` only
accepts challenges from that user.

## What to build next

In order of expected gain:

1. **A faster simulator.** Train on pikapro's vectorised environment instead of
   Showdown servers (10–100× more games for the same hardware), keeping Showdown for
   evaluation and play.
2. **Human data.** Behaviour cloning on VGC-Bench's open-team-sheet replays (or freshly
   scraped Reg M-D replays) instead of the heuristic teacher, weighted by rating.
3. **Search at play time.** A one-turn simultaneous-move search over the policy's top
   joint actions against the likely replies, with the value net at the leaves (what
   openVGCengine, mikumiku and MewsTruck do; MewsTruck reports +2–5 points).
4. **Closed team sheets.** A belief over the opponent's hidden sets from usage stats or
   tournament teams, fed into the encoder (CTS is half of the vgc.bot ladders).
5. **Model upgrades that were measured elsewhere:** a low-rank joint-action term between
   the two slots, an HL-Gauss distributional value head, history features per Pokémon
   (last move, target, result).
6. **Real teams** from tournaments in the pool, with a held-out set for evaluation.
7. **Coach tools like Wisp's**, which only need what this bot already has: the value head
   gives a win chance after every decision of a replay, the policy gives "what the bot
   would have played", and the gap between the two values marks the costliest mistakes.
   Self-play between the most used teams gives a meta ranking and a team test.

## Layout

```
vgc_bot/
  setup.sh, requirements.txt
  data/teams_regmd.packed   300 validated Reg M-D teams (one packed team per line)
  data/teams_regmd.txt      the same, readable
  data/vocab.json           species, moves, items, abilities (Showdown + Champions)
  scripts/gen_teams.js      builds and validates a team pool for a format
  scripts/gen_vocab.js      writes the vocabularies
  vgcbot/
    encoder.py   battle -> tokens + legal-action masks
    actions.py   per-slot action space and joint rules
    model.py     the transformer and its heads
    policy.py    sampling and log-probs (play, PPO, BC)
    batcher.py   one GPU forward pass for many live battles
    player.py    poke-env players (neural, recording teacher)
    arena.py     running many matchups on local servers
    train_bc.py, train_ppo.py, evaluate.py, play.py
    teams.py, servers.py, vocab.py
  tests/         action layout, model consistency, live battles
```

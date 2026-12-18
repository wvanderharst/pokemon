#!/usr/bin/env bash
# Trains a bot from scratch with self-play PPO alone: no imitation of the heuristic first.
# A fresh network plays close to at random, so it tries everything; the entropy bonus
# starts high (ENT_START) and comes down to 0.01 over ENT_DECAY iterations, so it keeps
# exploring for a while before it settles. The heuristic is one of its opponents, never
# its teacher, and once it wins half its games against it (DROP_HEUR, over 5 iterations)
# it trains against itself and its past selves only, with a check match against the
# heuristic every 10 iterations. Both slots choose at once (one softmax over the legal pairs of actions).
# Safe to stop and run again (--resume); BRANCH>0 on a later run turns on branching,
# SEARCH>0 a one-turn search on some decisions that the policy learns from.
#
#   ITERS=1000 bash scripts/train_scratch.sh [runs/scratch]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/scratch}
MODEL=${MODEL:-base}
TEAMS=${TEAMS:-data/teams_tournament.packed}
WORKERS=${WORKERS:-3}
MINIBATCH=${MINIBATCH:-1024}
ITERS=${ITERS:-1000}
ENT_START=${ENT_START:-0.05}
ENT_DECAY=${ENT_DECAY:-300}
ZA=${ZA:-0.0015}
ZA_MAX_ENT=${ZA_MAX_ENT:-1.4}
BRANCH=${BRANCH:-0}
DROP_HEUR=${DROP_HEUR:-0.5}
SEARCH=${SEARCH:-0}      # share of the learner's games with one-turn search points (0.25: a quarter)
mkdir -p "$OUT"
python -m vgcbot.train_ppo --resume --model "$MODEL" --teams "$TEAMS" --ent-coef-start "$ENT_START" \
    --ent-decay-iters "$ENT_DECAY" --za-coef "$ZA" --za-adapt --za-max-entropy "$ZA_MAX_ENT" --workers "$WORKERS" \
    --branch-frac "$BRANCH" --search-frac "$SEARCH" --drop-heuristic-at "$DROP_HEUR" --battles-per-iter 512 --iters "$ITERS" --minibatch "$MINIBATCH" \
    --out "$OUT/ppo" 2>&1 | tee -a "$OUT/ppo.log"

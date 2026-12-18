#!/usr/bin/env bash
# Trains a bot on teams that placed well in real tournaments (data/teams_tournament.packed,
# from Limitless by scripts/tournament_teams.py), starting from a trained bot, with
# branching on: in a share BRANCH of the learner's games, its team preview and some turns
# where a support move can be used are played on from copies, once per option (the
# policy's choice, a support move, a support Pokémon brought in), and the policy is moved
# towards the options that did better (train_ppo --branch-frac, vgcbot/branch.py). The
# zero-avoiding weight adapts to support-move usage as in train_meta.sh.
# Evaluations use the 50 held-out tournament teams. Safe to stop and run again (--resume).
#
#   INIT=runs/meta/ppo/latest.pt ITERS=200 bash scripts/train_tournament.sh [runs/tour]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/tour}
INIT=${INIT:-checkpoints/base.pt}
TEAMS=${TEAMS:-data/teams_tournament.packed}
WORKERS=${WORKERS:-3}
MINIBATCH=${MINIBATCH:-1024}
ITERS=${ITERS:-200}
ZA=${ZA:-0.0015}
BRANCH=${BRANCH:-0.25}
ZA_MAX_ENT=${ZA_MAX_ENT:-1.1}  # turn entropy above which the zero-avoiding weight backs off
mkdir -p "$OUT"
python -m vgcbot.train_ppo --resume --init "$INIT" --teams "$TEAMS" --za-coef "$ZA" --za-adapt --za-max-entropy "$ZA_MAX_ENT" --workers "$WORKERS" \
    --branch-frac "$BRANCH" --battles-per-iter 512 --iters "$ITERS" --minibatch "$MINIBATCH" \
    --out "$OUT/ppo" 2>&1 | tee -a "$OUT/ppo.log"
opps=(heuristic "ckpt:$INIT")
[ -n "${COMPARE:-}" ] && opps+=("ckpt:$COMPARE")
for opp in "${opps[@]}"; do
  name=$(basename "${opp#ckpt:}" .pt)
  f="$OUT/eval_it${ITERS}_$name"
  [ -f "$f.json" ] && continue
  python -m vgcbot.evaluate --ckpt "$OUT/ppo/latest.pt" --opponent "$opp" --n 1000 --teams "$TEAMS" > "$f.tmp"
  mv "$f.tmp" "$f.json"
done
cat "$OUT"/eval_it"${ITERS}"_*.json

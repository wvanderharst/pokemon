#!/usr/bin/env bash
# Trains a bot on meta-like teams (data/teams_meta.packed, built from Smogon's usage
# statistics by scripts/meta_teams.py), starting from a trained bot, with a stronger
# zero-avoiding term (Jaxcalibur's KL from uniform) so that moves the bot rarely picks,
# such as Fake Out, Protect, Tailwind and Trick Room, keep being tried.
# Evaluations use the 50 held-out meta teams. Safe to stop and run again (--resume).
#
#   INIT=runs/base/ppo/latest.pt ITERS=300 bash scripts/train_meta.sh [runs/meta]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/meta}
INIT=${INIT:-checkpoints/base.pt}
TEAMS=${TEAMS:-data/teams_meta.packed}
WORKERS=${WORKERS:-3}
MINIBATCH=${MINIBATCH:-1024}
ITERS=${ITERS:-300}
ZA=${ZA:-0.002}
mkdir -p "$OUT"
python -m vgcbot.train_ppo --resume --init "$INIT" --teams "$TEAMS" --za-coef "$ZA" --workers "$WORKERS" \
    --battles-per-iter 512 --iters "$ITERS" --minibatch "$MINIBATCH" --out "$OUT/ppo" 2>&1 | tee -a "$OUT/ppo.log"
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

#!/usr/bin/env bash
# The base model (9.6M parameters, about Jaxcalibur's size) on pikapro: behaviour
# cloning on 8,000 teacher games, 150 PPO iterations with the same settings as
# train_small.sh, then evaluations on held-out teams (and head to head against
# another bot if COMPARE=path/to/ckpt). About 2.5 hours on 4 CPU cores; on a GPU
# the updates are 4-15x faster (README, "Older GPUs"). On a 4 GB GPU add
# MINIBATCH=512.
#
# Safe to stop and run again: BC keeps its collected games and finished epochs,
# PPO saves its whole state every iteration, finished evaluations are kept.
# ITERS=600 bash scripts/train_base.sh trains a finished run on to 600 iterations.
#
#   bash scripts/train_base.sh [runs/base]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/base}
WORKERS=${WORKERS:-3}
MINIBATCH=${MINIBATCH:-1024}
ITERS=${ITERS:-150}
mkdir -p "$OUT"
if [ ! -f "$OUT/bc/bc.pt" ]; then
  python -m vgcbot.train_bc --resume --games 8000 --model base --epochs 6 --batch 512 --lr 3e-4 \
      --out "$OUT/bc" 2>&1 | tee -a "$OUT/bc.log"
fi
python -m vgcbot.train_ppo --resume --init "$OUT/bc/bc.pt" --workers "$WORKERS" --battles-per-iter 512 \
    --iters "$ITERS" --minibatch "$MINIBATCH" --out "$OUT/ppo" 2>&1 | tee -a "$OUT/ppo.log"
opps=(heuristic random "ckpt:$OUT/bc/bc.pt")
[ -n "${COMPARE:-}" ] && opps+=("ckpt:$COMPARE")
for opp in "${opps[@]}"; do
  name=$(basename "${opp#ckpt:}" .pt)
  [ "$opp" = "ckpt:$OUT/bc/bc.pt" ] && name=bc
  f="$OUT/eval_it${ITERS}_$name"
  [ -f "$f.json" ] && continue
  python -m vgcbot.evaluate --ckpt "$OUT/ppo/latest.pt" --opponent "$opp" --n 1000 > "$f.tmp"
  mv "$f.tmp" "$f.json"
done
cat "$OUT"/eval_it"${ITERS}"_*.json

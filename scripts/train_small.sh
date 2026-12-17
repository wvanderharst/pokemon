#!/usr/bin/env bash
# The whole pipeline on pikapro with the small model, as in the README's results:
# behaviour cloning, 150 PPO iterations, then evaluations on held-out teams.
# About 45 minutes on 4 CPU cores; on a GPU machine raise --model, --games, --workers.
# Safe to stop and run again: it continues where it was.
#
#   bash scripts/train_small.sh [runs/small]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/small}
WORKERS=${WORKERS:-3}
mkdir -p "$OUT"
if [ ! -f "$OUT/bc/bc.pt" ]; then
  python -m vgcbot.train_bc --resume --games 4000 --model small --epochs 8 --batch 256 --lr 5e-4 --out "$OUT/bc"
fi
python -m vgcbot.train_ppo --resume --init "$OUT/bc/bc.pt" --workers "$WORKERS" --battles-per-iter 512 --iters 150 \
    --out "$OUT/ppo" | tee -a "$OUT/ppo.log"
for opp in heuristic random "ckpt:$OUT/bc/bc.pt"; do
  python -m vgcbot.evaluate --ckpt "$OUT/ppo/latest.pt" --opponent "$opp" --n 1000
done

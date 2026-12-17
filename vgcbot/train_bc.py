"""Behaviour cloning: copy a teacher before self-play.

    python -m vgcbot.train_bc --games 4000 --ports 8000 8001 --out runs/bc

1. collect: the heuristic teacher plays itself on local Showdown servers and
   every decision is stored with the game's result (from the side that made it).
2. train: the policy learns the teacher's joint action (slot 2 given slot 1),
   the value head learns the result. The checkpoint starts PPO.

The teacher here is poke-env's SimpleHeuristicsPlayer. Human replays (for
example VGC-Bench's open-team-sheet logs) would make a stronger teacher.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np
import torch

from .arena import DEFAULT_FORMAT, Seat, make_player, pick_device, play_pairs
from .encoder import collate
from .model import ModelConfig, build_model, save_checkpoint
from .policy import evaluate, to_torch
from .servers import default_showdown_dir, start_local_servers, stop_servers
from .teams import load_pool, split_pool

HALF_KEYS = {"mon_x", "move_x", "field_x"}


async def collect(args) -> dict[str, np.ndarray]:
    teams, _ = split_pool(load_pool(args.teams), args.holdout_teams)
    n_pairs = args.pairs
    per_pair = max(1, args.games // n_pairs)
    pairs, teachers = [], []
    for i in range(n_pairs):
        port = args.ports[i % len(args.ports)]
        a = make_player(Seat("teacher", record=True), port=port, teams=teams, battle_format=args.format, concurrent=args.concurrent, seed=2 * i)
        b = make_player(Seat("teacher", record=True), port=port, teams=teams, battle_format=args.format, concurrent=args.concurrent, seed=2 * i + 1)
        pairs.append((a, b, per_pair))
        teachers += [a, b]
    wall = await play_pairs(pairs)
    obs, a1, a2, z = [], [], [], []
    for t in teachers:
        for o, x1, x2, tag in t.samples:
            battle = t.battles.get(tag)
            if battle is None or not battle.finished:
                continue
            obs.append(o)
            a1.append(x1)
            a2.append(x2)
            z.append(1.0 if battle.won else (-1.0 if battle.lost else 0.0))
    games = sum(t.n_finished_battles for t in teachers) // 2
    print(f"collected {len(obs)} decisions from {games} games in {wall:.1f}s ({games / wall:.1f} games/s)", flush=True)
    data = collate(obs)
    for k in HALF_KEYS:
        data[k] = data[k].astype(np.float16)
    data["a1"] = np.asarray(a1, np.int64)
    data["a2"] = np.asarray(a2, np.int64)
    data["z"] = np.asarray(z, np.float32)
    return data


def train(args, data: dict[str, np.ndarray]) -> Path:
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    cfg = ModelConfig.small() if args.model == "small" else ModelConfig()
    model = build_model(cfg).to(device)
    print(f"model: {model.n_params() / 1e6:.2f}M parameters on {device}", flush=True)
    n = len(data["a1"])
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    n_val = max(1, int(n * 0.05))
    val_idx, train_idx = order[:n_val], order[n_val:]
    obs_keys = [k for k in data if k not in ("a1", "a2", "z")]

    def batch(idx):
        obs = to_torch({k: data[k][idx] for k in obs_keys}, device)
        t = lambda k, dt: torch.as_tensor(data[k][idx], dtype=dt, device=device)
        return obs, t("a1", torch.long), t("a2", torch.long), t("z", torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_total = args.epochs * max(1, len(train_idx) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps_total, 1), pct_start=0.1)
    amp = device.type == "cuda"
    step = 0
    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(train_idx)
        t0, tot, cnt = time.time(), 0.0, 0
        for s in range(0, len(train_idx) - args.batch + 1, args.batch):
            obs, a1, a2, z = batch(train_idx[s : s + args.batch])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logp, _, value, _ = evaluate(model, obs, a1, a2)
                loss = -logp.mean() + args.value_coef * ((value - z) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tot += loss.item()
            cnt += 1
        acc = accuracy(model, batch, val_idx, args.batch)
        print(
            f"epoch {epoch + 1}/{args.epochs}: loss {tot / max(cnt, 1):.3f}, "
            f"val slot1 {acc['slot1']:.3f}, slot2 {acc['slot2']:.3f}, joint {acc['joint']:.3f}, "
            f"value mse {acc['value_mse']:.3f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "bc.pt"
    save_checkpoint(path, model, stage="bc", val=acc, format=args.format)
    (out / "bc_metrics.json").write_text(json.dumps(acc, indent=2))
    print(f"saved {path}", flush=True)
    return path


@torch.no_grad()
def accuracy(model, batch, idx, bs) -> dict[str, float]:
    model.eval()
    hits1 = hits2 = joint = 0
    se = 0.0
    for s in range(0, len(idx), bs):
        obs, a1, a2, z = batch(idx[s : s + bs])
        _, _, value, (l1, l2) = evaluate(model, obs, a1, a2)
        p1 = l1.argmax(-1) == a1
        p2 = l2.argmax(-1) == a2
        hits1 += p1.sum().item()
        hits2 += p2.sum().item()
        joint += (p1 & p2).sum().item()
        se += ((value - z) ** 2).sum().item()
    n = len(idx)
    return {"slot1": hits1 / n, "slot2": hits2 / n, "joint": joint / n, "value_mse": se / n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", default=DEFAULT_FORMAT)
    ap.add_argument("--teams", default=None, help="packed team pool (default data/teams_regmd.packed)")
    ap.add_argument("--holdout-teams", type=int, default=50, help="teams kept out of training for evaluation")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--ports", type=int, nargs="+", default=[8000])
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--concurrent", type=int, default=16, help="battles at once per pair")
    ap.add_argument("--showdown-dir", default=default_showdown_dir())
    ap.add_argument("--data", default=None, help="reuse collected data (.npz) instead of collecting")
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--model", choices=["small", "base"], default="base")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.data:
        data = dict(np.load(args.data))
    else:
        procs = start_local_servers(args.showdown_dir, args.ports, log_dir=out)
        try:
            data = asyncio.run(collect(args))
        finally:
            stop_servers(procs)
        np.savez(out / "bc_data.npz", **data)
    train(args, data)


if __name__ == "__main__":
    main()

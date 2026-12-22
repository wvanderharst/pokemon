"""Behaviour cloning: copy a teacher before self-play.

    python -m vgcbot.train_bc --games 4000 --out runs/bc

1. collect: the heuristic teacher plays itself, in-process on pikapro (the
   default) or on local Showdown servers (--engine showdown --ports ...), and
   every decision is stored with the game's result (from the side that made it).
2. train: the policy learns the teacher's joint action (slot 2 given slot 1),
   the value head learns the win probability, and the opponent-action head
   learns what the other side actually did. The checkpoint starts PPO.

The teacher here is poke-env's SimpleHeuristicsPlayer. Human replays (for
example VGC-Bench's open-team-sheet logs) would make a stronger teacher.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import amp
from .arena import DEFAULT_FORMAT, Seat, make_player, pick_device, play_pairs
from .encoder import collate
from .model import ModelConfig, add_smolgen, atomic_save, build_model, save_checkpoint
from .policy import evaluate, opp_loss, split_pair, to_torch
from .servers import default_showdown_dir, start_local_servers, stop_servers
from .teams import load_pool, split_pool

HALF_KEYS = {"mon_x", "move_x", "field_x", "est_x", "dmg_x"}
LABEL_KEYS = ("a1", "a2", "z", "opp")


def collect_sim(args) -> list[dict]:
    """The teacher's games on pikapro, in-process."""
    from . import sim

    teams, _ = split_pool(load_pool(args.teams), args.holdout_teams)
    teacher = sim.make_agent("teacher", record=True)
    games = [sim.Game(teacher, teacher, "teacher") for _ in range(args.games)]
    results, stats = sim.play(games, sim.usable_teams(teams), concurrency=args.concurrency, seed=args.seed)
    print(
        f"collected {len(teacher.player.samples)} decisions from {stats.games} games in {stats.seconds:.1f}s "
        f"({stats.games_per_second:.1f} games/s, {stats.errors} errors)",
        flush=True,
    )
    return teacher.player.samples


async def collect_showdown(args) -> list[dict]:
    """The teacher's games on local Showdown servers."""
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
    samples = [s for t in teachers for s in t.samples]  # finished battles only
    games = sum(t.n_finished_battles for t in teachers) // 2
    print(f"collected {len(samples)} decisions from {games} games in {wall:.1f}s ({games / wall:.1f} games/s)", flush=True)
    return samples


def to_arrays(samples: list[dict]) -> dict[str, np.ndarray]:
    data = collate(s["obs"] for s in samples)
    for k in HALF_KEYS:
        data[k] = data[k].astype(np.float16)
    data["a1"] = np.asarray([s["a1"] for s in samples], np.int64)
    data["a2"] = np.asarray([s["a2"] for s in samples], np.int64)
    data["z"] = np.asarray([s["z"] for s in samples], np.float32)  # 1 win, 0 loss
    data["opp"] = np.stack([s["opp"] for s in samples]).astype(np.int64)
    known = (data["opp"] >= 0).mean()
    print(f"opponent-action labels known for {known:.1%} of active slots", flush=True)
    return data


def train(args, data: dict[str, np.ndarray]) -> Path:
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    cfg = {"small": ModelConfig.small, "base": ModelConfig, "large": ModelConfig.large}[args.model]()
    model = build_model(cfg).to(device)
    if args.smolgen:
        model = add_smolgen(model, args.smolgen)
    print(f"model: {model.n_params() / 1e6:.2f}M parameters on {device}", flush=True)
    n = len(data["a1"])
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    n_val = max(1, int(n * 0.05))
    val_idx, train_idx = order[:n_val], order[n_val:]
    obs_keys = [k for k in data if k not in LABEL_KEYS]

    def batch(idx):
        obs = to_torch({k: data[k][idx] for k in obs_keys}, device)
        t = lambda k, dt: torch.as_tensor(data[k][idx], dtype=dt, device=device)
        return obs, t("a1", torch.long), t("a2", torch.long), t("z", torch.float32), t("opp", torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_total = args.epochs * max(1, len(train_idx) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps_total, 1), pct_start=0.1)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "bc_resume.pt"  # everything needed to continue after the last finished epoch
    start, acc = 0, None
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        if (st["model_size"], st["n"], st["epochs"]) != (args.model, n, args.epochs):
            raise SystemExit(f"{state_path} is from another run ({st['model_size']}, {st['n']} decisions, "
                             f"{st['epochs']} epochs); delete it or use another --out")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        train_idx, val_idx, start, acc = st["train_idx"], st["val_idx"], st["epoch"], st["acc"]
        torch.set_rng_state(st["torch_rng"].cpu())
        print(f"resuming after epoch {start}/{args.epochs}", flush=True)
    for epoch in range(start, args.epochs):
        model.train()
        rng.shuffle(train_idx)
        t0, tot, cnt = time.time(), 0.0, 0
        for s in range(0, len(train_idx) - args.batch + 1, args.batch):
            obs, a1, a2, z, opp = batch(train_idx[s : s + args.batch])
            with amp.autocast(device):
                out = evaluate(model, obs, a1, a2)
                vloss = F.binary_cross_entropy_with_logits(out.value_logit.float(), z)
                oloss, _, _ = opp_loss(out.opp_logits, opp)
                loss = -out.logp.mean() + args.value_coef * vloss + args.opp_coef * oloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            cnt += 1
        acc = accuracy(model, batch, val_idx, args.batch)
        print(
            f"epoch {epoch + 1}/{args.epochs}: loss {tot / max(cnt, 1):.3f}, "
            f"val slot1 {acc['slot1']:.3f}, slot2 {acc['slot2']:.3f}, joint {acc['joint']:.3f}, "
            f"value brier {acc['value_brier']:.3f}, opp-action {acc['opp_acc']:.3f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "epoch": epoch + 1,
                     "train_idx": train_idx, "val_idx": val_idx, "acc": acc,
                     "model_size": args.model, "n": n, "epochs": args.epochs}, state_path)
    path = out_dir / "bc.pt"
    save_checkpoint(path, model, stage="bc", val=acc, format=args.format)
    (out_dir / "bc_metrics.json").write_text(json.dumps(acc, indent=2))
    state_path.unlink(missing_ok=True)
    print(f"saved {path}", flush=True)
    return path


@torch.no_grad()
def accuracy(model, batch, idx, bs) -> dict[str, float]:
    model.eval()
    hits1 = hits2 = joint = opp_hits = opp_n = 0
    se = 0.0
    for s in range(0, len(idx), bs):
        obs, a1, a2, z, opp = batch(idx[s : s + bs])
        out = evaluate(model, obs, a1, a2)
        b1, b2 = split_pair(out.joint.argmax(-1))  # the best pair
        p1 = b1 == a1
        p2 = b2 == a2
        hits1 += p1.sum().item()
        hits2 += p2.sum().item()
        joint += (p1 & p2).sum().item()
        se += ((out.value - z) ** 2).sum().item()
        _, h, k = opp_loss(out.opp_logits, opp)
        opp_hits += int(h)
        opp_n += int(k)
    n = len(idx)
    return {
        "slot1": hits1 / n, "slot2": hits2 / n, "joint": joint / n,
        "value_brier": se / n, "opp_acc": opp_hits / max(opp_n, 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", default=DEFAULT_FORMAT)
    ap.add_argument("--teams", default=None, help="packed team pool (default data/teams_regmd.packed)")
    ap.add_argument("--holdout-teams", type=int, default=50, help="teams kept out of training for evaluation")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--engine", choices=["pikapro", "showdown"], default="pikapro", help="where the teacher's games run")
    ap.add_argument("--concurrency", type=int, default=256, help="pikapro: battles at once")
    ap.add_argument("--ports", type=int, nargs="+", default=[8000], help="showdown: local server ports")
    ap.add_argument("--pairs", type=int, default=8, help="showdown: player pairs")
    ap.add_argument("--concurrent", type=int, default=16, help="showdown: battles at once per pair")
    ap.add_argument("--showdown-dir", default=default_showdown_dir())
    ap.add_argument("--data", default=None, help="reuse collected data (.npz) instead of collecting")
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--model", choices=["small", "base", "large"], default="base")
    ap.add_argument("--smolgen", type=int, default=0, metavar="WIDTH", help="with the smolgen attention module, e.g. 128")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--opp-coef", type=float, default=0.25, help="weight of the opponent-action loss")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run in --out: reuse its collected games and finished epochs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "bc_data.npz"
    if args.resume and not args.data and saved.exists():
        print(f"reusing the games collected before: {saved}", flush=True)
        args.data = str(saved)
    if args.data:
        data = dict(np.load(args.data))
    else:
        if args.engine == "pikapro":
            samples = collect_sim(args)
        else:
            procs = start_local_servers(args.showdown_dir, args.ports, log_dir=out)
            try:
                samples = asyncio.run(collect_showdown(args))
            finally:
                stop_servers(procs)
        data = to_arrays(samples)
        tmp = out / "bc_data.tmp.npz"
        np.savez(tmp, **data)
        os.replace(tmp, saved)
    train(args, data)


if __name__ == "__main__":
    main()

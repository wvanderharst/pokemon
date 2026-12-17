"""Win rate of a checkpoint against a fixed opponent, on held-out teams.

    python -m vgcbot.evaluate --ckpt runs/ppo/latest.pt --opponent heuristic --n 400
    python -m vgcbot.evaluate --ckpt a.pt --opponent ckpt:b.pt --n 400
    python -m vgcbot.evaluate --ckpt a.pt --engine showdown --ports 8000 8001

Opponents: random, heuristic (poke-env's SimpleHeuristicsPlayer), or
ckpt:<path> for another checkpoint. Both sides draw teams from the held-out
part of the pool unless --teams-split all. The games run in-process on
pikapro (the default), or on local Showdown servers with --engine showdown:
the same players and the same model, so either checks the other.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random

import torch

from .arena import DEFAULT_FORMAT, Seat, make_player, pick_device, play_pairs, wilson
from .batcher import InferenceBatcher
from .model import load_checkpoint
from .servers import default_showdown_dir, start_local_servers, stop_servers
from .teams import load_pool, split_pool


def opponent_seat(spec: str, device, greedy: bool) -> Seat:
    if spec in ("random", "heuristic"):
        return Seat(spec)
    if spec.startswith("ckpt:"):
        model, _ = load_checkpoint(spec[5:], device)
        return Seat("neural", InferenceBatcher(model, greedy=greedy))
    raise ValueError(f"unknown opponent {spec}")


async def run_eval(
    ckpt: str,
    opponent: str,
    n: int,
    *,
    ports: list[int],
    battle_format: str = DEFAULT_FORMAT,
    teams: list[str],
    pairs: int = 4,
    concurrent: int = 16,
    greedy: bool = True,
    device: str = "auto",
) -> dict:
    dev = pick_device(device)
    model, _ = load_checkpoint(ckpt, dev)
    me = Seat("neural", InferenceBatcher(model, greedy=greedy))
    them = opponent_seat(opponent, dev, greedy)
    per_pair = max(1, n // pairs)
    plays = []
    for i in range(pairs):
        port = ports[i % len(ports)]
        a = make_player(me, port=port, teams=teams, battle_format=battle_format, concurrent=concurrent, seed=100 + i)
        b = make_player(them, port=port, teams=teams, battle_format=battle_format, concurrent=concurrent, seed=200 + i)
        plays.append((a, b, per_pair))
    wall = await play_pairs(plays)
    wins = sum(a.n_won_battles for a, _, _ in plays)
    ties = sum(a.n_tied_battles for a, _, _ in plays)
    total = sum(a.n_finished_battles for a, _, _ in plays)
    p, lo, hi = wilson(wins + 0.5 * ties, total)
    fallbacks = sum(getattr(a, "fallback_orders", 0) for a, _, _ in plays)
    return {
        "ckpt": ckpt, "opponent": opponent, "engine": "showdown", "games": total, "wins": wins, "ties": ties,
        "win_rate": p, "ci95": [lo, hi], "seconds": wall, "illegal_fallbacks": fallbacks,
    }


def run_eval_sim(ckpt: str, opponent: str, n: int, *, teams: list[str], concurrency: int = 256,
                 greedy: bool = True, device: str = "auto", seed: int = 0) -> dict:
    """run_eval on pikapro: every game in-process, `concurrency` at a time."""
    from . import sim

    random.seed(seed)  # poke-env's heuristic and random players draw from `random`
    torch.manual_seed(seed)  # sampled play (greedy=False)
    dev = pick_device(device)
    model, _ = load_checkpoint(ckpt, dev)
    me = sim.make_agent("neural", InferenceBatcher(model, greedy=greedy), name="me")
    if opponent.startswith("ckpt:"):
        other, _ = load_checkpoint(opponent[5:], dev)
        them = sim.make_agent("neural", InferenceBatcher(other, greedy=greedy), name=opponent)
    elif opponent in ("random", "heuristic"):
        them = sim.make_agent(opponent)
    else:
        raise ValueError(f"unknown opponent {opponent}")
    results, stats = sim.play([sim.Game(me, them, opponent) for _ in range(n)], sim.usable_teams(teams),
                              concurrency=concurrency, seed=seed)
    done = [r for r in results if r.error is None]
    wins = sum(1 for r in done if r.winner == 0)
    ties = sum(1 for r in done if r.winner is None)
    p, lo, hi = wilson(wins + 0.5 * ties, len(done))
    return {
        "ckpt": ckpt, "opponent": opponent, "engine": "pikapro", "games": len(done), "wins": wins, "ties": ties,
        "win_rate": p, "ci95": [lo, hi], "seconds": stats.seconds, "illegal_fallbacks": me.player.fallback_orders,
        "errors": stats.errors, "rejected": stats.rejected, "fallbacks": stats.fallbacks,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opponent", default="heuristic")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--format", default=DEFAULT_FORMAT)
    ap.add_argument("--teams", default=None)
    ap.add_argument("--teams-split", choices=["holdout", "train", "all"], default="holdout")
    ap.add_argument("--holdout-teams", type=int, default=50)
    ap.add_argument("--engine", choices=["pikapro", "showdown"], default="pikapro")
    ap.add_argument("--concurrency", type=int, default=256, help="pikapro: games at once")
    ap.add_argument("--seed", type=int, default=0, help="pikapro: battle seeds start here")
    ap.add_argument("--ports", type=int, nargs="+", default=[8000], help="showdown: local server ports")
    ap.add_argument("--pairs", type=int, default=4, help="showdown: player pairs")
    ap.add_argument("--concurrent", type=int, default=16, help="showdown: games at once per pair")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of taking the most likely")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--showdown-dir", default=default_showdown_dir())
    args = ap.parse_args(argv)

    pool = load_pool(args.teams)
    train_teams, held = split_pool(pool, args.holdout_teams)
    teams = {"holdout": held, "train": train_teams, "all": pool}[args.teams_split]
    if args.engine == "pikapro":
        res = run_eval_sim(args.ckpt, args.opponent, args.n, teams=teams, concurrency=args.concurrency,
                           greedy=not args.sample, device=args.device, seed=args.seed)
        print(json.dumps(res, indent=2))
        return
    procs = start_local_servers(args.showdown_dir, args.ports)
    try:
        res = asyncio.run(
            run_eval(
                args.ckpt, args.opponent, args.n, ports=args.ports, battle_format=args.format,
                teams=teams, pairs=args.pairs, concurrent=args.concurrent, greedy=not args.sample,
                device=args.device,
            )
        )
    finally:
        stop_servers(procs)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

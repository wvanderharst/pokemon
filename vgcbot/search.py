"""Looking one turn ahead while playing.

The network alone picks a turn's actions in one forward pass, without looking
ahead. Lookahead (a hook for sim.play) searches instead, for the seats it is
given: at every turn decision it takes the policy's most likely joint actions
(the greedy one first) as candidates, copies the battle `playouts` times per
candidate (vgcbot.branch; each copy with its own random stream, so it cannot
know the damage rolls to come), plays the candidate, lets the opponent answer
as the network would (sampled: the network stands in for the opponent), plays
on to its own next turn decision `horizon` turns later and reads the network's
win probability there. It plays the candidate with the best mean, keeping the
greedy one unless another beats it by `margin`.

Inside the simulator the copies hold the opponent's real stat points, which a
player only estimates (open team sheets show everything else); on a Showdown
server the bot only has its own view of the battle, so this is for the
simulator: to measure what lookahead adds, and as a stronger player.

    python -m vgcbot.search --a ckpt:runs/meta/ppo/latest.pt --teams data/teams_tournament.packed --games 200
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch

from .batcher import InferenceBatcher
from .branch import Option, Point, _forced_message, legal_turn, run_points
from .encoder import collate, encode_battle
from .policy import act, to_torch
from .sim import Agent, _Match, make_agent


def candidates(batcher: InferenceBatcher, obs_list: list[dict], k: int, samples: int = 16) -> list[list[tuple[int, int]]]:
    """For each observation, up to k joint actions: the greedy one, then the most
    likely of `samples` draws from the policy (by log-prob)."""
    model = batcher.model
    n = len(obs_list)
    with torch.inference_mode(), batcher._autocast():
        obs = to_torch(collate(obs_list), batcher.device)
        g1, g2, _, _ = act(model, obs, greedy=True)
        rep = {key: v.repeat_interleave(samples, 0) for key, v in obs.items()}
        a1, a2, logp, _ = act(model, rep, greedy=False)
    g1, g2 = g1.tolist(), g2.tolist()
    a1, a2, logp = a1.view(n, samples).tolist(), a2.view(n, samples).tolist(), logp.float().view(n, samples).tolist()
    out = []
    for i in range(n):
        best: dict[tuple[int, int], float] = {}
        for x, y, lp in zip(a1[i], a2[i], logp[i]):
            best[(x, y)] = lp
        ranked = [(g1[i], g2[i])] + [a for a, _ in sorted(best.items(), key=lambda t: -t[1]) if a != (g1[i], g2[i])]
        out.append([a for a in ranked if legal_turn(obs_list[i], *a)][:k])
    return out


class Lookahead:
    """sim.play hook: searches the turn decisions of `agents` (neural) one turn ahead."""

    def __init__(self, agents: list[Agent], *, candidates: int = 4, playouts: int = 4, horizon: int = 1,
                 margin: float = 0.0, concurrency: int = 256, seed: int = 0):
        self.seats = {id(a): a for a in agents}
        self.k, self.playouts, self.horizon, self.margin = candidates, playouts, horizon, margin
        self.concurrency = concurrency
        self.rng = random.Random(seed)
        self._models: dict[int, Agent] = {}
        self._todo: list[tuple[_Match, int, Point]] = []
        self.decisions = self.changed = 0

    def _sampler(self, agent: Agent) -> Agent:
        """The agent's network, sampling, not recording: plays both seats in the copies."""
        if id(agent) not in self._models:
            self._models[id(agent)] = make_agent("neural", InferenceBatcher(agent.batcher.model, greedy=False),
                                                 name=agent.name)
        return self._models[id(agent)]

    def __call__(self, i: int, m: _Match) -> None:
        for s in (0, 1):
            ag = m.agents[s]
            f = m.feeders[s]
            if id(ag) not in self.seats or f.pending is None or s in m.planned:
                continue
            b = f.battle
            if b.teampreview or any(b.force_switch):
                continue
            me = self._sampler(ag)
            obs = encode_battle(b)
            if int(obs["mask"][0].sum()) * int(obs["mask"][1].sum()) <= 1:
                continue  # nothing to choose
            self._todo.append((m, s, Point(m.fork([me, me]), s, "turn", obs, m.b.turn)))

    def after(self) -> None:
        if not self._todo:
            return
        todo, self._todo = self._todo, []
        by_batcher: dict[int, list] = {}
        for item in todo:
            by_batcher.setdefault(id(item[0].agents[item[1]].batcher), []).append(item)
        points = []
        for items in by_batcher.values():
            batcher = items[0][0].agents[items[0][1]].batcher
            for (m, s, p), cands in zip(items, candidates(batcher, [p.obs for _, _, p in items], self.k)):
                p.options = [Option("greedy" if j == 0 else f"c{j}", a1=a, a2=b) for j, (a, b) in enumerate(cands)]
                p.values = [[] for _ in p.options]
                points.append((m, s, p))
        run_points([p for _, _, p in points if len(p.options) > 1], playouts=self.playouts, horizon=self.horizon,
                   preview_horizon=None, concurrency=self.concurrency, seed=self.rng.randrange(2**31))
        for m, s, p in points:
            if not p.options:
                continue
            q = [np.mean(v) if v else -1.0 for v in p.values] if len(p.options) > 1 else [0.0]
            best = int(np.argmax(q))
            if q[best] < q[0] + self.margin:
                best = 0
            self.decisions += 1
            self.changed += best != 0
            try:
                m.planned[s] = _forced_message(p.options[best], m.feeders[s].battle)
            except Exception:
                pass  # let the player decide


def main(argv=None):
    from . import sim
    from .arena import pick_device, wilson
    from .teams import load_pool, split_pool

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="the bot that looks ahead: ckpt:<path>")
    ap.add_argument("--b", default=None, help="its opponent (default: the same bot without lookahead)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--playouts", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--teams", default=None)
    ap.add_argument("--teams-split", choices=["holdout", "train", "all"], default="holdout")
    ap.add_argument("--holdout-teams", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    train, held = split_pool(load_pool(args.teams), args.holdout_teams)
    teams = sim.usable_teams({"holdout": held, "train": train, "all": train + held}[args.teams_split])
    a = sim._agent_from_spec(args.a, device, greedy=True)
    b = sim._agent_from_spec(args.b or args.a, device, greedy=True)  # a separate seat, even for the same bot
    look = Lookahead([a], candidates=args.candidates, playouts=args.playouts, horizon=args.horizon,
                     margin=args.margin, concurrency=256, seed=args.seed)
    results, stats = sim.play([sim.Game(a, b, "lookahead") for _ in range(args.games)], teams,
                              concurrency=args.concurrency, seed=args.seed, hook=look)
    ok = [r for r in results if r.error is None]
    p, lo, hi = wilson(sum(r.score for r in ok), len(ok))
    print(json.dumps({"a": args.a + " +lookahead", "b": args.b or args.a, "games": len(ok), "score_rate": round(p, 4),
                      "ci95": [round(lo, 4), round(hi, 4)], "searched": look.decisions, "changed": look.changed,
                      "seconds": round(stats.seconds, 1), "errors": stats.errors}, indent=1))


if __name__ == "__main__":
    main()

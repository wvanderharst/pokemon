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

MCTS goes deeper: a tree search over both players' choices, as AlphaZero and
Leela do, adapted to simultaneous moves and chance. Each simulation starts from
a fresh copy of the battle (own random stream) and walks down the tree: at
every node each side that must decide picks among its candidates (the policy's
most likely actions) with its own PUCT statistics (decoupled UCT, the practical
choice for simultaneous-move games), both choices are played, and the battle
goes on to the next decision. Nodes are told apart by the moves played and by
what both sides may do next (pikapro's legal-choice masks), so different chance
outcomes (a KO or not) get different children. A new node is scored by the
network (win probability, from the searching side's view) and its candidates'
priors from the policy of the side that decides there. The root plays its most
visited candidate.

    python -m vgcbot.search --a ckpt:runs/meta/ppo/latest.pt --teams data/teams_tournament.packed --games 200
    python -m vgcbot.search --a ckpt:... --mode mcts --simulations 32
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .batcher import InferenceBatcher
from .branch import Option, Point, _forced_message, legal_turn, run_points
from .encoder import collate, encode_battle
from .policy import joint_logits, split_pair, to_torch
from .sim import Agent, _Match, make_agent


def expand(batcher: InferenceBatcher, obs_list: list[dict], k: int, absolute: bool = False):
    """For each observation: its k most likely pairs of actions (the best first), their
    priors (the policy's probabilities, renormalised over them; with `absolute`, as the
    policy gives them) and the win probability. One encoder pass."""
    if not obs_list:
        return []
    model = batcher.model
    n = len(obs_list)
    with torch.inference_mode(), batcher._autocast():
        obs = to_torch(collate(obs_list), batcher.device)
        h, mv = model.encode(obs)
        v = model.value(h).float()
        lj, _ = joint_logits(model, h, mv, obs)
        tv, ti = F.log_softmax(lj, -1).topk(k, -1)
        a1, a2 = split_pair(ti)
        jl, ja1, ja2 = tv.float().tolist(), a1.tolist(), a2.tolist()
    v = v.tolist()
    out = []
    for i in range(n):
        greedy = (ja1[i][0], ja2[i][0])  # the best pair
        seen, cands, lps = set(), [], []
        for lp, x, y in zip(jl[i], ja1[i], ja2[i]):
            if (x, y) in seen or lp < -1e8 or not legal_turn(obs_list[i], x, y):
                continue
            seen.add((x, y))
            cands.append((x, y))
            lps.append(lp)
            if len(cands) == k:
                break
        if not cands:
            cands, lps = [greedy], [0.0]
        if absolute:
            out.append((cands, np.exp(np.array(lps)), v[i]))
            continue
        prior = np.exp(np.array(lps) - max(lps))
        out.append((cands, prior / prior.sum(), v[i]))
    return out


def search_policy(q, prior, alpha: float = 0.002, beta: float = 0.02) -> np.ndarray:
    """What to play after a search, as Ataraxos does (Sokota et al. 2025): the policy that
    maximises <q, pi> - alpha KL(pi, uniform) - beta KL(pi, prior) over the candidates,
    pi ~ exp((q + beta log prior) / (alpha + beta)). A mix, not the best option: close
    scores share the probability (play that cannot be read), and the network's prior keeps
    noisy scores from pulling far from it. q: win probabilities; prior: the network's."""
    q = np.asarray(q, np.float64)
    lp = np.log(np.clip(np.asarray(prior, np.float64), 1e-12, None))
    z = (q + beta * lp) / (alpha + beta)
    z -= z.max()
    pi = np.exp(z)
    return pi / pi.sum()


def candidates(batcher: InferenceBatcher, obs_list: list[dict], k: int) -> list[list[tuple[int, int]]]:
    """For each observation, its k most likely joint actions, the greedy one first."""
    return [c for c, _, _ in expand(batcher, obs_list, k)]


_MOVE_NAMES: dict[int, str] | None = None


def describe(obs: dict, a: int, slot: int) -> str:
    """What a slot's action is, in words: "pass", "switch", or the move ("+mega" with it)."""
    global _MOVE_NAMES
    if _MOVE_NAMES is None:
        from .vocab import Vocab

        _MOVE_NAMES = {i: n for n, i in Vocab.load().moves.items()}
    if a == 0:
        return "pass"
    if a < 7:
        return "switch"
    g, m = (a - 7) // 20, ((a - 7) % 20) // 5
    k = int(obs["own_active_idx"][slot])
    name = _MOVE_NAMES.get(int(obs["moves"][k, m]), "?") if k >= 0 else "?"
    return name + ("+mega" if g == 1 else "")


def change_report(log: list[tuple[dict, tuple[int, int], tuple[int, int]]], top: int = 20) -> dict:
    """From (observation, network's choice, search's choice) per searched decision: which
    moves the search plays more or less often than the network would, and the commonest
    swaps (per slot; a change of target only is counted apart)."""
    from collections import Counter

    net, search, swaps = Counter(), Counter(), Counter()
    target_only = slots = 0
    for obs, g, c in log:
        for slot in (0, 1):
            dg, dc = describe(obs, g[slot], slot), describe(obs, c[slot], slot)
            if dg == "pass" and dc == "pass":
                continue
            slots += 1
            net[dg] += 1
            search[dc] += 1
            if g[slot] != c[slot]:
                if dg == dc:
                    target_only += 1
                else:
                    swaps[f"{dg} -> {dc}"] += 1
    moves = sorted(set(net) | set(search), key=lambda x: -(abs(search[x] - net[x])))
    return {
        "decisions": len(log), "slots": slots, "slots_changed": sum(swaps.values()), "target_only": target_only,
        "more_often": [[x, net[x], search[x]] for x in moves if search[x] > net[x]][:top],
        "less_often": [[x, net[x], search[x]] for x in moves if search[x] < net[x]][:top],
        "swaps": swaps.most_common(top),
    }


class Lookahead:
    """sim.play hook: searches the turn decisions of `agents` (neural) one turn ahead."""

    def __init__(self, agents: list[Agent], *, candidates: int = 4, playouts: int = 4, horizon: int = 1,
                 margin: float = 0.0, concurrency: int = 256, seed: int = 0, mix: tuple[float, float] | None = None):
        """mix: (alpha, beta) to play search_policy's mix; None plays the best option."""
        self.seats = {id(a): a for a in agents}
        self.k, self.playouts, self.horizon, self.margin = candidates, playouts, horizon, margin
        self.mix = mix
        self.concurrency = concurrency
        self.rng = random.Random(seed)
        self._models: dict[int, Agent] = {}
        self._todo: list[tuple[_Match, int, Point]] = []
        self.decisions = self.changed = 0
        self.copies = self.copy_errors = 0  # playout copies, and those that failed
        self.log: list = []  # (observation, network's choice, search's choice)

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
            for (m, s, p), (cands, prior, _) in zip(items, expand(batcher, [p.obs for _, _, p in items], self.k)):
                p.options = [Option("greedy" if j == 0 else f"c{j}", a1=a, a2=b) for j, (a, b) in enumerate(cands)]
                p.values = [[] for _ in p.options]
                p.prior = prior
                points.append((m, s, p))
        st = run_points([p for _, _, p in points if len(p.options) > 1], playouts=self.playouts,
                        horizon=self.horizon, preview_horizon=None, concurrency=self.concurrency,
                        seed=self.rng.randrange(2**31))
        self.copies += st.games
        self.copy_errors += st.errors
        for m, s, p in points:
            if not p.options:
                continue
            q = [np.mean(v) if v else -1.0 for v in p.values] if len(p.options) > 1 else [0.0]
            if self.mix is not None and len(q) > 1:
                pi = search_policy(q, p.prior, *self.mix)
                best = self.rng.choices(range(len(q)), weights=pi.tolist())[0]
            else:
                best = int(np.argmax(q))
                if q[best] < q[0] + self.margin:
                    best = 0
            self.decisions += 1
            self.changed += best != 0
            g, c = p.options[0], p.options[best]
            self.log.append((p.obs, (g.a1, g.a2), (c.a1, c.a2)))
            try:
                m.planned[s] = _forced_message(p.options[best], m.feeders[s].battle)
            except Exception:
                pass  # let the player decide


class _Side:
    """One side's statistics at a node: its candidates, their priors, visits and value sums
    (values from the searching side's view)."""

    __slots__ = ("cands", "prior", "n", "w")

    def __init__(self, cands, prior):
        self.cands, self.prior = cands, prior
        self.n = np.zeros(len(cands))
        self.w = np.zeros(len(cands))


class _Node:
    __slots__ = ("sides", "value", "children", "visits")

    def __init__(self, sides: list[_Side | None], value: float):
        self.sides, self.value, self.children, self.visits = sides, value, {}, 0


@dataclass
class _Sim:
    root: int
    match: _Match
    node: _Node
    path: list = field(default_factory=list)


def _signature(m: _Match) -> tuple:
    """What both sides may do next: tells chance outcomes apart (pikapro's masks, cheap)."""
    b = m.b
    return tuple((b.request_kind(s), np.packbits(b.action_mask(s)).tobytes()) for s in (0, 1))


class MCTS:
    """sim.play hook: searches the turn decisions of `agents` with a tree search over both
    sides' choices (see the module docstring)."""

    def __init__(self, agents: list[Agent], *, simulations: int = 32, candidates: int = 4, c_puct: float = 1.0,
                 max_depth: int = 6, concurrency: int = 256, seed: int = 0):
        self.seats = {id(a): a for a in agents}
        self.sims, self.k, self.c, self.max_depth = simulations, candidates, c_puct, max_depth
        self.concurrency = concurrency
        self.rng = random.Random(seed)
        self._models: dict[int, Agent] = {}
        self._todo: list[tuple[_Match, int, _Match]] = []
        self.decisions = self.changed = self.errors = 0
        self.depths: list[int] = []
        self.log: list = []

    _sampler = Lookahead._sampler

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
            # one guess of the opponent's back line for the whole tree: its nodes hold their actions
            self._todo.append((m, s, m.fork([me, me], respec_for=s)))

    # -- the tree ----------------------------------------------------------
    def _new_nodes(self, items: list[tuple[_Match, int]]) -> list[_Node]:
        """Nodes for battles (with the searching side): candidates and priors for each side
        that must decide, and the value from the searching side's view."""
        reqs = []  # (item index, side, obs)
        for j, (m, root_side) in enumerate(items):
            for s in (0, 1):
                f = m.feeders[s]
                if f.pending is not None and not f.battle.teampreview:
                    reqs.append((j, s, encode_battle(f.battle)))
        by_batcher: dict[int, list] = {}
        for r in reqs:
            by_batcher.setdefault(id(items[r[0]][0].agents[r[1]].batcher), []).append(r)
        results = {}
        for rs in by_batcher.values():
            bt = items[rs[0][0]][0].agents[rs[0][1]].batcher
            for (j, s, _), res in zip(rs, expand(bt, [r[2] for r in rs], self.k)):
                results[(j, s)] = res
        nodes = []
        for j, (m, root_side) in enumerate(items):
            sides: list[_Side | None] = [None, None]
            value = None
            for s in (0, 1):
                if (j, s) in results:
                    cands, prior, v = results[(j, s)]
                    sides[s] = _Side(cands, prior)
                    if s == root_side:
                        value = v
                    elif value is None:
                        value = 1.0 - v
            nodes.append(_Node(sides, 0.5 if value is None else value))
        return nodes

    def _select(self, node: _Node, s: int, root_side: int) -> int:
        st = node.sides[s]
        q = np.where(st.n > 0, st.w / np.maximum(st.n, 1), node.value)
        if s != root_side:
            q = 1.0 - q
        u = self.c * st.prior * np.sqrt(node.visits + 1) / (1 + st.n)
        return int(np.argmax(q + u))

    def _step(self, sim: _Sim, root_side: int) -> str:
        """One move down the tree: both sides' choices at sim.node, played until the next
        decision. Returns "leaf" (sim.node is now new), "deeper", "end" or "error"."""
        m, node = sim.match, sim.node
        choice = [None, None]
        for s in (0, 1):
            st = node.sides[s]
            f = m.feeders[s]
            if st is None or f.pending is None:
                continue
            a = self._select(node, s, root_side)
            choice[s] = a
            a1, a2 = st.cands[a]
            try:
                msg = _forced_message(Option("", a1=a1, a2=a2), f.battle)
                f.pending = None
                m.submit(s, msg, neural=False)
            except Exception:
                return "error"
            if m.retries[s] or m.error:
                return "error"
        sim.path.append((node, choice))
        for _ in range(4):  # until someone must decide (or the end)
            try:
                if not m.over and not m.resolved:
                    m.unstick()
                m.advance()
            except Exception:
                return "error"
            if m.over or any(f.pending is not None for f in m.feeders):
                break
        if m.over:
            return "end"
        key = (tuple(choice), _signature(m))
        child = node.children.get(key)
        if child is None or len(sim.path) >= self.max_depth:
            sim.key = key
            return "leaf" if child is None else "cut"
        sim.node = child
        return "deeper"

    @staticmethod
    def _backup(sim: _Sim, value: float) -> None:
        for node, choice in sim.path:
            node.visits += 1
            for s in (0, 1):
                if choice[s] is not None:
                    node.sides[s].n[choice[s]] += 1
                    node.sides[s].w[choice[s]] += value

    def after(self) -> None:
        if not self._todo:
            return
        todo, self._todo = self._todo, []
        roots = self._new_nodes([(snap, s) for _, s, snap in todo])
        for _ in range(self.sims):
            active = []
            for r, (_, s, snap) in enumerate(todo):
                if roots[r].sides[s] is None or len(roots[r].sides[s].cands) < 2:
                    continue
                try:
                    active.append(_Sim(r, snap.fork(seed=self.rng.randrange(2**31), respec_for=todo[r][1],
                                                    back=False), roots[r]))
                except Exception:
                    self.errors += 1
            while active:
                leaves, nxt = [], []
                for sim in active:
                    side = todo[sim.root][1]
                    st = self._step(sim, side)
                    if st == "deeper":
                        nxt.append(sim)
                    elif st == "end":
                        w = sim.match.b.winner
                        self._backup(sim, 0.5 if w not in (0, 1) else float(w == side))
                        self.depths.append(len(sim.path))
                    elif st in ("leaf", "cut"):
                        leaves.append(sim)
                    else:
                        self.errors += 1
                if leaves:
                    new = self._new_nodes([(sim.match, todo[sim.root][1]) for sim in leaves])
                    for sim, node in zip(leaves, new):
                        parent = sim.path[-1][0]
                        if sim.key not in parent.children:
                            parent.children[sim.key] = node
                        self._backup(sim, node.value)
                        self.depths.append(len(sim.path))
                active = nxt
        for r, (m, s, _) in enumerate(todo):
            st = roots[r].sides[s]
            if st is None:
                continue
            best = int(np.lexsort((-np.arange(len(st.n)), st.prior, st.n))[-1]) if st.n.sum() else 0
            self.decisions += 1
            self.changed += best != 0
            a1, a2 = st.cands[best]
            self.log.append((encode_battle(m.feeders[s].battle), st.cands[0], (a1, a2)))
            try:
                m.planned[s] = _forced_message(Option("", a1=a1, a2=a2), m.feeders[s].battle)
            except Exception:
                pass


def main(argv=None):
    from . import sim
    from .arena import pick_device, wilson
    from .teams import load_pool, split_pool

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="the bot that looks ahead: ckpt:<path>")
    ap.add_argument("--b", default=None, help="its opponent (default: the same bot without lookahead)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--mode", choices=["lookahead", "mcts", "counted"], default="lookahead")
    ap.add_argument("--opponent-options", type=int, default=8, help="counted: the opponent's likeliest pairs")
    ap.add_argument("--depth", type=int, default=1, help="counted: turns searched (1 or 2)")
    ap.add_argument("--candidates2", type=int, default=3, help="counted, depth 2: our pairs on the second turn")
    ap.add_argument("--opponent-options2", type=int, default=3, help="counted, depth 2: theirs on the second turn")
    ap.add_argument("--robust", action="store_true",
                    help="counted: choose as Xatu does (counted.Robust); its paper uses --candidates 6 --opponent-options 6")
    ap.add_argument("--reply", choices=["regret", "prior"], default="regret",
                    help="robust: their average reply, solved with regret matching+ or the network's guess")
    ap.add_argument("--cover", type=float, default=0.5, help="robust: weight of the worst plausible reply")
    ap.add_argument("--min-weight", type=float, default=0.02,
                    help="counted: opponent replies and outcomes less likely than this are not played")
    ap.add_argument("--simulations", type=int, default=32, help="mcts: simulations per decision")
    ap.add_argument("--c-puct", type=float, default=1.0, help="mcts: exploration weight")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--playouts", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=1, help="turns a playout goes on (0: to the end)")
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--mix", type=float, nargs=2, default=None, metavar=("ALPHA", "BETA"),
                    help="play a mix of the candidates (search_policy), e.g. 0.002 0.02, not the best one")
    ap.add_argument("--teams", default=None)
    ap.add_argument("--teams-split", choices=["holdout", "train", "all"], default="holdout")
    ap.add_argument("--holdout-teams", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--belief-model", default=None,
                    help="draw the opponent's hidden back line and spreads from this belief model "
                         "(vgcbot.belief_model) instead of uniformly")
    ap.add_argument("--report", default=None, help="write which moves the search changes (JSON) here")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    train, held = split_pool(load_pool(args.teams), args.holdout_teams)
    teams = sim.usable_teams({"holdout": held, "train": train, "all": train + held}[args.teams_split])
    a = sim._agent_from_spec(args.a, device, greedy=True)
    b = sim._agent_from_spec(args.b or args.a, device, greedy=True)  # a separate seat, even for the same bot
    if args.belief_model:
        from .belief_model import BeliefSampler, load_belief, set_belief_model

        set_belief_model(BeliefSampler(load_belief(args.belief_model, "cpu")))
    if args.mode == "counted":
        from .counted import CountedLookahead, Robust

        robust = Robust(cover=args.cover, reply=args.reply) if args.robust else None
        look = CountedLookahead([a], candidates=args.candidates, opponent_options=args.opponent_options,
                                depth=args.depth, candidates2=args.candidates2,
                                opponent_options2=args.opponent_options2, min_weight=args.min_weight,
                                margin=args.margin, seed=args.seed, mix=args.mix, robust=robust)
    elif args.mode == "mcts":
        look = MCTS([a], simulations=args.simulations, candidates=args.candidates, c_puct=args.c_puct, seed=args.seed)
    else:
        look = Lookahead([a], candidates=args.candidates, playouts=args.playouts, horizon=args.horizon or None,
                         margin=args.margin, concurrency=256, seed=args.seed, mix=args.mix)
    results, stats = sim.play([sim.Game(a, b, "lookahead") for _ in range(args.games)], teams,
                              concurrency=args.concurrency, seed=args.seed, hook=look)
    ok = [r for r in results if r.error is None]
    p, lo, hi = wilson(sum(r.score for r in ok), len(ok))
    extra = {}
    if args.mode == "mcts":
        extra = {"simulations": args.simulations, "search_errors": look.errors,
                 "mean_depth": round(float(np.mean(look.depths)), 2) if look.depths else None}
    elif args.mode == "counted":
        extra = {"robust": vars(robust) if robust else None, "depth": args.depth, "opponent_options": args.opponent_options, "min_weight": args.min_weight,
                 "copies": look.copies,
                 "copies_per_decision": round(look.copies / max(look.decisions, 1), 1)}
    else:
        extra = {"horizon": args.horizon, "playouts": args.playouts, "copies": look.copies,
                 "copy_errors": look.copy_errors}
    print(json.dumps({"a": f"{args.a} +{args.mode}", "b": args.b or args.a, "games": len(ok), "score_rate": round(p, 4),
                      "ci95": [round(lo, 4), round(hi, 4)], "searched": look.decisions, "changed": look.changed,
                      "seconds": round(stats.seconds, 1), "errors": stats.errors, **extra}, indent=1))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(change_report(look.log), fh, indent=1)


if __name__ == "__main__":
    main()

"""Branches of a battle: play one position several ways and compare.

Self-play learns a move from the games it happens to be played in, and the rest
of each game is noise on top of that move's effect: a Follow Me the policy
almost never picks is seen too rarely, and too noisily, to be learned. Here the
same position is played again from a copy (pikapro's fork, with its own random
stream, and copies of both sides' poke-env battles) once per option, a few times
each, and the options are compared on equal footing.

An option is a first decision for one side: the policy's own choice, a support
move it could use (Trick Room, Follow Me, Fake Out, ...), or at team preview the
policy's four with a benched support Pokémon brought in (or put in the lead).
After that decision both sides play on with their policies. A branch is scored
either at the end of the game (1 win, 0 loss) or after a few turns by the
network's own win probability (its value head): far cheaper, and less noisy,
since the rest of the game is not played out. Every position is a point;
its options' mean scores are the option values Q.

Used two ways:

* to measure (`python -m vgcbot.branch`): how much better or worse each forced
  option does than the policy's own choice, over many positions;
* to train (train_ppo --branch-frac): the points of a share of the learner's
  games become an extra loss that moves the policy, among the options tried,
  towards the better ones (vgcbot.train_ppo.branch_update).

    python -m vgcbot.branch --a ckpt:runs/meta/ppo/latest.pt --b ckpt:runs/base237.pt \\
        --teams data/teams_meta.packed --games 200 --playouts 8 --horizon end
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from poke_env.environment.doubles_env import DoublesEnv

from .actions import MOVE_START, N_ACTIONS, N_PICKS, joint_mask_np
from . import fast as fastobs
from .encoder import encode_battle
from .sim import Agent, SimStats, _Match, fast_obs, quiet
from .support import support_table
from .vocab import Vocab


@dataclass
class Option:
    """A first decision: a turn's two actions, or a team preview's four picks."""

    label: str  # "policy", a support move ("trickroom"), "bring:<move>" or "lead:<move>"
    a1: int = -1
    a2: int = -1
    picks: tuple[int, ...] = ()

    def key(self):
        return self.picks if self.picks else (self.a1, self.a2)


@dataclass
class Point:
    """A position to branch from: a copy of a battle that is never played on (each
    branch forks it again), the side whose decision it is, its observation, and
    the options with one score per branch played."""

    match: _Match
    side: int
    kind: str  # "turn" or "preview"
    obs: dict
    turn: int
    options: list[Option] = field(default_factory=list)
    values: list[list[float]] = field(default_factory=list)
    search: bool = False  # a search point: the options are the policy's most likely pairs
    prior: object = None  # Lookahead: the network's probabilities of the options


    def q(self) -> list[float | None]:
        return [float(np.mean(v)) if v else None for v in self.values]


# ------------------------------------------------------------- support moves
class Support:
    """Which support moves an observation's Pokémon have (vgcbot.support's table)."""

    def __init__(self, vocab: Vocab | None = None):
        vocab = vocab or Vocab.load()
        self.table, self.names = support_table(vocab)
        self._dex_names = {i: n for n, i in vocab.moves.items()}

    def name_of(self, move_id: int) -> str:
        return self.names.get(move_id) or self._dex_names.get(move_id, str(move_id))

    def _is(self, move_id: int) -> bool:
        return 0 <= move_id < len(self.table) and bool(self.table[move_id])

    def turn_moves(self, obs: dict, watched_only: bool = True) -> list[tuple[int, int, str]]:
        """(slot, move slot, name) for every support move an active Pokémon can use now."""
        out = []
        mask = obs["mask"]
        for s in (0, 1):
            k = int(obs["own_active_idx"][s])
            if k < 0:
                continue
            legal = mask[s, MOVE_START:N_ACTIONS].reshape(5, 4, 5).any(axis=(0, 2))
            for m in range(4):
                mid = int(obs["moves"][k, m])
                if legal[m] and self._is(mid) and (not watched_only or mid in self.names):
                    out.append((s, m, self.name_of(mid)))
        return out

    def team_moves(self, obs: dict, k: int) -> list[str]:
        """The watched support moves of our k-th Pokémon (team preview), Protect left out:
        nearly everyone has it, so it says nothing about whom to bring."""
        return [self.names[int(i)] for i in obs["moves"][k] if self.names.get(int(i), "protect") != "protect"]


def restrict(obs: dict, slot: int, move: int) -> dict:
    """The observation with slot `slot` allowed only move slot `move` (any target, with
    or without the gimmick): the network then picks the target and the partner's action."""
    mask = obs["mask"].copy()
    keep = np.zeros(N_ACTIONS, bool)
    for g in range(5):
        a = MOVE_START + 20 * g + 5 * move
        keep[a : a + 5] = True
    mask[slot] &= keep
    return {**obs, "mask": mask}


def legal_turn(obs: dict, a1: int, a2: int) -> bool:
    mask = obs["mask"]
    return bool(mask[0, a1]) and bool(joint_mask_np(mask[1], a1)[a2])


# ---------------------------------------------------------- picking points
class Brancher:
    """The hook for sim.play: picks the positions to branch from.

    In a share `frac` of the games where one of `seats` (agents) plays, it takes
    that agent's team preview (if one of its Pokémon has a support move other than
    Protect) and, with probability `p_turn` each, turns where an active Pokémon can
    use a support move (`p_turn * protect_weight` when that is only Protect), at
    most `max_turns` per game. Each is copied as a Point, played
    by non-recording copies of the agents, so branches leave no training data.
    """

    def __init__(self, seats: list[Agent], *, frac: float = 0.25, p_turn: float = 0.3, max_turns: int = 2,
                 preview: bool = True, protect_weight: float = 0.3, support: Support | None = None, seed: int = 0,
                 search_frac: float = 0.0, search_p: float = 0.0, search_max: int = 0):
        self.seats = {id(a) for a in seats}
        self.frac, self.p_turn, self.max_turns, self.preview = frac, p_turn, max_turns, preview
        self.protect_weight = protect_weight
        self.support = support or Support()
        # search points: in a share search_frac of the games, each turn decision of the
        # chosen side with a real choice is searched with chance search_p, at most search_max
        self.search_frac, self.search_p, self.search_max = search_frac, search_p, search_max
        self.rng = random.Random(seed)
        self.points: list[Point] = []
        self._games: dict[int, dict | None] = {}
        self._quiet: dict[int, Agent] = {}

    def _agents(self, m: _Match) -> list[Agent]:
        out = []
        for ag in m.agents:
            if id(ag) not in self._quiet:
                self._quiet[id(ag)] = quiet(ag)
            out.append(self._quiet[id(ag)])
        return out

    def __call__(self, i: int, m: _Match) -> None:
        if i not in self._games:
            sides = [s for s in (0, 1) if id(m.agents[s]) in self.seats]
            st = None
            if sides:
                branch = self.rng.random() < self.frac
                search = self.search_p > 0 and self.rng.random() < self.search_frac
                if branch or search:
                    st = {"side": self.rng.choice(sides), "turns": 0, "preview": not branch, "branch": branch,
                          "search": search, "searched": 0}
            self._games[i] = st
        st = self._games[i]
        if st is None:
            return
        s = st["side"]
        if m.fast[s]:  # a seat on the engine's own observation (vgcbot.fast)
            if not m.need[s] or m.over:
                return
            kind = m.b.request_kind(s)
            teampreview, force = kind == "team_preview", kind == "force_switch"

            def observe():
                return fastobs.strip(fast_obs(m, s))
        else:
            f = m.feeders[s]
            if f.pending is None:
                return
            b = f.battle
            teampreview, force = b.teampreview, any(b.force_switch)

            def observe():
                return encode_battle(b)
        if teampreview:
            if not self.preview or st["preview"]:
                return
            st["preview"] = True
            obs = observe()
            if not any(self.support.team_moves(obs, k) for k in range(6) if obs["preview_mask"][k]):
                return
            self.points.append(Point(m.fork(self._agents(m)), s, "preview", obs, 0))
            return
        if force:
            return
        obs = None
        if st["branch"] and st["turns"] < self.max_turns:
            obs = observe()
            moves = self.support.turn_moves(obs)
            if moves:
                p = self.p_turn if any(name != "protect" for _, _, name in moves) else self.p_turn * self.protect_weight
                if self.rng.random() < p:
                    st["turns"] += 1
                    self.points.append(Point(m.fork(self._agents(m)), s, "turn", obs, m.b.turn))
                    return
        if st["search"] and st["searched"] < self.search_max and self.rng.random() < self.search_p:
            obs = obs if obs is not None else observe()
            if int(obs["mask"][0].sum()) * int(obs["mask"][1].sum()) <= 1:
                return  # nothing to choose
            st["searched"] += 1
            self.points.append(Point(m.fork(self._agents(m)), s, "turn", obs, m.b.turn, search=True))

    def take(self) -> list[Point]:
        out, self.points = self.points, []
        self._games.clear()
        return out


# ---------------------------------------------------------- picking options
def choose_options(points: list[Point], k: int, support: Support, seed: int = 0, search_k: int = 3) -> None:
    """Fills each point's options: the policy's own choice and up to k-1 others.

    Turns: a support move an active Pokémon can use, the network choosing its
    target and the partner's action. Team preview: the policy's four with a
    benched support Pokémon swapped in (at a random place, so sometimes as a lead),
    or, when they are all brought, a back one moved to the lead.
    Search points: the policy's search_k most likely legal pairs ("top1" first).
    Points left with fewer than two options are dropped.
    """
    rng = random.Random(seed)
    requests: dict[int, list] = defaultdict(list)  # batcher -> (point, label, obs)
    previews: dict[int, list] = defaultdict(list)
    batchers = {}
    searched: dict[int, list] = defaultdict(list)
    for p in points:
        bt = p.match.agents[p.side].batcher
        if bt is None:
            raise ValueError("options need the network's policy on the branching side")
        batchers[id(bt)] = bt
        if p.search:
            searched[id(bt)].append(p)
        elif p.kind == "turn":
            requests[id(bt)].append((p, "policy", p.obs, None))
            moves = support.turn_moves(p.obs)
            rng.shuffle(moves)
            moves.sort(key=lambda x: x[2] == "protect")  # the rarer support moves first
            seen = set()
            for slot, m, name in moves:
                if len(seen) >= k - 1:
                    break
                if (slot, name) in seen:
                    continue
                seen.add((slot, name))
                requests[id(bt)].append((p, name, restrict(p.obs, slot, m), slot))
        else:
            previews[id(bt)].append(p)
    for key, reqs in requests.items():
        rows = batchers[key].act_batch([r[2] for r in reqs])
        for (p, label, obs, slot), (a1, a2, _, _) in zip(reqs, rows):
            if not legal_turn(p.obs, a1, a2) or not legal_turn(obs, a1, a2):
                continue  # the forced move left the partner nothing legal
            o = Option(label, a1=int(a1), a2=int(a2))
            if all(o.key() != q.key() for q in p.options):
                p.options.append(o)
    if searched:
        from .search import expand

        for key, ps in searched.items():
            for p, (cands, _, _) in zip(ps, expand(batchers[key], [p.obs for p in ps], search_k)):
                p.options = [Option(f"top{j + 1}", a1=int(a), a2=int(b)) for j, (a, b) in enumerate(cands)]
    for key, ps in previews.items():
        rows = batchers[key].preview_batch([p.obs for p in ps])
        for p, (picks, _, _) in zip(ps, rows):
            picks = [int(x) for x in picks]
            p.options.append(Option("policy", picks=tuple(picks)))
            team = [j for j in range(6) if p.obs["preview_mask"][j]]
            benched = [j for j in team if j not in picks and support.team_moves(p.obs, j)]
            back = [j for j in picks[2:] if support.team_moves(p.obs, j)]
            alts = []
            for j in benched:
                at = rng.randrange(N_PICKS)
                alt = list(picks)
                alt[at] = j
                alts.append(Option(("lead:" if at < 2 else "bring:") + support.team_moves(p.obs, j)[0], picks=tuple(alt)))
            for j in back:
                alt = list(picks)
                at, lead = alt.index(j), rng.randrange(2)
                alt[at], alt[lead] = alt[lead], alt[at]
                alts.append(Option("lead:" + support.team_moves(p.obs, j)[0], picks=tuple(alt)))
            rng.shuffle(alts)
            for o in alts[: k - 1]:
                if all(o.key() != q.key() for q in p.options):
                    p.options.append(o)
    points[:] = [p for p in points if len(p.options) >= 2]
    for p in points:
        p.values = [[] for _ in p.options]


# ---------------------------------------------------------- playing branches
@dataclass
class _Job:
    point: int
    option: int
    match: _Match
    side: int
    forced: Option | None
    until: int | None  # score with the value head at the side's first turn decision from this turn on
    value: float | None = None
    asked: bool = False


def _forced_message(o: Option, battle) -> str:
    if o.picks:
        team = list(battle.team.values())
        for i in o.picks:
            team[i]._selected_in_teampreview = True
        return "/team " + "".join(str(i + 1) for i in o.picks)
    return DoublesEnv.action_to_order(np.array([o.a1, o.a2]), battle, strict=True).message


def _fast_seat(j: int, job: "_Job", m: _Match, s: int, asks: dict, pending: dict) -> None:
    """run_points for a seat on the engine's own observation: the forced option, the
    value head at the horizon, or the network's choice (queued in `pending`)."""
    kind = m.b.request_kind(s)
    ag = m.agents[s]
    if s == job.side and job.forced is not None:
        o, job.forced = job.forced, None
        msg = fastobs.preview_choice(o.picks) if o.picks else fastobs.choice(fast_obs(m, s), o.a1, o.a2)
        m.need[s] = False
        try:
            m.resolved |= bool(m.b.submit(s, msg))
        except ValueError:
            m.error = "the forced choice was refused"
        return
    if (s == job.side and job.until is not None and kind not in ("team_preview", "force_switch")
            and m.b.turn >= job.until):
        asks[id(ag.batcher)].append((j, ag.batcher, fastobs.strip(fast_obs(m, s))))
        job.asked = True
        return
    m.need[s] = False
    pending[id(ag)]["preview" if kind == "team_preview" else "turn"].append((m, s, ag, fast_obs(m, s)))


def run_points(points: list[Point], *, playouts: int = 2, horizon: int | None = 2, preview_horizon: int | None = 3,
               concurrency: int = 256, seed: int = 0, search_playouts: int | None = None,
               search_horizon: int | None = 1) -> SimStats:
    """Plays every option of every point `playouts` times, each from its own fork
    (own random stream), and stores the scores in `point.values`.

    horizon: score a turn's branch at the branching side's first turn decision
    `horizon` turns later with its network's win probability (None: play to the
    end). preview_horizon: the same for team previews, counted from turn 0.
    A branch that ends sooner is scored by its result (1, 0, or 0.5 for a tie).
    Search points use search_playouts (default: playouts) and search_horizon.
    """
    import time
    from collections import deque

    t0 = time.perf_counter()
    rng = random.Random(seed)
    stats = SimStats()
    queue = deque()
    for pi, p in enumerate(points):
        h = preview_horizon if p.kind == "preview" else (search_horizon if p.search else horizon)
        if p.match.agents[p.side].batcher is None:
            h = None  # nothing to score with: play to the end
        n_play = (search_playouts or playouts) if p.search else playouts
        for oi in range(len(p.options)):
            for _ in range(n_play):
                queue.append((pi, oi, None if h is None else p.turn + h))
    live: dict[int, _Job] = {}
    n = 0

    while queue or live:
        while queue and len(live) < concurrency:
            pi, oi, until = queue.popleft()
            p = points[pi]
            try:
                m = p.match.fork(seed=rng.randrange(2**31), stats=stats, respec_for=p.side)
            except Exception:
                stats.errors += 1
                continue
            live[n] = _Job(pi, oi, m, p.side, p.options[oi], until)
            n += 1
        stats.rounds += 1
        pending: dict[int, dict[str, list]] = defaultdict(lambda: {"turn": [], "preview": []})
        asks: dict[int, list] = defaultdict(list)
        acted: set[int] = set()
        for j, job in live.items():
            m = job.match
            for s in (0, 1):
                if m.fast[s]:
                    if not m.need[s] or m.over or job.asked:
                        continue
                    acted.add(j)
                    try:
                        _fast_seat(j, job, m, s, asks, pending)
                    except Exception as e:
                        m.error = f"{type(e).__name__}: {e}"
                    continue
                f = m.feeders[s]
                if f.pending is None or m.over or job.asked:
                    continue
                acted.add(j)
                b = f.battle
                ag = m.agents[s]
                try:
                    if s == job.side and job.forced is not None:
                        message = _forced_message(job.forced, b)
                        job.forced = None
                        f.pending = None
                        m.submit(s, message, neural=False)
                        if m.retries[s]:
                            m.error = "the forced choice was refused"
                        continue
                    if (s == job.side and job.until is not None and not b.teampreview
                            and not any(b.force_switch) and m.b.turn >= job.until):
                        asks[id(ag.batcher)].append((j, ag.batcher, encode_battle(b)))
                        job.asked = True
                        continue
                    if ag.batcher is None:
                        m.submit(s, f.decide(), neural=False)
                    else:
                        f.pending = None
                        kind = "preview" if b.teampreview else "turn"
                        pending[id(ag)][kind].append((m, s, ag, encode_battle(b)))
                except Exception as e:
                    m.error = f"{type(e).__name__}: {e}"
        for items in asks.values():
            values = items[0][1].value_batch([it[2] for it in items])
            for (j, _, _), v in zip(items, values):
                live[j].value = float(v)
        for q in pending.values():
            for kind, items in q.items():
                if not items:
                    continue
                ag = items[0][2]
                obs = [fastobs.strip(it[3]) if it[0].fast[it[1]] else it[3] for it in items]
                if kind == "turn":
                    for (m, s, _, o), (a1, a2, logp, v) in zip(items, ag.batcher.act_batch(obs)):
                        if m.over:
                            continue
                        if m.fast[s]:
                            m.submit_fast(s, fastobs.choice(o, a1, a2))
                        else:
                            m.submit(s, ag.player.order_for(m.feeders[s].battle, o, a1, a2, logp, v).message, neural=True)
                else:
                    for (m, s, _, o), (picks, logp, v) in zip(items, ag.batcher.preview_batch(obs)):
                        if m.over:
                            continue
                        if m.fast[s]:
                            m.submit_fast(s, fastobs.preview_choice(picks))
                        else:
                            m.submit(s, ag.player.preview_message(m.feeders[s].battle, o, picks, logp, v), neural=True)
        for j, job in list(live.items()):
            m = job.match
            if not job.asked:
                try:
                    if not m.over and j not in acted and not m.resolved:
                        m.unstick()
                    m.advance()
                except Exception as e:
                    m.error = f"{type(e).__name__}: {e}"
            if job.asked or m.over:
                if job.value is None and m.error is None and m.b.over:
                    w = m.b.winner
                    job.value = 0.5 if w not in (0, 1) else float(w == job.side)
                if job.value is not None:
                    points[job.point].values[job.option].append(job.value)
                    stats.games += 1
                    stats.turns += m.b.turn
                else:
                    stats.errors += 1
                del live[j]
    stats.seconds = time.perf_counter() - t0
    return stats


# ---------------------------------------------------------------- results
def records(points: list[Point]) -> list[dict]:
    """Training data: per point, its observation, the options (their actions) and their Q."""
    out = []
    for p in points:
        rows = [(o, float(np.mean(v)), len(v)) for o, v in zip(p.options, p.values) if v]
        if len(rows) < 2:
            continue
        rec = {"kind": p.kind, "obs": p.obs, "search": p.search, "labels": [o.label for o, _, _ in rows],
               "q": np.array([q for _, q, _ in rows], np.float32), "n": np.array([c for _, _, c in rows], np.int64)}
        if p.kind == "turn":
            rec["a1"] = np.array([o.a1 for o, _, _ in rows], np.int64)
            rec["a2"] = np.array([o.a2 for o, _, _ in rows], np.int64)
        else:
            rec["picks"] = np.array([o.picks for o, _, _ in rows], np.int64)
        out.append(rec)
    return out


def advantages(recs: list[dict]) -> dict[str, list[float]]:
    """Per option label, Q(option) - Q(policy's own choice) at every point that has both."""
    out: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        if "policy" not in r["labels"]:
            continue
        base = r["q"][r["labels"].index("policy")]
        for label, q in zip(r["labels"], r["q"]):
            if label != "policy":
                out[f'{r["kind"]}:{label}'].append(float(q - base))
    return out


def summary(recs: list[dict]) -> dict[str, dict]:
    """Per option label: points, mean advantage over the policy's choice, its 95% interval,
    and how often the option did better."""
    out = {}
    for label, d in sorted(advantages(recs).items()):
        a = np.asarray(d)
        se = a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else float("nan")
        out[label] = {"points": len(a), "mean": round(float(a.mean()), 4),
                      "ci95": [round(float(a.mean() - 1.96 * se), 4), round(float(a.mean() + 1.96 * se), 4)],
                      "better": round(float((a > 0).mean()), 3)}
    return out


def branch_round(points: list[Point], *, k: int, playouts: int, horizon: int | None, preview_horizon: int | None,
                 concurrency: int, support: Support, seed: int, search_k: int = 3, search_playouts: int | None = None,
                 search_horizon: int | None = 1, search_mode: str = "sampled",
                 search_opponent: int = 8) -> tuple[list[dict], SimStats]:
    """choose_options, run_points and records, for a list of points. With search_mode
    "counted" the search points are scored by vgcbot.counted instead of playouts."""
    choose_options(points, k, support, seed, search_k=search_k)
    played = points
    if search_mode == "counted":
        searched = [p for p in points if p.search]
        played = [p for p in points if not p.search]
        count_points(searched, opponent_options=search_opponent, seed=seed + 2)
    stats = run_points(played, playouts=playouts, horizon=horizon, preview_horizon=preview_horizon,
                       concurrency=concurrency, seed=seed + 1, search_playouts=search_playouts,
                       search_horizon=search_horizon)
    return records(points), stats


def count_points(points: list[Point], *, opponent_options: int = 8, seed: int = 0) -> None:
    """Scores search points' options with vgcbot.counted (one turn): each option's value
    is its counted expectation against the opponent's likeliest replies."""
    from .counted import Counted

    groups: dict[int, list[Point]] = defaultdict(list)
    for p in points:
        groups[id(p.match.agents[p.side].batcher)].append(p)
    for ps in groups.values():
        me = ps[0].match.agents[ps[0].side]
        c = Counted(me.batcher, candidates=len(ps[0].options), opponent_options=opponent_options, seed=seed)
        nodes, keep = [], []
        for p in ps:
            try:
                nodes.append(c.node(p.match, p.side, p.match.agents[p.side]))
                keep.append(p)
            except Exception:
                p.values = [[] for _ in p.options]
        c.search(nodes, cands=[[(o.a1, o.a2) for o in p.options] for p in keep])
        for p, n in zip(keep, nodes):
            p.values = [[float(v)] if v >= 0 else [] for v in n.scores]


def parse_horizon(s: str) -> int | None:
    return None if s in ("end", "0", "none") else int(s)


def main(argv=None):
    from . import sim
    from .arena import pick_device
    from .teams import load_pool, split_pool

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="the bot whose decisions are branched: ckpt:<path>")
    ap.add_argument("--b", default=None, help="its opponent (ckpt:<path>, heuristic, random); default itself")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--playouts", type=int, default=8, help="branches per option")
    ap.add_argument("--options", type=int, default=3, help="options per point, the policy's own included")
    ap.add_argument("--horizon", default="end", help="turns before scoring with the value head, or 'end'")
    ap.add_argument("--preview-horizon", default="end")
    ap.add_argument("--turns", type=int, default=1, help="turn points per game")
    ap.add_argument("--turn-p", type=float, default=1.0, help="chance to branch at a turn where a support move can be used")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--teams", default=None)
    ap.add_argument("--teams-split", choices=["holdout", "train", "all"], default="holdout")
    ap.add_argument("--holdout-teams", type=int, default=50)
    ap.add_argument("--sample", action="store_true", help="sample the bots' actions instead of taking the best")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the summary (and every point's Q) as JSON here")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    train, held = split_pool(load_pool(args.teams), args.holdout_teams)
    teams = sim.usable_teams({"holdout": held, "train": train, "all": train + held}[args.teams_split])
    a = sim._agent_from_spec(args.a, device, not args.sample)
    b = a if args.b in (None, args.a) else sim._agent_from_spec(args.b, device, not args.sample)
    support = Support()
    brancher = Brancher([a], frac=1.0, p_turn=args.turn_p, max_turns=args.turns, preview=not args.no_preview,
                        support=support, seed=args.seed)
    results, _ = sim.play([sim.Game(a, b, "branch") for _ in range(args.games)], teams,
                          concurrency=args.concurrency, seed=args.seed, hook=brancher)
    points = brancher.take()
    recs, stats = branch_round(points, k=args.options, playouts=args.playouts, horizon=parse_horizon(args.horizon),
                               preview_horizon=parse_horizon(args.preview_horizon), concurrency=args.concurrency,
                               support=support, seed=args.seed)
    out = {"a": args.a, "b": args.b or args.a, "games": len(results), "points": len(recs),
           "playouts": args.playouts, "horizon": args.horizon, "preview_horizon": args.preview_horizon,
           "branches": stats.games, "branch_errors": stats.errors, "seconds": round(stats.seconds, 1),
           "advantage_over_policy": summary(recs)}
    print(json.dumps(out, indent=1))
    if args.out:
        out["points_q"] = [{"kind": r["kind"], "labels": r["labels"], "q": r["q"].round(4).tolist(),
                            "n": r["n"].tolist()} for r in recs]
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

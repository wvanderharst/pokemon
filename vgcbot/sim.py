"""Battles in-process on pikapro, instead of a Showdown server.

pikapro (https://github.com/spedr/pikapro-engine, MIT) is Pokémon Showdown's
battle simulator ported to Rust and checked against Showdown down to every
random number. Its `championsvgc` is the format we play,
gen9championsvgc2026regmd (Champions VGC Reg M-D).

Each side's client is a poke-env DoubleBattle that pikapro's Feeder keeps in
sync from that side's protocol lines and requests, as a websocket client is,
so the encoder, the opponent-action labels and the action layout are exactly
the ones used on a Showdown server, and a model trained here plays there.
What goes away: the Node server, the websockets and asyncio. Every network
decision of every live battle goes through the model in one forward pass per
round, which is the shape a GPU wants.

    python -m vgcbot.sim --a heuristic --b random --n 200
    python -m vgcbot.sim --a ckpt:runs/ppo/latest.pt --b heuristic --n 400
"""

from __future__ import annotations

import argparse
import copy
import io
import itertools
import json
import pickle
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pikapro
from pikapro.compat.poke_env import Feeder, choice_text
from pikapro.compat.poke_env.feeder import Decision
from pikapro.compat.poke_env.driver import _locked_move_targets, _stale_move_targets, _switch_names
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer

from . import fast as fastobs
from . import game
from .batcher import InferenceBatcher
from .damage import species_entry, to_id
from .encoder import encode_battle
from .player import NeuralPlayer, RecordingHeuristicPlayer

FORMAT = game.ENGINE_FORMAT  # pikapro's name for the rules we play
SHOWDOWN_FORMAT = game.SHOWDOWN_FORMAT
ROLES = ("p1", "p2")
MAX_RETRIES = 5
_FORKS = itertools.count(1)


@dataclass
class Agent:
    """Who plays a seat: a poke-env player, plus the batcher when it is the network
    (whose decisions are batched across battles; other players decide themselves)."""

    player: Player
    batcher: InferenceBatcher | None = None
    name: str = ""
    teams: list[str] | None = None  # the teams it brings, instead of the games' pool


def make_agent(kind: str, batcher: InferenceBatcher | None = None, *, record: bool = False, name: str = "") -> Agent:
    """kind: neural (needs batcher), teacher (the recording heuristic), heuristic or random."""
    common = dict(
        battle_format=SHOWDOWN_FORMAT,
        start_listening=False,
        accept_open_team_sheet=True,
        max_concurrent_battles=0,
        log_level=40,
    )
    if kind == "neural":
        if batcher is None:
            raise ValueError("a neural agent needs a batcher")
        return Agent(NeuralPlayer(batcher, record=record, **common), batcher, name or "neural")
    players = {"teacher": RecordingHeuristicPlayer, "heuristic": SimpleHeuristicsPlayer, "random": RandomPlayer}
    if kind not in players:
        raise ValueError(f"unknown agent kind {kind}")
    extra = {"record": record} if kind == "teacher" else {}
    return Agent(players[kind](**common, **extra), None, name or kind)


def quiet(agent: Agent) -> Agent:
    """The same player without recording: for battles that must leave no training
    data behind (branches of a battle). Shares the network, so it costs no memory."""
    if agent.batcher is not None:
        return make_agent("neural", agent.batcher, name=agent.name)
    if getattr(agent.player, "record", False):  # the recording teacher
        return make_agent("heuristic", name=agent.name)
    return agent


@lru_cache(maxsize=1 << 16)
def restricted(team: str) -> int:
    """How many restricted legendaries a packed team has: 0 in Scarlet/Violet's Regulation F, 1 in G."""
    n = 0
    for mon in team.split("]"):
        nick, species = mon.split("|")[:2]
        e = species_entry(to_id(species or nick))
        base = species_entry(to_id(e.get("baseSpecies") or species or nick))
        n += "Restricted Legendary" in (e.get("tags") or []) + (base.get("tags") or [])
    return n


def usable_teams(teams: list[str]) -> list[str]:
    """The teams pikapro can load (it lacks Furfrou's cosmetic trims, e.g. FurfrouStar)."""
    out = []
    for t in teams:
        try:
            pikapro.Battle(FORMAT, [t, t], seed=0)
        except ValueError:
            continue
        out.append(t)
    return out


@dataclass
class Game:
    """One battle to play: `a` against `b`. `label` groups results (e.g. the opponent kind)."""

    a: Agent
    b: Agent
    label: str = ""


@dataclass
class GameResult:
    label: str
    a_side: int  # 0 if `a` played p1
    winner: int | None  # 0 = a won, 1 = b won, None = tie or no result
    turns: int
    error: str | None = None
    teams: tuple[str, str] | None = None  # the p1 and p2 teams

    @property
    def score(self) -> float:
        """a's score: 1 win, 0 loss, 0.5 tie."""
        return 0.5 if self.winner is None else float(self.winner == 0)


@dataclass
class SimStats:
    seconds: float = 0.0
    games: int = 0
    turns: int = 0
    rounds: int = 0
    forward_passes: int = 0
    neural_decisions: int = 0
    rejected: int = 0
    fallbacks: int = 0
    stalls: int = 0
    errors: int = 0
    quirks: dict[str, int] = field(default_factory=dict)

    @property
    def games_per_second(self) -> float:
        return self.games / self.seconds if self.seconds > 0 else 0.0

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()}
        d["seconds"] = round(self.seconds, 2)
        d["games_per_second"] = round(self.games_per_second, 1)
        d["mean_batch"] = round(self.neural_decisions / max(self.forward_passes, 1), 1)
        return d


class _Quirks:
    """What pikapro's driver helpers count quirks on."""

    def __init__(self, sink: dict[str, int]):
        self.quirks = sink


class _Match:
    def __init__(self, game: Game, a_side: int, teams: list[str], seed: int, stats: SimStats, fast: bool = False):
        self.game = game
        self.a_side = a_side
        self.teams = list(teams)
        self.agents = [game.a, game.b] if a_side == 0 else [game.b, game.a]
        self.stats = stats
        self.b = pikapro.Battle(FORMAT, teams, seed=seed, players=list(ROLES))
        # A network seat with `fast` reads its observation from the engine (vgcbot.fast, in
        # Rust) and keeps no poke-env battle; the others are poke-env players fed by a Feeder.
        self.fast = [fast and self.agents[s].batcher is not None for s in (0, 1)]
        self.need = [False, False]  # fast seats: a choice is owed
        self.trackers: dict = {}  # fast seats: vgcbot.belief trackers reading the engine's log
        self.tag = f"{SHOWDOWN_FORMAT}-fast{next(_FORKS)}"
        self.feeders = [
            None if self.fast[s] else Feeder(FORMAT, s, player=self.agents[s].player, username=ROLES[s]) for s in (0, 1)
        ]
        self.start = 0
        self.retries = [0, 0]
        self.resolved = False
        self.error: str | None = None
        self.frozen = None  # freeze()'s packed battles
        self.planned: dict[int, str] = {}  # side -> a choice decided before the round (vgcbot.search)
        self._update(first=True)
        self._requests()
        if self.b.request_kind(0) == "team_preview":  # both accept open team sheets, as in VGC
            lines = self.b.open_team_sheets()
            for f in self.feeders:
                if f is not None:
                    f.receive(lines)
        self._owed()

    @property
    def over(self) -> bool:
        return self.error is not None or self.b.over

    def freeze(self) -> None:
        """Pack the clients' battles once, for many forks of a match that is not played on:
        unpacking is several times faster than copying."""
        out = []
        for f in self.feeders:
            if f is None:
                out.append(None)
                continue
            shared = {id(f.player): "player", id(f.logger): "logger"}
            buf = io.BytesIO()
            pk = pickle.Pickler(buf, protocol=pickle.HIGHEST_PROTOCOL)
            pk.persistent_id = lambda o, shared=shared: shared.get(id(o))
            pk.dump(f)
            out.append(buf.getvalue())
        self.frozen = out

    def _unpack(self, s: int, player):
        f = self.feeders[s]
        up = pickle.Unpickler(io.BytesIO(self.frozen[s]))
        up.persistent_load = {"player": player, "logger": f.logger}.__getitem__
        return up.load()

    def fork(self, agents: list[Agent] | None = None, seed: int | None = None, stats: SimStats | None = None,
             respec_for: int | None = None, back: bool = True, fast: bool = False) -> "_Match":
        """A copy of this battle that goes on separately: the engine forked (with `seed`,
        its own future randomness; without, the same future) and both clients' poke-env
        battles copied. `agents` (per side) play the copy; by default the same ones.

        respec_for: the side searching in the copy. Its opponent's stat spreads (which
        it cannot see) are drawn from its belief (vgcbot.belief) instead of kept, so a
        search scores its options without knowing them (see respec_opponents).
        back: with respec_for, also guess the opponent's unseen back Pokémon
        (guess_back); False keeps this battle's, e.g. one guess for a whole search tree.
        fast: the copy has no poke-env battles, both seats read the engine (vgcbot.fast).

        Fork between rounds (no choice submitted yet this round) so every side that has
        to decide still can."""
        if fast:
            for s in (0, 1):
                engine_belief(self, s)
        new = object.__new__(_Match)
        new.__dict__.update(self.__dict__)
        new.agents = list(agents) if agents is not None else list(self.agents)
        new.stats = stats if stats is not None else self.stats
        new.b = self.b.fork() if seed is None else self.b.fork(seed=seed)
        new.retries = list(self.retries)
        new.planned = {}
        new.need = list(self.need)
        new.frozen = None
        new.trackers = {k: t.copy() for k, t in self.trackers.items()}
        new.tag = f"{self.tag}-fork{next(_FORKS)}"
        if fast:
            new.fast, new.feeders = [True, True], [None, None]
            new._owed()
        if respec_for is not None:
            respec_opponents(new, respec_for, seed, back=back)
        if fast:
            return new
        new.feeders = []
        for s, f in enumerate(self.feeders):
            if f is None:
                new.feeders.append(None)
                continue
            # everything is copied but what is not battle state: the player and the logger
            player = new.agents[s].player
            g = (self._unpack(s, player) if self.frozen is not None
                 else copy.deepcopy(f, {id(f.player): player, id(f.logger): f.logger}))
            g.battle_tag = f"{f.battle_tag}-fork{next(_FORKS)}"
            g.battle._battle_tag = g.battle_tag
            new.feeders.append(g)
        return new

    def _update(self, first: bool = False) -> None:
        n = self.b.event_count
        for s in (0, 1):
            if self.feeders[s] is None:
                continue
            lines = self.b.log(ROLES[s], self.start)
            if first:
                lines = self.b.header() + lines
            self.feeders[s].receive(lines)
        self.start = n

    def _requests(self) -> None:
        for s in (0, 1):
            if self.feeders[s] is not None:
                self.feeders[s].receive_request(self.b.request_json(s))

    def _owed(self) -> None:
        for s in (0, 1):
            if self.fast[s]:
                self.need[s] = not self.b.over and self.b.request_kind(s) != "wait"

    def step_tag(self, s: int) -> str:
        return f"{self.tag}-{s}"

    def record(self, s: int, step: dict) -> None:
        player = self.agents[s].player
        if getattr(player, "record", False):
            player._steps.setdefault(self.step_tag(s), []).append(step)

    def submit_fast(self, s: int, choice: str, recorded: bool = True) -> None:
        """A fast seat's choice. The engine refusing it (which the parity tests say it
        shouldn't) costs the step `recorded` for it and plays `default` instead."""
        self.need[s] = False
        try:
            self.resolved |= bool(self.b.submit(s, choice))
        except ValueError:
            self.stats.rejected += 1
            self.stats.fallbacks += 1
            steps = getattr(self.agents[s].player, "_steps", {}).get(self.step_tag(s))
            if steps and recorded:
                steps.pop()
            self.resolved |= bool(self.b.submit(s, "default"))

    def finish_fast(self) -> None:
        """A finished battle's episode for each recording fast seat, as NeuralPlayer's
        _battle_finished_callback writes it."""
        for s in (0, 1):
            if not self.fast[s]:
                continue
            player = self.agents[s].player
            steps = getattr(player, "_steps", {}).pop(self.step_tag(s), [])
            if not getattr(player, "record", False) or not steps or self.error is not None:
                continue
            w = self.b.winner
            reward = 0.5 if w not in (0, 1) else float(w == s)
            fastobs.opponent_labels(self.b, s, steps)
            final = fastobs.observe(self.b, s)
            player.episodes.append({"steps": steps, "reward": reward, "final_phi": fastobs.potential(final), "opponent": ROLES[1 - s],
                                    "against": self.game.label})

    def advance(self) -> None:
        """After a round: show both sides what happened and their new requests."""
        if self.resolved and self.error is None:
            self.resolved = False
            self._update()
            if not self.b.over:
                self._requests()
            self._owed()

    def submit(self, s: int, message: str, neural: bool) -> None:
        choice = choice_text(message)
        if choice is None:  # /forfeit
            self.b.forfeit(s)
            self.resolved = True
            return
        if choice == "":
            self.stats.fallbacks += 1
            choice = "default"
        else:
            f = self.feeders[s]
            q = _Quirks(self.stats.quirks)
            choice = _locked_move_targets(choice, f.battle.last_request, q)
            choice = _stale_move_targets(choice, f.battle.last_request, q)
            choice = _switch_names(choice, f.battle.last_request, self.b, s, q)
        try:
            self.resolved |= bool(self.b.submit(s, choice))
            self.retries[s] = 0
        except ValueError as e:
            message = str(e)
            self.stats.rejected += 1
            self.retries[s] += 1
            if neural:
                self.agents[s].player.drop_last_step(self.feeders[s].battle)
            if self.retries[s] > MAX_RETRIES:
                self.stats.fallbacks += 1
                self.feeders[s].pending = None
                self.resolved |= bool(self.b.submit(s, "default"))
                return
            self.feeders[s].receive_error(message)
            if message.startswith("[Unavailable choice]"):
                self.feeders[s].receive_request(self.b.request_json(s))
            elif self.feeders[s].pending is None:
                self.feeders[s].pending = Decision()  # ask again

    def unstick(self) -> None:
        """No one had a decision but the battle waits: answer with `default`, as pikapro's driver does."""
        self.stats.stalls += 1
        for s in (0, 1):
            if self.b.request_kind(s) != "wait":
                self.stats.fallbacks += 1
                if self.b.submit(s, "default"):
                    self.resolved = True
                    break

    def forget(self) -> None:
        """Drop what the players recorded of a battle that failed (no result to learn from)."""
        for s in (0, 1):
            tag = self.step_tag(s) if self.feeders[s] is None else self.feeders[s].battle.battle_tag
            for store in ("_steps", "_pending"):
                getattr(self.agents[s].player, store, {}).pop(tag, None)

    def result(self) -> GameResult:
        winner = None
        if self.error is None and self.b.over and self.b.winner in (0, 1):
            winner = 0 if self.b.winner == self.a_side else 1
        return GameResult(self.game.label, self.a_side, winner, self.b.turn, self.error, tuple(self.teams))


def belief_of(m: "_Match", side: int):
    """`side`'s belief tracker in `m` (vgcbot.belief.Tracker), up to date."""
    from .belief import engine_tracker, tracker_for

    f = m.feeders[side]
    return engine_tracker(m.trackers, m.b, side) if f is None else tracker_for(f.battle)


def seen_species(m: "_Match", side: int) -> set[str]:
    """The base species of the opponent's Pokémon that `side` has seen on the field."""
    from .belief import base_species

    tag = ROLES[1 - side]
    out = set()
    for line in m.b.log(ROLES[side], 0):
        p = line.split("|")
        if len(p) > 3 and p[1] in ("switch", "drag", "replace", "detailschange") and p[2].startswith(tag):
            out.add(base_species(p[3].split(",")[0].strip()))
    return out


def guess_back(m: "_Match", side: int, rng: np.random.Generator) -> int:
    """In `m` (a copy), puts in place of the opponent's brought Pokémon that `side` has
    not seen yet a guess: as many drawn from the opponent's team sheet among those not
    seen, so which ones they brought is no longer the real battle's. Returns how many
    changed."""
    from .belief import base_species

    if not hasattr(m.b, "swap_member"):
        return 0  # an engine built before swap_member: the copy keeps the real back
    opp = 1 - side
    sheet = [base_species(x) for x in m.b.sheet_species(opp)]
    seen = seen_species(m, side)
    team = m.b.state().sides[opp].team
    hidden = [mon.id for mon in team if base_species(mon.species) not in seen and mon.hp > 0]
    pool = [i for i, sp in enumerate(sheet) if sp not in seen]
    if not hidden or len(pool) <= len(hidden):
        return 0
    from .belief_model import get_belief_model

    bm = get_belief_model()
    if bm is not None:  # the learned odds of each one being in the back
        names, p_back, _ = bm.predict(m, side)
        chance = {sp: float(p) for sp, p in zip(names, p_back) if sp is not None}
        chosen = set(bm.pick_back([sheet[i] for i in pool], len(hidden), chance, rng))
        pick = {i for i in pool if sheet[i] in chosen}
    else:
        pick = set(int(x) for x in rng.choice(pool, size=len(hidden), replace=False))
    outs = [i for i in hidden if i not in pick]
    ins = [i for i in sorted(pick) if i not in hidden]
    changed = 0
    for out, new in zip(outs, ins):
        changed += bool(m.b.swap_member(opp, out, new))
    return changed


def respec_opponents(m: "_Match", side: int, seed: int | None = None, back: bool = True) -> None:
    """Hides from a copy what `side` cannot see of its opponent: which Pokémon they
    brought and have not shown (guess_back), and every Pokémon's stat spread and
    nature, drawn from what `side` still thinks possible for it. The engine keeps HP
    fractions, so all `side` sees stays the same; what it cannot see is now a guess,
    as in the real battle."""
    from .belief import base_species

    if not hasattr(m.b, "respec"):
        return  # an engine built before respec: the copy keeps the real spreads
    from .belief_model import get_belief_model

    rng = np.random.default_rng(seed)
    bm = get_belief_model()
    # the learned odds, read before the back line changes (they are the real battle's view)
    learned = None
    if bm is not None:
        names, _, probs = bm.predict(m, side)
        learned = {sp: probs[k] for k, sp in enumerate(names) if sp is not None}
    if back:  # off for a copy of a copy whose back line is already a guess (MCTS's tree)
        guess_back(m, side, rng)
    belief = belief_of(m, side)
    opp = 1 - side
    for mon in m.b.state().sides[opp].team:
        b = base_species(mon.species)
        if learned is not None and b in learned:
            sp, nature = bm.sample_spread(belief.possible(b), learned[b], rng)
        else:
            sp, nature = belief.sample(b, rng)
        m.b.respec(opp, mon.id, sp, nature)


def engine_belief(m: "_Match", s: int):
    """Seat `s`'s tracker on the engine's log, also where the seat is a poke-env player. A new
    one first sees team preview: a battle's first look tells it what everyone holds."""
    from .belief import derive, engine_tracker

    if s not in m.trackers and m.b.turn > 0:
        start = pikapro.Battle(FORMAT, m.teams, seed=0, players=list(ROLES))
        derive(fastobs.observe(start, s), engine_tracker(m.trackers, start, s))
    return engine_tracker(m.trackers, m.b, s)


def fast_obs(m: "_Match", s: int) -> dict:
    """A fast seat's observation: the engine's (vgcbot.fast) with est_x and dmg_x from its log."""
    from .belief import derive

    return derive(fastobs.observe(m.b, s), engine_belief(m, s))


def play(
    games: list[Game],
    teams: list[str],
    *,
    concurrency: int = 128,
    seed: int = 0,
    teams_b: list[str] | None = None,
    hook=None,
    fast: bool | None = None,
) -> tuple[list[GameResult], SimStats]:
    """Plays every game, `concurrency` at a time, and returns their results in order.

    Teams: `a` draws from `teams`, `b` from `teams_b` (default: the same pool);
    an agent with its own `teams` brings those.
    Game i uses battle seed `seed + i`; `a` plays p1 in even games and p2 in odd ones.
    `hook(i, match)`, if given, sees every live battle at the start of every round,
    before anyone decides (vgcbot.branch forks battles there); then `hook.after()`,
    if it has one, runs once. A choice it leaves in `match.planned[side]` is played
    instead of asking that side's player (vgcbot.search decides there).
    """
    rng = random.Random(seed)
    stats = SimStats()
    # Network seats read the engine's own observation when pikapro has it (vgcbot.fast);
    # not under a hook that reads the poke-env battles (branching; `hook.fast` says it doesn't).
    if fast is None:
        fast = (hook is None or getattr(hook, "fast", False)) and fastobs.available()
    results: list[GameResult | None] = [None] * len(games)
    queue = list(range(len(games)))[::-1]
    live: dict[int, _Match] = {}
    batchers: dict[int, InferenceBatcher] = {}
    for g in games:
        for ag in (g.a, g.b):
            if ag.batcher is not None:
                batchers[id(ag.batcher)] = ag.batcher
    passes0 = {k: (b.stats.forward_passes, b.stats.decisions) for k, b in batchers.items()}
    t0 = time.perf_counter()

    def start(i: int) -> None:
        a_side = i % 2
        pair = [rng.choice(games[i].a.teams or teams), rng.choice(games[i].b.teams or teams_b or teams)]
        if game.TERA:  # Regulation F against F, G against G
            r, other = restricted(pair[0]), games[i].b.teams or teams_b or teams
            if restricted(pair[1]) != r and (same := [t for t in other if restricted(t) == r]):
                pair[1] = rng.choice(same)
        if a_side == 1:
            pair.reverse()
        try:
            live[i] = _Match(games[i], a_side, pair, seed + i, stats, fast=fast)
        except Exception as e:  # an engine or poke-env failure ends only this game
            stats.errors += 1
            results[i] = GameResult(games[i].label, a_side, None, 0, f"{type(e).__name__}: {e}")

    while queue or live:
        while queue and len(live) < concurrency:
            start(queue.pop())
        stats.rounds += 1
        if hook is not None:
            for i, m in live.items():
                if not m.over:
                    hook(i, m)
            if hasattr(hook, "after"):
                hook.after()
        # 1. every seat that must decide: built-in players now, the network batched
        pending: dict[int, dict[str, list]] = defaultdict(lambda: {"turn": [], "preview": []})
        acted: set[int] = set()
        for i, m in live.items():
            for s in (0, 1):
                if m.fast[s]:
                    if m.need[s] and not m.over:
                        acted.add(i)
                        m.need[s] = False
                        if s in m.planned:
                            m.submit_fast(s, m.planned.pop(s), recorded=False)
                            continue
                        kind = "preview" if m.b.request_kind(s) == "team_preview" else "turn"
                        ag = m.agents[s]
                        try:
                            pending[id(ag)][kind].append((m, s, ag, fast_obs(m, s)))
                        except Exception as e:
                            m.error = f"{type(e).__name__}: {e}"
                    continue
                f = m.feeders[s]
                if f.pending is None or m.over:
                    continue
                acted.add(i)
                ag = m.agents[s]
                try:
                    if s in m.planned:
                        f.pending = None
                        m.submit(s, m.planned.pop(s), neural=False)
                    elif ag.batcher is None:
                        m.submit(s, f.decide(), neural=False)
                    else:
                        f.pending = None
                        kind = "preview" if f.battle.teampreview else "turn"
                        pending[id(ag)][kind].append((m, s, ag, encode_battle(f.battle)))
                except Exception as e:
                    m.error = f"{type(e).__name__}: {e}"
        for q in pending.values():
            for kind, items in q.items():
                if not items:
                    continue
                ag = items[0][2]
                obs = [fastobs.strip(it[3]) if it[0].fast[it[1]] else it[3] for it in items]
                if kind == "turn":
                    rows = ag.batcher.act_batch(obs)
                    for (m, s, _, o), x, (a1, a2, logp, v) in zip(items, obs, rows):
                        if m.over:
                            continue
                        if m.fast[s]:
                            m.record(s, {
                                "kind": "turn", "obs": x, "a1": a1, "a2": a2, "logp": logp, "value": v,
                                "phi": fastobs.potential(x), "turn": m.b.turn,
                                "force": m.b.request_kind(s) == "force_switch",
                            })
                            m.submit_fast(s, fastobs.choice(o, a1, a2))
                            continue
                        order = ag.player.order_for(m.feeders[s].battle, o, a1, a2, logp, v)
                        m.submit(s, order.message, neural=True)
                else:
                    rows = ag.batcher.preview_batch(obs)
                    for (m, s, _, o), x, (picks, logp, v) in zip(items, obs, rows):
                        if m.over:
                            continue
                        if m.fast[s]:
                            m.record(s, {"kind": "preview", "obs": x, "picks": picks, "logp": logp, "value": v, "phi": fastobs.potential(x)})
                            m.submit_fast(s, fastobs.preview_choice(picks))
                            continue
                        m.submit(s, ag.player.preview_message(m.feeders[s].battle, o, picks, logp, v), neural=True)
        # 2. resolve, then retire finished battles
        for i, m in list(live.items()):
            try:
                if not m.over and i not in acted and not m.resolved:
                    m.unstick()
                m.advance()
            except Exception as e:
                m.error = f"{type(e).__name__}: {e}"
            if m.over:
                if m.error is not None:
                    stats.errors += 1
                    m.forget()
                else:
                    m.finish_fast()
                results[i] = m.result()
                stats.games += 1
                stats.turns += m.b.turn
                for f in m.feeders:
                    if f is None:
                        continue
                    for k, v in f.quirks.items():
                        stats.quirks[k] = stats.quirks.get(k, 0) + v
                del live[i]
    stats.seconds = time.perf_counter() - t0
    for k, b in batchers.items():
        stats.forward_passes += b.stats.forward_passes - passes0[k][0]
        stats.neural_decisions += b.stats.decisions - passes0[k][1]
    return [r for r in results if r is not None], stats


def mixed_games(mix: dict[str, float], n: int, learner: Agent, past, builtin: dict[str, Agent]) -> list[Game]:
    """`n` games of `learner` against opponents drawn from `mix` ({kind: weight}):
    "self" (itself, both seats), "past" (`past()`: a frozen snapshot, or None
    while there is none, which plays itself instead) or a built-in kind
    ("heuristic", "random"; created once in `builtin`). Labels are the kinds."""
    kinds = list(mix)
    weights = [mix[k] for k in kinds]
    games = []
    for _ in range(n):
        kind = random.choices(kinds, weights=weights)[0]
        opp = past() if kind == "past" else None
        if kind == "past" and opp is None:
            kind = "self"
        if kind == "self":
            opp = learner
        elif kind != "past":
            if kind not in builtin:
                builtin[kind] = make_agent(kind)
            opp = builtin[kind]
        games.append(Game(learner, opp, kind))
    return games


def win_rate(results: list[GameResult]) -> dict[str, tuple[float, int]]:
    """a's score rate and game count, per label."""
    acc: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r.error is None:
            acc[r.label].append(r.score)
    return {k: (sum(v) / len(v), len(v)) for k, v in acc.items()}


def _agent_from_spec(spec: str, device, greedy: bool) -> Agent:
    if spec.startswith("ckpt:"):
        from .model import load_checkpoint

        model, _ = load_checkpoint(spec[5:], device)
        return make_agent("neural", InferenceBatcher(model, greedy=greedy), name=spec)
    return make_agent(spec)


def main(argv=None):
    from .arena import pick_device, wilson
    from .teams import load_pool, split_pool

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="heuristic", help="ckpt:<path>, heuristic, random or teacher")
    ap.add_argument("--b", default="random")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--teams", default=None)
    ap.add_argument("--teams-split", choices=["holdout", "train", "all"], default="holdout")
    ap.add_argument("--holdout-teams", type=int, default=50)
    ap.add_argument("--sample", action="store_true", help="sample the network's actions instead of taking the best")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    train, held = split_pool(load_pool(args.teams), args.holdout_teams)
    teams = usable_teams({"holdout": held, "train": train, "all": train + held}[args.teams_split])
    a = _agent_from_spec(args.a, device, not args.sample)
    b = a if args.b == args.a else _agent_from_spec(args.b, device, not args.sample)
    results, stats = play([Game(a, b, args.b) for _ in range(args.n)], teams, concurrency=args.concurrency, seed=args.seed)
    wins = sum(r.score for r in results if r.error is None)
    n = sum(1 for r in results if r.error is None)
    p, lo, hi = wilson(wins, n)
    print(json.dumps({"a": args.a, "b": args.b, "games": n, "score_rate": round(p, 4), "ci95": [round(lo, 4), round(hi, 4)], **stats.summary()}, indent=1))


if __name__ == "__main__":
    main()

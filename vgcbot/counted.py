"""Search that counts chance instead of sampling it.

In a turn, what changes the game is which Pokémon faint. Everything else is chosen:
a Pokémon that survives acts, whether at 40% or 55% HP. So instead of playing a turn
out many times with random dice (vgcbot.search.Lookahead), this plays each pairing
of our choice and the opponent's a handful of times, once per outcome that matters,
and weighs each by its exact probability:

1. Our `candidates` most likely pairs of actions (the policy's), and the opponent's
   `opponent_options` most likely pairs with their probabilities (the network's
   policy for the opponent's seat, read in a copy where the opponent's hidden stat
   spreads are a guess, so nothing is peeked at). Both choose at once, so the
   opponent's options are the same for each of our candidates.
2. Each pairing is played once in a copy under a fate (pikapro's
   `Battle.set_fate`): median damage rolls, no random critical hits, every move
   hits, no secondary effect below 100%. That shows which moves hit which Pokémon.
3. For every Pokémon hit, the damage calculator (vgcbot.damage) counts the chance
   that the hits knock it out: over the 16 damage rolls of each hit and the stat
   lines still possible for both sides (vgcbot.belief), times the moves' accuracy.
   Above 97% it faints, below 3% it survives; in between (at most `uncertain`
   Pokémon per pairing, those nearest even) the copy is played twice, the fate
   forcing it to faint in one and survive in the other, weighted by the chance.
4. Each outcome is scored by the network's win probability at the searching side's
   next turn decision, or (`depth` 2) searched again the same way with
   `candidates2` x `opponent_options2`, our best candidate's score taken.

A candidate's score is the sum over the opponent's options (by probability) and the
outcomes (by chance) of those scores. The greedy candidate is kept unless another
beats it by `margin`.

With a `Robust` rule the pairings are read as a matrix game instead (Xatu, arXiv 2612.20094):
the opponent's reply mix is solved with regret matching+, and each candidate is scored
half by its average against that mix and half by its worst case over the replies the
network finds plausible.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

import numpy as np

from . import belief as B
from . import damage as D
from .batcher import InferenceBatcher
from .branch import Option, _forced_message
from .encoder import encode_battle
from .search import expand
from .sim import ROLES, Agent, _Match, belief_of, make_agent

LOW, HIGH = 0.03, 0.97


@dataclass(frozen=True)
class Robust:
    """How to choose from the table of pairings (defaults: Xatu's)."""
    cover: float = 0.5  # weight of the worst plausible reply; the rest is the average reply
    plausible: float = 0.2  # a reply counts as plausible from this share of the likeliest one's probability
    reply: str = "regret"  # the average reply: "regret" (regret matching+) or "prior" (the network's guess)
    margin: float = 0.05  # keep the network's own choice unless another scores this much more
    window: float = 0.02  # play a mix of the options scoring within this of the best; 0: always the best
    likely: float = 0.01  # mix in only options the network itself gives this chance
    iterations: int = 1000

    def __post_init__(self):
        if self.reply not in ("regret", "prior"):
            raise ValueError(f"reply is regret or prior, not {self.reply!r}")


def regret_matching(p, iterations: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Solves zero-sum matrix games: p [..., rows, columns] is what the row player wins.
    Regret matching+ (Tammelin 2014), both sides at once, linear averaging.
    Returns both average strategies (x [..., rows], y [..., columns])."""
    p = np.asarray(p, np.float64)
    rx, ry = np.zeros(p.shape[:-1]), np.zeros((*p.shape[:-2], p.shape[-1]))
    sx, sy = np.zeros_like(rx), np.zeros_like(ry)

    def play(r):
        t = r.sum(-1, keepdims=True)
        return np.where(t > 0, r / np.where(t > 0, t, 1.0), 1.0 / r.shape[-1])

    for t in range(1, iterations + 1):
        x, y = play(rx), play(ry)
        ux, uy = np.einsum("...rc,...c->...r", p, y), -np.einsum("...rc,...r->...c", p, x)
        v = (x * ux).sum(-1, keepdims=True)
        rx, ry = np.maximum(rx + ux - v, 0.0), np.maximum(ry + uy + v, 0.0)
        sx, sy = sx + t * x, sy + t * y
    return sx / sx.sum(-1, keepdims=True), sy / sy.sum(-1, keepdims=True)


def robust_scores(p: np.ndarray, prior: np.ndarray, rule: Robust) -> tuple[np.ndarray, np.ndarray]:
    """(score of each of our candidates, our equilibrium mix) for one table p [ours, theirs];
    prior: the network's probabilities of their replies."""
    x, y = regret_matching(p, rule.iterations)
    if rule.reply == "prior":
        y = prior / prior.sum()
    worst = p[:, prior >= rule.plausible * prior.max()].min(1)
    return (1 - rule.cover) * (p @ y) + rule.cover * worst, x


def robust_choice(u: np.ndarray, x: np.ndarray, rule: Robust, rng: random.Random, own: np.ndarray | None = None) -> int:
    """The candidate to play (0 is the network's own choice). own: the network's probabilities
    of the candidates. In a nearly lost (or won) position every option scores within the
    window, also attacking one's own partner: what the network rules out is not mixed in.
    It can still be played for scoring `margin` more."""
    best = int(np.argmax(u))
    if u[best] - u[0] <= rule.margin:
        best = 0
    if rule.window <= 0:
        return best
    # The mix is around the choice made, so that it does not undo the margin.
    near = np.flatnonzero(np.abs(u - u[best]) <= rule.window) if best == 0 else np.flatnonzero(u >= u[best] - rule.window)
    if own is not None:
        near = near[(own[near] >= rule.likely) | (near == best)]
    w = x[near] + 0.05 / len(near)
    return int(rng.choices(near.tolist(), weights=w.tolist())[0])


@dataclass
class _Job:
    m: _Match
    side: int
    first: dict  # side -> forced message for the first decision
    start: int  # the turn the pairing is played in
    n0: int  # the engine's event count before it
    done: bool = False


@dataclass
class _Node:
    """A position to search: a copy of the battle where `side` decides a turn."""
    m: _Match  # with the opponent's spreads guessed (respec), not played on
    side: int
    obs: dict
    seed: int
    cands: list = field(default_factory=list)  # our pairs
    opp: list = field(default_factory=list)  # (pair, probability)
    scores: list = field(default_factory=list)  # per candidate
    value: float = 0.0  # the best candidate's score
    prior: object = None  # the network's probabilities of the candidates
    table: object = None  # [candidates, opp]: the win probability of every pairing
    opp_obs: object = None  # what the opponent sees in the copy
    mix: object = None  # Robust: our equilibrium mix over the candidates


def _resolve(jobs: list[_Job], batcher: InferenceBatcher) -> None:
    """Plays every job's pairing, then whatever the battle asks (replacements after
    faints, by the network, greedy) until the searching side's next turn decision or
    the end."""
    live = [j for j in jobs if not j.m.over]
    for j in jobs:
        j.done = j.m.over
    guard = 0
    while live and guard < 200:
        guard += 1
        asks = []
        acted = set()
        for j in live:
            m = j.m
            for s in (0, 1):
                f = m.feeders[s]
                if f is None or f.pending is None or m.over or j.done:
                    continue
                b = f.battle
                try:
                    if s in j.first:
                        msg = j.first.pop(s)
                        f.pending = None
                        m.submit(s, msg, neural=False)
                        if m.retries[s]:
                            m.error = "the forced choice was refused"
                        acted.add(id(j))
                        continue
                    if (s == j.side and not b.teampreview and not any(b.force_switch)
                            and m.b.turn > j.start):
                        j.done = True
                        continue
                    f.pending = None
                    asks.append((j, s, encode_battle(b)))
                    acted.add(id(j))
                except Exception as e:
                    m.error = f"{type(e).__name__}: {e}"
        if asks:
            for (j, s, o), (a1, a2, logp, v) in zip(asks, batcher.act_batch([a[2] for a in asks])):
                m = j.m
                if not m.over:
                    try:
                        m.submit(s, m.agents[s].player.order_for(m.feeders[s].battle, o, a1, a2, logp, v).message,
                                 neural=True)
                    except Exception as e:
                        m.error = f"{type(e).__name__}: {e}"
        nxt = []
        for j in live:
            m = j.m
            if j.done or m.over:
                j.done = True
                continue
            try:
                if id(j) not in acted and not m.resolved:
                    m.unstick()
                m.advance()
            except Exception as e:
                m.error = f"{type(e).__name__}: {e}"
            if m.over:
                j.done = True
            else:
                nxt.append(j)
        live = nxt
    for j in live:
        j.m.error = j.m.error or "the search's copy did not reach a decision"
        j.done = True


def _hits(m: _Match, side: int, n0: int) -> list[tuple[tuple, str, tuple, bool]]:
    """(attacker, move, target, spread) of every damaging move that landed this turn,
    from the log (each pair once: later hits of a multi-hit move are counted with it)."""
    out, seen, cur = [], set(), None
    for line in m.b.log(ROLES[side], n0):
        p = line.split("|")
        if len(p) < 3:
            continue
        if p[1] == "move":
            cur = None if "[from]" in line or len(p) < 4 else (_key(p[2]), D.to_id(p[3]), "[spread]" in line)
        elif p[1] == "-damage" and cur is not None and not (len(p) > 4 and p[4].startswith("[from]")):
            tgt = _key(p[2])
            if (cur[0], tgt) not in seen:
                seen.add((cur[0], tgt))
                out.append((cur[0], cur[1], tgt, cur[2]))
        elif p[1] in ("turn", "upkeep"):
            cur = None
    return out


def _key(ident: str) -> tuple[str, str]:
    side, _, name = ident.partition(": ")
    return side[:2], name.strip()


def faint_chances(obs: dict, tracker, hits, species_of) -> dict[tuple, float]:
    """For each Pokémon the hits land on: the chance they knock it out, counted over the
    damage rolls and the stat lines still possible (searching side's view, `obs`)."""
    weather, terrain, sides = B.field_of(obs)
    me = tracker.me
    tokens = {}
    for k in range(12):
        if obs["present"][k]:
            name = B.species_name(int(obs["species"][k]))
            if name:
                tokens[(me if k < 6 else tracker.foe, B.base_species(name))] = k
    fighters: dict[int, tuple] = {}

    def fighter(key):
        sp = species_of(key)
        k = tokens.get((key[0], B.base_species(sp))) if sp else None
        if k is None:
            return None
        if k not in fighters:
            fighters[k] = B._obs_fighter(obs, k, tracker)
        return fighters[k]

    by_target: dict[tuple, list] = {}
    for att, mid, tgt, spread in hits:
        by_target.setdefault(tgt, []).append((att, mid, spread))
    out = {}
    for tgt, hs in by_target.items():
        d = fighter(tgt)
        if d is None or d[0].hp_frac <= 0:
            continue
        dfn, wd = d
        screens = sides[0] if (tgt[0] == me) else sides[1]
        per_hit, acc = [], 1.0
        for att, mid, spread in hs:
            a = fighter(att)
            if a is None:
                continue
            att_f, wa = a
            res = D.damage(att_f, dfn, mid, D.Field(weather, terrain, screens, spread))
            if res is None:
                continue
            dm, mh = res
            share = np.broadcast_to(dm * D.hits(mid) / mh, (len(wa), len(wd), dm.shape[-1]))
            per_hit.append(share)
            e = D.move_entry(mid)
            a_ = e.get("accuracy")
            acc *= 1.0 if a_ is True or not a_ else float(a_) / 100.0
        if not per_hit:
            continue
        hp = dfn.hp_frac
        if (hp >= 0.999 and len(per_hit) == 1 and D.hits(hs[0][1]) <= 1
                and (dfn.item == "focussash" or dfn.ability == "sturdy")):
            out[tgt] = 0.0
            continue
        ps = []
        for j in range(len(wd)):
            total = np.zeros(1)
            for share in per_hit[:3]:
                total = (total[:, None] + share[:, j, :].ravel()[None, :]).ravel()
                if total.size > 4096:
                    total = np.quantile(total, np.linspace(0, 1, 1024))
            for share in per_hit[3:]:
                total = total + share[:, j, :].mean()
            ps.append(float((total >= hp - 1e-9).mean()))
        out[tgt] = float(np.mean(ps)) * acc
    return out


class Counted:
    """Scores positions by counting chance (see the module docstring)."""

    def __init__(self, batcher: InferenceBatcher, *, candidates: int = 4, opponent_options: int = 8, depth: int = 1,
                 candidates2: int = 3, opponent_options2: int = 3, uncertain: int = 2, min_weight: float = 0.02,
                 seed: int = 0, robust: Robust | None = None):
        self.batcher = batcher
        self.robust = robust  # on the first turn searched
        self.min_weight = min_weight  # opponent replies and outcomes less likely than this are not played
        self.k, self.o, self.depth = candidates, opponent_options, depth
        self.k2, self.o2, self.uncertain = candidates2, opponent_options2, uncertain
        self.rng = random.Random(seed)
        self.copies = 0

    def node(self, m: _Match, side: int, me: Agent) -> _Node:
        seed = self.rng.randrange(2**31)
        snap = m.fork([me, me], seed=seed, respec_for=side)
        return _Node(snap, side, encode_battle(snap.feeders[side].battle), seed)

    def search(self, nodes: list[_Node], level: int = 1, cands: list | None = None) -> None:
        """Fills each node's cands, opp, scores and value."""
        if not nodes:
            return
        k, o = (self.k, self.o) if level == 1 else (self.k2, self.o2)
        mine = expand(self.batcher, [n.obs for n in nodes], k)
        for n in nodes:
            n.opp_obs = encode_battle(n.m.feeders[1 - n.side].battle)
        theirs = expand(self.batcher, [n.opp_obs for n in nodes], o, absolute=True)
        for i, n in enumerate(nodes):
            n.cands = cands[i] if cands is not None else mine[i][0]
            n.prior = mine[i][1] if cands is None else np.full(len(n.cands), 1.0 / max(len(n.cands), 1))
            opp = [(c, float(p)) for c, p in zip(theirs[i][0], theirs[i][1])]
            kept = [x for x in opp if x[1] >= self.min_weight] or opp[:1]  # only replies with weight
            if self.robust and level == 1:
                kept = opp  # an unlikely reply can still be the best one
            tot = sum(p for _, p in kept) or 1.0
            n.opp = [(c, p / tot) for c, p in kept]
            n.m.freeze()  # copied for every pairing and outcome
        # 2. every pairing once under a neutral fate
        probes = []  # (node, cand index, opp index, job)
        for n in nodes:
            for ci, c in enumerate(n.cands):
                for oi, (oc, _) in enumerate(n.opp):
                    j = self._job(n, c, oc, None)
                    if j is not None:
                        probes.append((n, ci, oi, j))
        _resolve([p[3] for p in probes], self.batcher)
        # 3. the chances, and the outcomes worth playing apart
        outcomes = []  # (node, ci, oi, weight, job)
        for n, ci, oi, j in probes:
            fates = self._fates(n, j)
            if fates is None:  # nothing uncertain, and the neutral copy did as counted
                outcomes.append((n, ci, oi, 1.0, j))
                continue
            for w, outcome in fates:
                jj = self._job(n, n.cands[ci], n.opp[oi][0], outcome)
                if jj is not None and w > 0:
                    outcomes.append((n, ci, oi, w, jj))
        _resolve([x[4] for x in outcomes if x[4] is not None and not x[4].done and x[4].m.b.turn == x[4].start],
                 self.batcher)
        # 4. score the outcomes
        values = self._values([x[4] for x in outcomes], level)
        for n in nodes:
            n.scores = [0.0] * len(n.cands)
        acc: dict = {}
        for (n, ci, oi, w, _), v in zip(outcomes, values):
            if v is None:
                continue
            acc.setdefault((id(n), ci, oi), [0.0, 0.0])
            acc[(id(n), ci, oi)][0] += w * v
            acc[(id(n), ci, oi)][1] += w
        for n in nodes:
            for ci in range(len(n.cands)):
                tot = wsum = 0.0
                for oi, (_, prob) in enumerate(n.opp):
                    a = acc.get((id(n), ci, oi))
                    if a and a[1] > 0:
                        tot += prob * a[0] / a[1]
                        wsum += prob
                n.scores[ci] = tot / wsum if wsum > 0 else -1.0
            if self.robust and level == 1 and n.cands:
                t = np.full((len(n.cands), len(n.opp)), np.nan)
                for ci in range(len(n.cands)):
                    for oi in range(len(n.opp)):
                        a = acc.get((id(n), ci, oi))
                        if a and a[1] > 0:
                            t[ci, oi] = a[0] / a[1]
                ok = ~np.isnan(t)
                rows, cols = np.flatnonzero(ok.any(1)), np.flatnonzero(ok.any(0))
                if len(rows):  # a pairing that could not be played counts as that candidate's average
                    t = t[np.ix_(rows, cols)]
                    t = np.where(np.isnan(t), np.nanmean(t, 1, keepdims=True), t)
                    u, x = robust_scores(t, np.array([n.opp[c][1] for c in cols]), self.robust)
                    n.table, n.scores, n.mix = t, [-1.0] * len(n.cands), np.zeros(len(n.cands))
                    for r, a, b in zip(rows, u, x):
                        n.scores[r], n.mix[r] = float(a), b
            n.value = max(n.scores) if n.scores else 0.0

    def _job(self, n: _Node, cand, opp_cand, outcome) -> _Job | None:
        try:
            m = n.m.fork(seed=n.seed)
            m.b.set_fate([list(r) for r in outcome] if outcome is not None else [[0] * 6, [0] * 6])
            first = {n.side: _forced_message(Option("c", a1=cand[0], a2=cand[1]), m.feeders[n.side].battle),
                     1 - n.side: _forced_message(Option("o", a1=opp_cand[0], a2=opp_cand[1]),
                                                 m.feeders[1 - n.side].battle)}
        except Exception:
            return None
        self.copies += 1
        return _Job(m, n.side, first, m.b.turn, m.b.event_count)

    def _fates(self, n: _Node, j: _Job):
        """None if the neutral copy stands for every outcome; else [(chance, fate)]."""
        if j.m.error is not None:
            return None
        hits = _hits(j.m, n.side, j.n0)
        if not hits:
            return None
        tracker = belief_of(n.m, n.side)
        names = {}
        state = j.m.b.state()
        for line in j.m.b.log(ROLES[n.side], 0):  # who is who: nickname -> species
            p = line.split("|")
            if len(p) > 3 and p[1] in ("switch", "drag", "replace", "detailschange"):
                names[_key(p[2])] = p[3].split(",")[0].strip()
        chances = faint_chances(n.obs, tracker, hits, names.get)
        fainted = set()
        for key, sp in names.items():
            side = 0 if key[0] == "p1" else 1
            for mon in state.sides[side].team:
                if B.base_species(mon.species) == B.base_species(sp) and mon.hp <= 0:
                    fainted.add(key)
        sure = {k: (1 if p >= HIGH else 2) for k, p in chances.items() if p >= HIGH or p <= LOW}
        unsure = sorted(((k, p) for k, p in chances.items() if LOW < p < HIGH), key=lambda x: abs(x[1] - 0.5))
        unsure = unsure[: self.uncertain]
        if not unsure and all((k in fainted) == (v == 1) for k, v in sure.items()):
            return None
        ids = {}
        for key, sp in names.items():
            side = 0 if key[0] == "p1" else 1
            for mon in n.m.b.state().sides[side].team:
                if B.base_species(mon.species) == B.base_species(sp):
                    ids[key] = (side, mon.id)
        base = [[0] * 6, [0] * 6]
        for key, v in sure.items():
            if key in ids:
                s, i = ids[key]
                base[s][i] = v
        out = []
        for combo in itertools.product((1, 2), repeat=len(unsure)):
            w = 1.0
            fate = [list(r) for r in base]
            for (key, p), v in zip(unsure, combo):
                w *= p if v == 1 else 1 - p
                if key in ids:
                    s, i = ids[key]
                    fate[s][i] = v
            out.append((w, fate))
        kept = [x for x in out if x[0] >= self.min_weight]  # only outcomes with weight
        return kept or [max(out, key=lambda x: x[0])]

    def _values(self, jobs: list[_Job], level: int) -> list[float | None]:
        out: list[float | None] = [None] * len(jobs)
        ask, deeper = [], []
        for i, j in enumerate(jobs):
            m = j.m
            if m.error is not None:
                continue
            if m.b.over:
                w = m.b.winner
                out[i] = 0.5 if w not in (0, 1) else float(w == j.side)
            elif level < self.depth:
                deeper.append(i)
            else:
                ask.append(i)
        if ask:
            vals = self.batcher.value_batch([encode_battle(jobs[i].m.feeders[jobs[i].side].battle) for i in ask])
            for i, v in zip(ask, vals):
                out[i] = float(v)
        if deeper:
            nodes = []
            for i in deeper:
                j = jobs[i]
                j.m.b.set_fate(None)
                nodes.append(_Node(j.m, j.side, encode_battle(j.m.feeders[j.side].battle), self.rng.randrange(2**31)))
            self.search(nodes, level + 1)
            for i, n in zip(deeper, nodes):
                out[i] = n.value
        return out


class CountedLookahead:
    """sim.play hook, like vgcbot.search.Lookahead, with Counted's search."""

    def __init__(self, agents: list[Agent], *, candidates: int = 4, opponent_options: int = 8, depth: int = 1,
                 candidates2: int = 3, opponent_options2: int = 3, min_weight: float = 0.02, margin: float = 0.0,
                 seed: int = 0, mix: tuple[float, float] | None = None, robust: Robust | None = None, preview: dict | None = None, turns: bool = True, **_):
        """preview: also search at team preview (vgcbot.preview_search.PreviewSearch's options);
        turns: search the turns."""
        self.seats = {id(a): a for a in agents}
        self.mix = mix  # (alpha, beta): play vgcbot.search.search_policy's mix
        self.opts = dict(candidates=candidates, opponent_options=opponent_options, depth=depth,
                         candidates2=candidates2, opponent_options2=opponent_options2,
                         min_weight=min_weight, robust=robust)
        self.robust = robust
        self.margin = margin
        self.rng = random.Random(seed)
        self._models: dict[int, Agent] = {}
        self._search: dict[int, Counted] = {}
        self._todo: list = []
        self.decisions = self.changed = 0
        self.copies = 0
        self.log: list = []
        self.preview, self.turns = preview, turns
        self._previews: list = []
        self._preview_search: dict = {}
        self.previews = self.previews_changed = 0
        self.last_preview = None  # (the preview node, the line-up played)
        self.last = None  # (the node, the candidate played) of the latest decision

    def _greedy(self, agent: Agent) -> Agent:
        if id(agent) not in self._models:
            self._models[id(agent)] = make_agent("neural", InferenceBatcher(agent.batcher.model, greedy=True),
                                                 name=agent.name)
        return self._models[id(agent)]

    def __call__(self, i: int, m: _Match) -> None:
        for s in (0, 1):
            ag = m.agents[s]
            f = m.feeders[s]
            if id(ag) not in self.seats or f is None or f.pending is None or s in m.planned:
                continue
            b = f.battle
            if b.teampreview and self.preview is not None:
                self._previews.append((m, s))
            if b.teampreview or any(b.force_switch) or not self.turns:
                continue
            obs = encode_battle(b)
            if int(obs["mask"][0].sum()) * int(obs["mask"][1].sum()) <= 1:
                continue
            self._todo.append((m, s, obs))

    def _search_previews(self) -> None:
        from .preview_search import PreviewSearch, team_message

        todo, self._previews = self._previews, []
        groups: dict[int, list] = {}
        for m, s in todo:
            groups.setdefault(id(m.agents[s]), []).append((m, s))
        for items in groups.values():
            ag = items[0][0].agents[items[0][1]]
            me = self._greedy(ag)
            ps = self._preview_search.get(id(ag))
            if ps is None:
                ps = self._preview_search[id(ag)] = PreviewSearch(me.batcher, seed=self.rng.randrange(2**31), **self.preview)
            nodes = [ps.node(m, s, me) for m, s in items]
            for (m, s), n, best in zip(items, nodes, ps.search(nodes)):
                self.previews += 1
                self.previews_changed += best != 0
                self.last_preview = n, best
                m.planned[s] = team_message(m.feeders[s].battle, n.cands[best])

    def after(self) -> None:
        if self._previews:
            self._search_previews()
        if not self._todo:
            return
        todo, self._todo = self._todo, []
        groups: dict[int, list] = {}
        for item in todo:
            groups.setdefault(id(item[0].agents[item[1]]), []).append(item)
        for items in groups.values():
            ag = items[0][0].agents[items[0][1]]
            me = self._greedy(ag)
            c = self._search.get(id(ag))
            if c is None:
                c = self._search[id(ag)] = Counted(me.batcher, seed=self.rng.randrange(2**31), **self.opts)
            nodes, keep = [], []
            for m, s, obs in items:
                try:
                    n = c.node(m, s, me)
                except Exception:
                    continue
                n.obs = obs  # the real view (the copy's is the same: only the opponent's spreads differ)
                nodes.append(n)
                keep.append((m, s))
            before = c.copies
            c.search(nodes)
            self.copies += c.copies - before
            for (m, s), n in zip(keep, nodes):
                if not n.cands:
                    continue
                if self.robust is not None and n.mix is not None:
                    best = robust_choice(np.array(n.scores), n.mix, self.robust, self.rng, np.asarray(n.prior))
                elif self.mix is not None and len(n.scores) > 1:
                    from .search import search_policy

                    pi = search_policy(n.scores, n.prior, *self.mix)
                    best = self.rng.choices(range(len(n.scores)), weights=pi.tolist())[0]
                else:
                    best = int(np.argmax(n.scores))
                    if n.scores[best] < n.scores[0] + self.margin:
                        best = 0
                self.decisions += 1
                self.changed += best != 0
                self.log.append((n.obs, n.cands[0], n.cands[best]))
                self.last = n, best
                try:
                    m.planned[s] = _forced_message(Option("best", a1=n.cands[best][0], a2=n.cands[best][1]),
                                                   m.feeders[s].battle)
                except Exception:
                    pass

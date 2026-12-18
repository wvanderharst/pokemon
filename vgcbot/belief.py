"""What the opponent's hidden spreads probably are, and what the moves on the field do.

Open team sheets show the opponent's species, items, abilities and moves, not their
stat points or natures. For every opponent Pokémon this keeps a weight per
hypothesis (a stat point spread and a nature, HYPS) and reads the battle log as it
grows:

* every hit we land on it (its HP shows as a percentage) and every hit it lands on
  us (our HP is exact) is checked against vgcbot.damage for each hypothesis;
* every turn where one of ours and one of theirs used moves of the same priority
  tells which was faster (Trick Room, Tailwind, Choice Scarf, paralysis counted).

A hypothesis the evidence contradicts keeps a small part of its weight (the
calculator is an estimate, not the engine), so the weights narrow down over the
game instead of collapsing on one mistake.

`derive(obs, tracker)` turns this into the network's extra inputs, the same for
the Rust and the Python observation (it reads only the observation and the log):

* est_x [12, EST_F]: each Pokémon's stats, low, likely and high (exact for ours);
* dmg_x [12, 4, DMG_F]: for the active Pokémon's moves, against each of the two in
  front: least and most damage (share of the target's max HP) and the chance to
  knock it out from its current HP.

The log comes from the engine (`Battle.log`, fast seats) or poke-env's record of the
same messages (`lines_from_battle`), so both paths read identical lines.
"""

from __future__ import annotations

import copy
import math
import re
from functools import lru_cache

import numpy as np

from . import damage as D
from .encoder import (BOOST_KEYS, FIELDS, N_MOVE_SLOTS, N_TOKENS_MON, SIDE_CONDITIONS, STATUSES, TIMED_SIDE_CONDITIONS,
                      TYPES, WEATHERS, EFFECTS)

# ------------------------------------------------------------ hypotheses
NATURES = {  # name: (plus, minus)
    "serious": (None, None), "adamant": ("atk", "spa"), "modest": ("spa", "atk"), "jolly": ("spe", "spa"),
    "timid": ("spe", "atk"), "impish": ("def", "spa"), "careful": ("spd", "spa"), "bold": ("def", "atk"),
    "calm": ("spd", "atk"), "brave": ("atk", "spe"), "quiet": ("spa", "spe"), "relaxed": ("def", "spe"),
    "sassy": ("spd", "spe"),
}
SPREADS = [  # stat points hp, atk, def, spa, spd, spe (Champions: 0-32 each, 66 in all)
    (2, 32, 0, 0, 0, 32), (2, 0, 0, 32, 0, 32), (32, 32, 0, 0, 2, 0), (32, 0, 0, 32, 2, 0),
    (32, 0, 32, 0, 2, 0), (32, 0, 2, 0, 32, 0), (32, 2, 0, 0, 0, 32), (32, 0, 16, 0, 16, 2),
    (2, 0, 0, 0, 32, 32), (2, 0, 32, 0, 0, 32), (16, 32, 0, 0, 2, 16), (16, 0, 0, 32, 2, 16),
]
HYPS = [(sp, nat) for sp in SPREADS for nat in NATURES] + [((11, 11, 11, 11, 11, 11), "serious")]
N_H = len(HYPS)
MISS = 0.03  # weight kept by a hypothesis the evidence contradicts
EST_F = 18  # per stat: low, likely, high
DMG_F = 6  # per target in front: min, max, KO chance


def _mult(nature: str) -> tuple[float, ...]:
    plus, minus = NATURES[nature]
    return tuple(1.0 if s == "hp" else 1.1 if s == plus else 0.9 if s == minus else 1.0 for s in D.STATS)


@lru_cache(maxsize=4096)
def hyp_stats(species: str, level: int = 50) -> np.ndarray:
    """[N_H, 6] the stats each hypothesis gives `species`."""
    base = D.species_entry(species).get("baseStats") or {s: 80 for s in D.STATS}
    return np.stack([D.calc_stats(base, sp, _mult(n), level) for sp, n in HYPS])


@lru_cache(maxsize=4096)
def prior(species: str) -> np.ndarray:
    """log-prior: spreads that invest in the stronger attacking stat (and natures that
    favour it) are likelier; neither is ruled out."""
    base = D.species_entry(species).get("baseStats") or {}
    phys = base.get("atk", 80) >= base.get("spa", 80)
    out = np.zeros(N_H)
    for i, (sp, n) in enumerate(HYPS):
        a, s = sp[1], sp[3]
        if (a > s) == phys and a != s:
            out[i] += 0.7
        elif a != s:
            out[i] -= 0.7
        plus, minus = NATURES[n]
        if plus in ("atk", "spa"):
            out[i] += 0.3 if (plus == "atk") == phys else -0.5
    return out


def base_species(name: str) -> str:
    e = D.species_entry(name)
    return D.to_id(e.get("baseSpecies") or name)


# ------------------------------------------------------------ reading the log
_HP = re.compile(r"^(\d+)(?:/(\d+))?")


def _hp(text: str) -> tuple[float, float] | None:
    m = _HP.match(text.strip())
    if not m:
        return None
    cur = float(m.group(1))
    return cur, float(m.group(2) or 100)


def lines_from_battle(battle) -> list[list[str]]:
    """The protocol messages `battle` has parsed, in order (poke-env's replay data,
    each message split on "|")."""
    return battle._replay_data


def tracker_for(battle) -> "Tracker":
    """The tracker kept on a poke-env battle, brought up to date with its log."""
    t = getattr(battle, "_vgc_tracker", None)
    if t is None:
        t = Tracker(getattr(battle, "player_role", None) or "p1")
        battle._vgc_tracker = t
    t.update(lines_from_battle(battle))
    return t


def engine_tracker(trackers: dict, battle, side: int) -> "Tracker":
    """The tracker for `side` of a pikapro battle (kept in `trackers`), up to date with its log."""
    t = trackers.get(side)
    if t is None:
        t = trackers[side] = Tracker("p1" if side == 0 else "p2")
    t.update(battle.log("p1" if side == 0 else "p2", 0))
    return t


class _Mon:
    __slots__ = ("species", "item", "ability", "hp", "max_hp", "status", "boosts")

    def __init__(self, species):
        self.species = species
        self.item = None  # None: take the observation's
        self.ability = None
        self.hp = 1.0
        self.max_hp = 1.0
        self.status = ""
        self.boosts = {}


class Tracker:
    """The belief over one side's opponents, updated from the log as it grows."""

    def __init__(self, me: str):
        self.me = me  # "p1" or "p2"
        self.foe = "p2" if me == "p1" else "p1"
        self.n = 0  # lines read
        self.logw: dict[str, np.ndarray] = {}  # opponent base species -> log-weights
        self.mons: dict[tuple[str, str], _Mon] = {}  # (side, nickname) -> state
        self.active: dict[str, tuple[str, str]] = {}  # "p1a" -> mon key
        self.weather = ""
        self.terrain = ""
        self.trick_room = False
        self.side_cond = {"p1": set(), "p2": set()}
        self.info: dict[str, dict] = {}  # base species -> {item, ability, stats (ours), level} from the observation
        self._block = None  # the move being resolved: (src key, move id, spread, crits)
        self._order: list = []  # this turn's moves: (side, key, priority)
        self._skip_turn = False
        self._weaken: dict = {}  # resist berries eaten for the coming hit
        self.evidence = 0  # observations used
        self.void = 0  # observations no hypothesis fits (the calculator or the log reading is off)
        self.kinds = {"damage": [0, 0], "speed": [0, 0]}  # [used, void] per kind

    def copy(self) -> "Tracker":
        return copy.deepcopy(self)

    # -- what the observation knows (items, abilities, our exact stats)
    def note_obs(self, obs: dict) -> None:
        for k in range(N_TOKENS_MON):
            if not obs["present"][k]:
                continue
            name = species_name(int(obs["species"][k]))
            if not name:
                continue
            b = base_species(name)
            d = self.info.setdefault(b, {})
            if "item0" not in d:  # the item it started with (consumed ones are tracked from the log)
                d["item0"] = item_name(int(obs["items"][k]))
                d["ability"] = ability_name(int(obs["abilities"][k]))
            if k < 6 and obs["mon_x"][k, STATS_KNOWN] > 0.5:
                d["stats"] = np.round(obs["mon_x"][k, STATS_OFF : STATS_OFF + 6] * 250.0)
                d["species"] = name

    def weights(self, base: str) -> np.ndarray:
        lw = self.logw.get(base)
        if lw is None:
            lw = prior(base)
        w = np.exp(lw - lw.max())
        return w / w.sum()

    def _lw(self, base: str) -> np.ndarray:
        if base not in self.logw:
            self.logw[base] = prior(base).copy()
        return self.logw[base]

    # -- the log
    def update(self, lines: list[str]) -> None:
        for line in lines[self.n :]:
            try:
                self._line(line)
            except Exception:
                pass  # one odd line costs only its own evidence
        self.n = len(lines)

    def _key(self, ident: str) -> tuple[str, str]:
        side, _, name = ident.partition(": ")
        return side[:2], name.strip()

    def _mon(self, ident: str) -> _Mon | None:
        return self.mons.get(self._key(ident))

    def _line(self, line: str) -> None:
        p = line.split("|") if isinstance(line, str) else line
        if len(p) < 2:
            return
        t = p[1]
        if t in ("switch", "drag", "replace"):
            key = self._key(p[2])
            species = p[3].split(",")[0].strip()
            m = self.mons.get(key)
            if m is None:
                m = self.mons[key] = _Mon(species)
            m.species = species
            m.boosts = {}
            hp = _hp(p[4]) if len(p) > 4 else None
            if hp:
                m.hp, m.max_hp = hp
            self.active[p[2].split(":")[0]] = key
            self._block = None
        elif t == "detailschange" or t == "-formechange":
            m = self._mon(p[2])
            if m is not None:
                m.species = p[3].split(",")[0].strip()
        elif t == "turn":
            self._order, self._skip_turn, self._block = [], False, None
        elif t in ("", "upkeep"):
            self._block = None
        elif t == "move":
            self._move(p)
        elif t == "-crit" and self._block is not None:
            self._block[3].add(self._key(p[2]))
        elif t == "-damage":
            self._damage(p)
        elif t in ("-heal", "-sethp"):
            m = self._mon(p[2])
            hp = _hp(p[3]) if m is not None and len(p) > 3 else None
            if hp:
                m.hp = hp[0]
        elif t == "faint":
            m = self._mon(p[2])
            if m is not None:
                m.hp = 0.0
        elif t in ("-boost", "-unboost"):
            m = self._mon(p[2])
            if m is not None:
                n = int(p[4]) * (1 if t == "-boost" else -1)
                m.boosts[p[3]] = max(-6, min(6, m.boosts.get(p[3], 0) + n))
        elif t == "-setboost":
            m = self._mon(p[2])
            if m is not None:
                m.boosts[p[3]] = int(p[4])
        elif t in ("-clearboost", "-clearallboost"):
            for m in ([self._mon(p[2])] if t == "-clearboost" else self.mons.values()):
                if m is not None:
                    m.boosts = {}
        elif t == "-clearnegativeboost":
            m = self._mon(p[2])
            if m is not None:
                m.boosts = {k: v for k, v in m.boosts.items() if v > 0}
        elif t == "-status":
            m = self._mon(p[2])
            if m is not None:
                m.status = p[3]
        elif t == "-curestatus":
            m = self._mon(p[2])
            if m is not None:
                m.status = ""
        elif t == "-weather":
            w = D.to_id(p[2])
            self.weather = "" if w == "none" else {"snow": "snowscape"}.get(w, w)
        elif t == "-fieldstart":
            f = D.to_id(p[2].replace("move: ", ""))
            if f == "trickroom":
                self.trick_room = True
            elif f.endswith("terrain"):
                self.terrain = f
        elif t == "-fieldend":
            f = D.to_id(p[2].replace("move: ", ""))
            if f == "trickroom":
                self.trick_room = False
            elif f == self.terrain:
                self.terrain = ""
        elif t in ("-sidestart", "-sideend"):
            side = p[2][:2]
            c = D.to_id(p[3].replace("move: ", ""))
            (self.side_cond[side].add if t == "-sidestart" else self.side_cond[side].discard)(c)
        elif t == "-enditem":
            m = self._mon(p[2])
            if m is not None:
                if "[weaken]" in line:  # a resist berry, eaten just before the hit it halves
                    self._weaken[self._key(p[2])] = D.to_id(p[3])
                m.item = ""
                if "White Herb" in line:
                    m.boosts = {k: v for k, v in m.boosts.items() if v > 0}
            if "Focus Sash" in line or "Air Balloon" in line:
                self._block = None  # the damage that follows is not the full hit
        elif t == "-item":
            m = self._mon(p[2])
            if m is not None:
                m.item = D.to_id(p[3])
        elif t == "-activate":
            if any(x in line for x in ("Quick Claw", "Quick Draw", "After You", "Quash", "Custap")):
                self._skip_turn = True
            if any(x in line for x in ("Substitute", "Sturdy", "Endure", "Disguise", "Ice Face", "Focus Band")):
                self._block = None
        elif t in ("-ability",):
            m = self._mon(p[2])
            if m is not None:
                m.ability = D.to_id(p[3])
        elif t == "cant":
            pass

    # -- fighters at the moment of a hit
    def _fighter(self, key: tuple[str, str]) -> tuple[D.Fighter, str] | None:
        m = self.mons.get(key)
        if m is None:
            return None
        b = base_species(m.species)
        info = self.info.get(b, {})
        item = m.item if m.item is not None else info.get("item0", "")
        ability = m.ability if m.ability is not None else info.get("ability", "")
        e = D.species_entry(m.species)
        types = tuple(t.upper() for t in e.get("types") or [])
        if key[0] == self.me:
            st = info.get("stats")
            if st is None:
                return None
            if D.to_id(info.get("species", m.species)) != D.to_id(m.species):
                st = _reform(st, info.get("species", m.species), m.species)
            stats = st[None, :]
        else:
            stats = hyp_stats(m.species)
        frac = m.hp / m.max_hp if m.max_hp else 1.0
        return D.Fighter(m.species, types, stats, 50, item or "", ability or "", dict(m.boosts), m.status, frac), b

    def _move(self, p: list[str]) -> None:
        line = "|".join(p)
        self._block = None
        if "[from]" in line or "[still]" in line or len(p) < 4:
            return  # called by another move or ability, or a charging turn
        src = self._key(p[2])
        mid = D.to_id(p[3])
        # Showdown tags a move that had more than one target [spread] (even when some missed)
        self._block = (src, mid, "[spread]" in line, set())
        self._speed(src, mid)

    def _damage(self, p: list[str]) -> None:
        if len(p) < 4:
            return
        tgt = self._key(p[2])
        m = self.mons.get(tgt)
        if m is None:
            return
        hp = _hp(p[3])
        if hp is None:
            return
        before = m.hp
        m.hp = hp[0]
        if len(p) > 4 and p[4].startswith("[from]"):
            return
        if self._block is None:
            return
        src, mid, spread, crits = self._block
        if src[0] == tgt[0] or (src[0] != self.me and tgt[0] != self.me):
            return  # allies hitting each other: nothing about the opponent alone
        a = self._fighter(src)
        d = self._fighter(tgt)
        if a is None or d is None:
            return
        (att, ab), (dfn, db) = a, d
        if tgt in self._weaken:
            dfn.item = self._weaken.pop(tgt)
        dfn.hp_frac = before / m.max_hp if m.max_hp else 1.0
        fld = D.Field(self.weather, self.terrain, frozenset(self.side_cond[tgt[0]]), spread)
        out = D.damage(att, dfn, mid, fld, crit=tgt in crits)
        if out is None:
            return
        dmg, maxhp = out  # [Ha, Hd, 16], [1, Hd, 1]
        lo, hi = dmg.min(-1), dmg.max(-1)  # [Ha, Hd]
        dealt = before - hp[0]
        fainted = hp[0] <= 0
        if tgt[0] == self.me:  # they hit us: exact HP, their attacking stat unknown (Ha = N_H)
            lo, hi = lo[:, 0], hi[:, 0]
            tol = 1.0 + 0.02 * m.max_hp
            ok = (hi >= dealt - tol) if fainted else (lo - tol <= dealt) & (dealt <= hi + tol)
            base = ab
        else:  # we hit them: percent, their HP and defence unknown (Hd = N_H)
            mh = maxhp[0, :, 0]
            lo, hi = lo[0] / mh * 100.0, hi[0] / mh * 100.0
            ok = (hi >= dealt - 1.5) if fainted else (lo - 1.5 <= dealt) & (dealt <= hi + 1.5)
            base = db
        self._evidence("damage", base, ok)

    def _evidence(self, kind: str, base: str, ok: np.ndarray) -> None:
        if ok.any():
            self._lw(base)[:] += np.where(ok, 0.0, math.log(MISS))
            self.evidence += 1
            self.kinds[kind][0] += 1
        else:
            self.void += 1
            self.kinds[kind][1] += 1

    def _speed(self, src: tuple[str, str], mid: str) -> None:
        e = D.move_entry(mid)
        f = self._fighter(src)
        if f is None or not e:
            return
        att, base = f
        pr = int(e.get("priority") or 0)
        if att.ability == "prankster" and e.get("category") == "Status":
            pr += 1
        if att.ability == "galewings" and str(e.get("type")).upper() == "FLYING" and att.hp_frac >= 1:
            pr += 1
        if att.ability == "triage" and (e.get("heal") or e.get("drain")):
            pr += 3
        if mid == "grassyglide" and self.terrain == "grassyterrain":
            pr += 1
        spe = att.stats[:, D.SI["spe"]].astype(float)
        spe = D._boost(spe, att.boosts.get("spe", 0))
        if att.item == "choicescarf":
            spe = spe * 1.5
        m = self.mons.get(src)
        if att.ability == "unburden" and m is not None and m.item == "":
            spe = spe * 2
        if att.status == "par" and att.ability != "quickfeet":
            spe = spe * 0.5
        if "tailwind" in self.side_cond[src[0]]:
            spe = spe * 2
        if (att.ability, self.weather) in (("swiftswim", "raindance"), ("chlorophyll", "sunnyday"),
                                            ("sandrush", "sandstorm"), ("slushrush", "snowscape")):
            spe = spe * 2
        if not self._skip_turn:
            for side, other_base, other_pr, other_spe in self._order:
                if side == src[0] or other_pr != pr:
                    continue
                # `other` moved before this one: other >= this (<= under Trick Room)
                if src[0] == self.me:  # we moved second: their speed >= ours (one stat line each side)
                    ok = other_spe >= spe[0] if not self.trick_room else other_spe <= spe[0]
                    b = other_base
                else:  # they moved second
                    ok = spe <= other_spe[0] if not self.trick_room else spe >= other_spe[0]
                    b = base
                self._evidence("speed", b, np.atleast_1d(ok))
        self._order.append((src[0], base, pr, spe))


def _reform(stats: np.ndarray, old: str, new: str) -> np.ndarray:
    """Our stats in another forme (Mega Evolution): the same spread on the new base stats,
    solved from the old forme's stats (hp kept)."""
    ob = D.species_entry(old).get("baseStats") or {}
    nb = D.species_entry(new).get("baseStats") or {}
    out = stats.copy()
    for i, s in enumerate(D.STATS[1:], 1):
        out[i] = max(1.0, stats[i] + (nb.get(s, 0) - ob.get(s, 0)) * 50 // 50 * 1.0)
    return out


# ------------------------------------------------------------ the observation
def _layout():
    st = 10
    boost = st + len(STATUSES) + 1
    types = boost + len(BOOST_KEYS)
    base = types + len(TYPES)
    stats = base + 6
    return st, boost, types, base, stats


STATUS_OFF, BOOST_OFF, TYPES_OFF, BASE_OFF, STATS_OFF = _layout()
STATS_KNOWN = STATS_OFF + 6
_W_OFF = 0
_F_OFF = len(WEATHERS) + 2
_OWN_SIDE = _F_OFF + len(FIELDS) + 1
_OPP_SIDE = _OWN_SIDE + len(SIDE_CONDITIONS) + len(TIMED_SIDE_CONDITIONS)


@lru_cache(maxsize=None)
def _names():
    from .vocab import default_vocab

    v = default_vocab()
    return ({i: n for n, i in v.species.items()}, {i: n for n, i in v.items.items()},
            {i: n for n, i in v.abilities.items()}, {i: n for n, i in v.moves.items()})


def species_name(i: int) -> str:
    return _names()[0].get(i, "")


def item_name(i: int) -> str:
    return D.to_id(_names()[1].get(i, ""))


def ability_name(i: int) -> str:
    return D.to_id(_names()[2].get(i, ""))


def move_name(i: int) -> str:
    return D.to_id(_names()[3].get(i, ""))


_STATUS = {i: s.name.lower() for i, s in enumerate(STATUSES)}


def _obs_fighter(obs: dict, k: int, tracker: Tracker | None) -> tuple[D.Fighter, np.ndarray] | None:
    """The Pokémon of token k as a Fighter, and its hypothesis weights (one row, weight 1, for ours)."""
    if not obs["present"][k]:
        return None
    x = obs["mon_x"][k]
    name = species_name(int(obs["species"][k]))
    if not name:
        return None
    types = tuple(TYPES[i].name for i in np.flatnonzero(x[TYPES_OFF : TYPES_OFF + len(TYPES)] > 0.5))
    st = np.flatnonzero(x[STATUS_OFF : STATUS_OFF + len(STATUSES) + 1] > 0.5)
    status = _STATUS.get(int(st[0]) - 1, "") if len(st) and st[0] > 0 else ""
    boosts = {kk: int(round(float(x[BOOST_OFF + i]) * 6)) for i, kk in enumerate(BOOST_KEYS)}
    level = int(round(float(x[9]) * 100)) or 50
    if x[STATS_KNOWN] > 0.5:
        stats = np.round(x[STATS_OFF : STATS_OFF + 6] * 250.0)[None, :]
        w = np.ones(1)
    else:
        stats = hyp_stats(name, level)
        w = tracker.weights(base_species(name)) if tracker is not None else _w_prior(base_species(name))
    f = D.Fighter(name, types, stats, level, item_name(int(obs["items"][k])), ability_name(int(obs["abilities"][k])),
                  boosts, status, float(x[6]))
    return f, w


def _w_prior(base: str) -> np.ndarray:
    lw = prior(base)
    w = np.exp(lw - lw.max())
    return w / w.sum()


def _wq(values: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted quantile."""
    o = np.argsort(values, kind="stable")
    c = np.cumsum(w[o])
    return float(values[o][min(int(np.searchsorted(c, q * c[-1])), len(o) - 1)])


def _wq_cols(values: np.ndarray, w: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    """Weighted quantiles of every column of values [H, C]: [len(qs), C]."""
    o = np.argsort(values, axis=0, kind="stable")
    c = np.cumsum(w[o], axis=0)
    out = np.empty((len(qs), values.shape[1]))
    for i, q in enumerate(qs):
        idx = np.minimum((c < q * c[-1:]).sum(0), values.shape[0] - 1)
        out[i] = np.take_along_axis(values, np.take_along_axis(o, idx[None], 0), 0)[0]
    return out


_EST_CACHE: dict = {}


def _est_row(f: D.Fighter, w: np.ndarray) -> np.ndarray:
    if f.stats.shape[0] == 1:
        return np.repeat(f.stats[0] / 250.0, 3)
    key = (f.species, w.tobytes())
    hit = _EST_CACHE.get(key)
    if hit is None:
        q = _wq_cols(f.stats, w, (0.1, 0.9))
        mean = w @ f.stats
        hit = np.stack([q[0], mean, q[1]], 1).ravel() / 250.0
        if len(_EST_CACHE) > 20000:
            _EST_CACHE.clear()
        _EST_CACHE[key] = hit
    return hit


def _matchup(att: D.Fighter, wa: np.ndarray, dfn: D.Fighter, wd: np.ndarray, mid: str, fld: D.Field) -> tuple:
    """(10th percentile min share, 90th percentile max share, KO chance) of `mid`, over both
    sides' stat beliefs; (0, 0, 0) when it does no damage."""
    out = D.damage(att, dfn, mid, fld)
    if out is None:
        return (0.0, 0.0, 0.0)
    d, mh = out
    # [Ha, Hd, 16]; a move whose damage ignores the stats (fixed damage) comes back unbroadcast
    share = np.broadcast_to(d * D.hits(mid) / mh, (len(wa), len(wd), d.shape[-1]))
    w2 = (wa[:, None] * wd[None, :]).ravel()
    lo = share.min(-1).ravel()
    hi = share.max(-1).ravel()
    ko = (share >= dfn.hp_frac - 1e-9).mean(-1).ravel()
    return (min(_wq(lo, w2, 0.1), 2.0), min(_wq(hi, w2, 0.9), 2.0), float(ko @ w2 / w2.sum()))


def derive(obs: dict, tracker: Tracker | None) -> dict:
    """The observation with est_x and dmg_x added (see the module docstring)."""
    if tracker is not None:
        tracker.note_obs(obs)
    est = np.zeros((N_TOKENS_MON, EST_F), np.float32)
    dmg = np.zeros((N_TOKENS_MON, N_MOVE_SLOTS, DMG_F), np.float32)
    fighters = {}
    for k in range(N_TOKENS_MON):
        fw = _obs_fighter(obs, k, tracker)
        if fw is None:
            continue
        fighters[k] = fw
        f, w = fw
        est[k] = _est_row(f, w)
    fx = obs["field_x"]
    wi = int(np.argmax(fx[: len(WEATHERS) + 1]))
    weather = D.to_id(WEATHERS[wi - 1].name) if wi > 0 else ""
    weather = {"snow": "snowscape", "hail": "snowscape"}.get(weather, weather)
    flds = [FIELDS[i].name for i in np.flatnonzero(fx[_F_OFF : _F_OFF + len(FIELDS)] > 0.5)]
    terrain = next((D.to_id(f) for f in flds if f.endswith("TERRAIN")), "")
    sides = []
    for off in (_OWN_SIDE, _OPP_SIDE):
        on = {D.to_id(SIDE_CONDITIONS[i].name) for i in np.flatnonzero(fx[off : off + len(SIDE_CONDITIONS)] > 0)}
        sides.append(frozenset(on & {"reflect", "lightscreen", "auroraveil"}))
    own_act = [int(i) for i in obs["own_active_idx"]]
    opp_act = [int(obs["target_idx"][3]), int(obs["target_idx"][4])]
    for actives, foes, foe_screens in ((own_act, opp_act, sides[1]), (opp_act, own_act, sides[0])):
        n_foes = sum(1 for j in foes if j in fighters and fighters[j][0].hp_frac > 0)
        for k in actives:
            if k not in fighters:
                continue
            att, wa = fighters[k]
            for slot in range(N_MOVE_SLOTS):
                mid = move_name(int(obs["moves"][k, slot]))
                if not mid:
                    continue
                for t, j in enumerate(foes):
                    if j not in fighters or fighters[j][0].hp_frac <= 0:
                        continue
                    dfn, wd = fighters[j]
                    fld = D.Field(weather, terrain, foe_screens, n_foes > 1)
                    dmg[k, slot, 3 * t : 3 * t + 3] = _matchup(att, wa, dfn, wd, mid, fld)
    return {**obs, "est_x": est, "dmg_x": dmg}

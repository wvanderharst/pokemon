"""What the opponent's hidden stats could still be, and what the moves on the field do.

Open team sheets show the opponent's species, items, abilities and moves, not their
stat points or natures. Nothing is assumed about those: for every opponent Pokémon
every legal option of every stat (0-32 points, the nature's effect on it; 66 points
in all, one nature) counts as possible until the battle log rules it out:

* every hit we land on it (its HP shows as a percentage) and every hit it lands on
  us (our HP is exact), checked against vgcbot.damage for every option of the stats
  the hit depends on;
* every turn where one of ours and one of theirs used moves of the same priority
  tells which was faster (Trick Room, Tailwind, Choice Scarf, paralysis counted).

An option is removed only when no damage roll (with a small tolerance) or speed
order fits it, and the 66-point and one-nature rules then remove what no legal
spread allows any more. An observation that nothing possible fits is ignored (the
calculator is an estimate, not the engine).

`derive(obs, tracker)` turns this into the network's extra inputs, the same for
the Rust and the Python observation (it reads only the observation and the log):

* est_x [12, EST_F]: each Pokémon's stats, lowest possible, middle and highest
  possible (all three exact for ours), then the turns it has tried to act asleep
  and the turns of toxic damage it has taken (of 3 and 8);
* dmg_x [12, 4, DMG_F]: for the active Pokémon's moves, against each of the two in
  front: least and most damage still possible (share of the target's max HP) and the
  chance to knock it out from its current HP; and, for every Pokémon's moves, whether
  it is the last move that Pokémon used since it came in (a Choice item's lock, what
  Encore or Disable would hold); then the first six again with the user in its Mega
  form, and with the target in its Mega form (its stats, types, ability and the weather
  it brings), zero where that Pokémon has no stone or its side has used its Mega. In
  Scarlet/Violet (vgcbot.game) the same twelve hold the damage after Terastallizing.

The network gets the ranges, not a guess, and learns itself how to play around them.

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
from .encoder import (BOOST_KEYS, FIELD_F, FIELDS, N_MOVE_SLOTS, N_TOKENS_MON, SIDE_CONDITIONS, STATUSES, TIMED_SIDE_CONDITIONS,
                      TYPES, WEATHERS, EFFECTS)
from .game import TERA

# ------------------------------------------------------------ what is still possible
# Champions: 0-32 stat points per stat, 66 in all, and a nature (one stat x1.1, another
# x0.9, or neutral). Nothing is assumed about which spreads people use: every legal
# (points, nature effect) of every stat counts as possible until the battle rules it out.
# A stat's options: o = 3 * points + effect, effect 0 (x0.9), 1 (neutral), 2 (x1.1).
# Scarlet/Violet has hidden IVs too, any from 0 to 31 in every stat. At level 50 two IVs are one
# point of the stat (30 is as good as 31), so below no points come 15 more values: IVs 0, 2 ... 28
# under each nature effect. With points as well, a lower IV gives a stat fewer points give with 31.
N_PTS = 99
N_IVS = 15
N_OPT = N_PTS + 3 * N_IVS if TERA else N_PTS
OPT_P = np.where(np.arange(N_OPT) < N_PTS, np.arange(N_OPT) // 3, 0)
OPT_N = np.arange(N_OPT) % 3
MID = 3 * 16 + 1  # 16 points, neutral: the value of a stat that does not matter
MAX_POINTS, MAX_PER_STAT = 66, 32
EFFECT = (0.9, 1.0, 1.1)
NATURE_NAMES = {  # (raised, lowered) -> name; stats 1-5 (atk, def, spa, spd, spe)
    (1, 2): "lonely", (1, 5): "brave", (1, 3): "adamant", (1, 4): "naughty",
    (2, 1): "bold", (2, 5): "relaxed", (2, 3): "impish", (2, 4): "lax",
    (5, 1): "timid", (5, 2): "hasty", (5, 3): "jolly", (5, 4): "naive",
    (3, 1): "modest", (3, 2): "mild", (3, 5): "quiet", (3, 4): "rash",
    (4, 1): "calm", (4, 2): "gentle", (4, 5): "sassy", (4, 3): "careful",
}
NATURE_OF = {v: k for k, v in NATURE_NAMES.items()}
# every nature as the effect it gives stats 1-5; the neutral ones all alike
_NATURES = [(None, None)] + list(NATURE_NAMES)
_NAT_EFFECT = np.array([[1 if up is None else 2 if c == up else 0 if c == down else 1 for c in range(1, 6)]
                        for up, down in _NATURES])  # [21, 5]
EST_F = 20  # per stat: lowest possible, middle, highest possible; then sleep turns, toxic turns
# per target in front: least, most damage, KO chance; then "the user's last move"; then per
# target the same three after the user Mega Evolves, and after the target does
DMG_F = 19
DMG_MEGA, DMG_VS_MEGA = 7, 13
SLEEP_CAP, TOXIC_CAP = 3, 8


@lru_cache(maxsize=4096)
def option_stats(species: str, level: int = 50) -> np.ndarray:
    """[6, N_OPT] the stat each option gives `species` (HP: the effect does not apply)."""
    base = D.species_entry(species).get("baseStats") or {s: 80 for s in D.STATS}
    out = np.zeros((6, N_OPT))
    for i, s in enumerate(D.STATS):
        b = base.get(s, 0)
        for o in range(N_OPT):
            sp = int(OPT_P[o])
            iv = 31 if o < N_PTS else 2 * ((o - N_PTS) // 3)
            core = (2 * b + iv + (2 * sp - 1 if sp > 0 else 0)) * level // 100
            out[i, o] = core + level + 10 if i == 0 else math.floor((core + 5) * EFFECT[OPT_N[o]])
    return out


def all_possible() -> np.ndarray:
    """[6, N_OPT] alive mask before any evidence: every legal option."""
    a = np.ones((6, N_OPT), bool)
    a[0] = OPT_N == 1  # HP has no nature effect
    return a


def propagate(a: np.ndarray) -> np.ndarray | None:
    """Removes options no legal spread allows given the others (66 points in all, one
    nature): sound, it never removes one a legal spread could have. None if a stat
    has no option left."""
    a = a.copy()
    for _ in range(20):
        if not a.any(1).all():
            return None
        before = a.sum()
        minp = np.array([OPT_P[r].min() for r in a])
        cap = MAX_POINTS - (minp.sum() - minp)  # most points each stat can have
        a &= OPT_P[None, :] <= cap[:, None]
        if not a.any(1).all():
            return None
        has = np.stack([[a[c][OPT_N == n].any() for n in range(3)] for c in range(1, 6)])  # [5, 3]
        ok_nat = has[np.arange(5)[None, :], _NAT_EFFECT].all(1)  # [21]
        if not ok_nat.any():
            return None
        allowed = np.zeros((5, 3), bool)
        for k in np.flatnonzero(ok_nat):
            allowed[np.arange(5), _NAT_EFFECT[k]] = True
        a[1:] &= allowed[:, OPT_N]
        if a.sum() == before:
            break
    return a if a.any(1).all() else None


def sample_spread(a: np.ndarray, rng) -> tuple[list[int], str]:
    """A legal (stat points, nature) the alive mask `a` allows, drawn at random."""
    ok_nat = []
    for k, eff in enumerate(_NAT_EFFECT):
        if all(a[c + 1][OPT_N == eff[c]].any() for c in range(5)):
            ok_nat.append(k)
    for k in rng.permutation(ok_nat) if ok_nat else []:
        eff = (1,) + tuple(_NAT_EFFECT[k])
        opts = [np.unique(OPT_P[a[c] & (OPT_N == eff[c])]) for c in range(6)]
        if any(len(o) == 0 for o in opts):
            continue
        mins = np.array([o.min() for o in opts])
        if mins.sum() > MAX_POINTS:
            continue
        pts, used, rest = [0] * 6, 0, int(mins.sum())
        for c in rng.permutation(6):
            rest -= int(mins[c])
            choice = opts[c][opts[c] <= MAX_POINTS - used - rest]
            pts[c] = int(rng.choice(choice))
            used += pts[c]
        up, down = _NATURES[k]
        return pts, "serious" if up is None else NATURE_NAMES[(up, down)]
    return [11] * 6, "serious"


def spread_option(points: list[int], nature: str) -> list[int]:
    """The option index of each stat for a spread (for tests and the true-spread check)."""
    up, down = NATURE_OF.get(nature.lower(), (None, None))
    return [3 * p + (1 if c == 0 or up is None else 2 if c == up else 0 if c == down else 1)
            for c, p in enumerate(points)]


def quantile_rows(vals: np.ndarray, a: np.ndarray, qs=(0.0, 0.25, 0.5, 0.75, 1.0)) -> np.ndarray:
    """[len(qs), 6] stat lines: each stat at the same quantile of its possible values
    (row 0 every stat at its lowest, the last at its highest). A lowered IV is possible but
    rare, so it counts for the lowest and highest, and in between only if 31 is ruled out."""
    out = np.empty((len(qs), 6))
    for c in range(6):
        every = vals[c][a[c]]
        v = np.sort(vals[c][:N_PTS][a[c][:N_PTS]])
        if not len(v):
            v = np.sort(every)
        out[:, c] = v[np.minimum((np.array(qs) * (len(v) - 1)).round().astype(int), len(v) - 1)]
        out[0, c], out[-1, c] = every.min(), every.max()
    return out


_ALL = all_possible()
STRIKES = 2  # an option goes once this many separate observations contradict it

# What the calculator does not model: a hit with these involved says nothing reliable.
UNMODELED_MOVES = frozenset((
    "ragefist", "lastrespects", "boltbeak", "fishiousrend", "payback", "avalanche", "revenge", "assurance",
    "storedpower", "powertrip", "electroball", "gyroball", "hardpress", "crushgrip", "wringout", "temperflare",
    "lashout", "beatup", "punishment", "reversal", "flail", "present", "retaliate", "round", "echoedvoice",
    "furycutter", "rollout", "iceball", "stompingtantrum", "venoshock", "brine", "collisioncourse",
    "electrodrift", "expandingforce", "risingvoltage", "mistyexplosion", "solarbeam", "solarblade",
    "tripleaxel", "triplekick", "barbbarrage", "smellingsalts", "wakeupslap", "terablast", "pursuit",
    "futuresight", "doomdesire", "spitup", "naturalgift", "trumpcard", "fling", "ficklebeam", "psyblade",
    "grassyglide", "poltergeist", "uproar", "ragingbull", "dragondarts", "bittermalice", "infernalparade",
    "terastarstorm", "photongeyser", "shellsidearm"))
SELF_UNMODELED = frozenset((  # of the attacker or the defender itself
    "protosynthesis", "quarkdrive", "supremeoverlord", "stakeout", "analytic", "rivalry", "neuroforce",
    "flareboost", "toxicboost", "parentalbond", "skilllink", "normalize", "slowstart", "defeatist", "costar",
    "electromorphosis", "windpower", "battlebond", "commander"))
FIELD_UNMODELED = frozenset((  # of any Pokémon on the field
    "swordofruin", "beadsofruin", "tabletsofruin", "vesselofruin", "battery", "powerspot", "friendguard",
    "flowergift", "fairyaura", "darkaura", "aurabreak"))
SPEED_UNMODELED = frozenset(("protosynthesis", "quarkdrive", "surgesurfer", "slowstart", "quickfeet", "stall",
                             "costar"))


def _relevant(unknown: D.Fighter, known: D.Fighter, mid: str, fld: D.Field, crit: bool, role: str) -> list[int]:
    """Which of `unknown`'s stats (1-5) change the damage of this hit; role "att" or "dfn"
    (its HP, as the defender, always matters)."""
    vals = option_stats(unknown.species)
    cols = []
    for c in range(1, 6):
        rows = np.tile(vals[:, MID], (2, 1))
        rows[0, c], rows[1, c] = vals[c, 0], vals[c, N_PTS - 1]
        f = copy.copy(unknown)
        f.stats = rows
        out = D.damage(f, known, mid, fld, crit=crit) if role == "att" else D.damage(known, f, mid, fld, crit=crit)
        if out is None:
            return []
        d = out[0] if role == "att" else np.swapaxes(out[0], 0, 1)  # [2, 1, 16] either way
        d = np.broadcast_to(d, (2,) + d.shape[1:])
        if not np.array_equal(d[0], d[1]):
            cols.append(c)
    return cols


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


def engine_tracker(trackers: dict, battle, side: int) -> "Tracker | FastTracker":
    """The tracker for `side` of a pikapro battle (kept in `trackers`), up to date with its log:
    the Rust one (FastTracker) when the engine has it, else the Python one."""
    t = trackers.get(side)
    role = "p1" if side == 0 else "p2"
    if t is None:
        t = trackers[side] = FastTracker(role) if fast_available() else Tracker(role)
    if isinstance(t, FastTracker):
        t.inner.update_battle(battle)
    else:
        t.update(battle.log(role, 0))
    return t


# ------------------------------------------------------------ the Rust tracker
def fast_available() -> bool:
    """Whether pikapro was built with the belief in Rust (rust/vgcbot_belief.rs), and it is
    not switched off (VGC_PY_BELIEF=1 keeps the Python tracker)."""
    import os

    if os.environ.get("VGC_PY_BELIEF") == "1":
        return False
    try:
        from pikapro import _pikapro
    except ImportError:
        return False
    return hasattr(_pikapro, "VgcBelief")


@lru_cache(maxsize=None)
def fast_tables():
    """The data the Rust tracker computes from, from poke-env's (the same as damage.py's)."""
    from pikapro import _pikapro

    from .vocab import default_vocab

    data = D._data()
    species = []
    for k, e in data.pokedex.items():
        bs = e.get("baseStats")
        base = [int(bs.get(s, 0)) for s in D.STATS] if bs else None
        species.append((k, base, [str(t).upper() for t in e.get("types") or []], float(e.get("weightkg", 50)),
                        bool(e.get("evos")), D.to_id(e.get("baseSpecies") or k)))
    flag_bits = {"contact": 1, "sound": 2, "bite": 4, "punch": 8, "pulse": 16, "slicing": 32, "wind": 64, "bullet": 128}
    moves = []
    for k, e in data.moves.items():
        if not e:
            continue
        cat = {"Physical": 0, "Status": 2}.get(e.get("category"), 1)
        flags = sum(b for f, b in flag_bits.items() if (e.get("flags") or {}).get(f))
        dmg = e.get("damage")
        fixed = -2 if dmg == "level" else dmg if isinstance(dmg, int) and not isinstance(dmg, bool) else -1
        bits = (1 * bool(e.get("secondary")) + 2 * bool(e.get("recoil") or e.get("hasCrashDamage"))
                + 4 * (e.get("overrideDefensiveStat") == "def") + 8 * (e.get("target") in D.SPREAD_TARGETS)
                + 16 * bool(e.get("heal") or e.get("drain")))
        moves.append((k, cat, str(e.get("type", "")).upper(), float(e.get("basePower") or 0), flags, int(fixed),
                      int(e.get("priority") or 0), float(D.hits(k)), bits))
    names = [t.name for t in TYPES]
    chart = D.type_chart()
    eff = [[float(chart.get(d, {}).get(a, 1.0)) for d in names] for a in names]
    v = default_vocab()

    def by_id(table, f):
        out = [""] * (max(table.values(), default=0) + 1)
        for n, i in table.items():
            out[i] = f(n)
        return out

    weathers = [""] + [{"snow": "snowscape", "hail": "snowscape"}.get(D.to_id(w.name), D.to_id(w.name))
                       for w in WEATHERS]
    return _pikapro.VgcBeliefTables({
        "species": species, "moves": moves, "chart": eff, "type_names": names,
        "boost_keys": list(BOOST_KEYS),
        "vocab_species": by_id(v.species, D.to_id), "vocab_items": by_id(v.items, D.to_id),
        "vocab_abilities": by_id(v.abilities, D.to_id), "vocab_moves": by_id(v.moves, D.to_id),
        "status_off": STATUS_OFF, "boost_off": BOOST_OFF, "types_off": TYPES_OFF, "stats_off": STATS_OFF,
        "stats_known": STATS_KNOWN, "f_off": _F_OFF, "own_side": _OWN_SIDE, "opp_side": _OPP_SIDE,
        "weather_names": weathers,
        "field_terrain": [D.to_id(f.name) if f.name.endswith("TERRAIN") else "" for f in FIELDS],
        "side_screen": [n if n in ("reflect", "lightscreen", "auroraveil") else ""
                        for n in (D.to_id(c.name) for c in SIDE_CONDITIONS)],
        "statuses": [st.name.lower() for st in STATUSES],
        "megas": [(s, i, f, a) for (s, i), (f, a) in D.megas().items()], "mega_used": MEGA_USED, "ivs": TERA,
        "accuracy": [(k, float(e["accuracy"]) / 100.0) for k, e in data.moves.items()
                     if e and e.get("accuracy") and e["accuracy"] is not True],
    })


class _Alive:
    """FastTracker.alive: base species -> [6, N_OPT], like Tracker.alive."""

    def __init__(self, inner):
        self.inner = inner

    def __contains__(self, base):
        return base in self.inner.bases()

    def __getitem__(self, base):
        if base not in self:
            raise KeyError(base)
        return self.inner.possible(base)

    def __setitem__(self, base, a):
        self.inner.set_possible(base, np.ascontiguousarray(a, bool))

    def get(self, base, default=None):
        return self[base] if base in self else default

    def keys(self):
        return self.inner.bases()

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())


class FastTracker:
    """Tracker in Rust (rust/vgcbot_belief.rs): the same reading of the log and the same
    features, about a hundred times faster. Python's Tracker stays the reference
    (tests/test_belief_fast.py)."""

    def __init__(self, me: str, inner=None):
        from pikapro import _pikapro

        self.me = me
        self.foe = "p2" if me == "p1" else "p1"
        self.inner = inner if inner is not None else _pikapro.VgcBelief(fast_tables(), me)

    def copy(self) -> "FastTracker":
        return FastTracker(self.me, self.inner.copy())

    def update(self, lines) -> None:
        self.inner.update([ln if isinstance(ln, str) else "|".join(ln) for ln in lines])

    def possible(self, base: str) -> np.ndarray:
        return self.inner.possible(base)

    def sample(self, base: str, rng) -> tuple[list[int], str]:
        return sample_spread(self.possible(base), rng)

    @property
    def alive(self):
        return _Alive(self.inner)

    @property
    def n(self) -> int:
        return self.inner.n

    @property
    def evidence(self) -> int:
        return self.inner.evidence

    @property
    def void(self) -> int:
        return self.inner.void

    @property
    def kinds(self) -> dict:
        d, s = self.inner.kinds
        return {"damage": list(d), "speed": list(s)}

    @property
    def last_move(self) -> dict:
        return self.inner.last_move

    @property
    def sleep_turns(self) -> dict:
        return self.inner.sleep_turns

    @property
    def toxic_turns(self) -> dict:
        return self.inner.toxic_turns


class _Mon:
    __slots__ = ("species", "item", "ability", "hp", "max_hp", "status", "boosts", "tera")

    def __init__(self, species):
        self.species = species
        self.item = None  # None: take the observation's
        self.ability = None
        self.hp = 1.0
        self.max_hp = 1.0
        self.status = ""
        self.boosts = {}
        self.tera = ""


class Tracker:
    """The belief over one side's opponents, updated from the log as it grows."""

    def __init__(self, me: str):
        self.me = me  # "p1" or "p2"
        self.foe = "p2" if me == "p1" else "p1"
        self.n = 0  # lines read
        self.alive: dict[str, np.ndarray] = {}  # opponent base species -> [6, N_OPT] options still possible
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
        self._helped: set = set()  # Helping Hand this turn
        self._hit: set = set()  # (attacker, target) pairs of the current move already read
        self.strikes: dict[str, np.ndarray] = {}  # opponent base species -> [6, N_OPT] contradictions
        self._weaken: dict = {}  # resist berries eaten for the coming hit
        self.evidence = 0  # observations used
        self.void = 0  # observations nothing possible fits (the calculator or the log reading is off): ignored
        self.kinds = {"damage": [0, 0], "speed": [0, 0]}  # [used, void] per kind
        # per (side, base species): the last move it used since it came in, the turns it
        # has tried to act asleep, the turns of toxic damage taken since it came in
        self.last_move: dict[tuple[str, str], str] = {}
        self.sleep_turns: dict[tuple[str, str], int] = {}
        self.toxic_turns: dict[tuple[str, str], int] = {}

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
                d["stats"] = np.round(obs["mon_x"][k, STATS_OFF : STATS_OFF + 6] * np.float32(250.0)).astype(np.float64)
                d["species"] = name

    def possible(self, base: str) -> np.ndarray:
        """[6, N_OPT] the options of each stat still possible for this opponent Pokémon."""
        a = self.alive.get(base)
        return a if a is not None else _ALL

    def sample(self, base: str, rng) -> tuple[list[int], str]:
        """A spread and nature this opponent Pokémon could have, at random."""
        return sample_spread(self.possible(base), rng)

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

    def _sb(self, ident: str) -> tuple[str, str]:
        """(side, base species) of a Pokémon in the log."""
        return ident[:2], base_species(self.mons[self._key(ident)].species)

    def _mon(self, ident: str) -> _Mon | None:
        return self.mons.get(self._key(ident))

    def _line(self, line: str) -> None:
        if not isinstance(line, str):  # poke-env's messages, split: "[spread] p1a,p1b" is looked for as text
            line = "|".join(line)
        p = line.split("|")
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
            m.tera = next((x.strip()[5:].upper() for x in p[3].split(",") if x.strip().startswith("tera:")), "")
            m.boosts = {}
            sb = (key[0], base_species(species))
            self.last_move.pop(sb, None)  # a Pokémon coming in has used no move yet
            self.toxic_turns.pop(sb, None)  # and its toxic count starts over
            hp = _hp(p[4]) if len(p) > 4 else None
            if hp:
                m.hp, m.max_hp = hp
            self.active[p[2].split(":")[0]] = key
            self._block = None
        elif t == "detailschange" or t == "-formechange":
            m = self._mon(p[2])
            if m is not None:
                m.species = p[3].split(",")[0].strip()
        elif t == "-terastallize":
            m = self._mon(p[2])
            if m is not None:
                m.tera = p[3].strip().upper()
        elif t == "turn":
            self._order, self._skip_turn, self._block = [], False, None
            self._helped = set()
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
                sb = self._sb(p[2])
                if p[3] == "slp":
                    self.sleep_turns[sb] = 0
                elif p[3] == "tox":
                    self.toxic_turns[sb] = 0
        elif t == "-curestatus":
            m = self._mon(p[2])
            if m is not None:
                m.status = ""
                sb = self._sb(p[2])
                self.sleep_turns.pop(sb, None)
                self.toxic_turns.pop(sb, None)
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
        elif t == "-singleturn" and len(p) > 3 and "Helping Hand" in p[3]:
            self._helped.add(self._key(p[2]))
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
            if len(p) > 3 and p[3] == "slp" and self._mon(p[2]) is not None:
                sb = self._sb(p[2])
                self.sleep_turns[sb] = self.sleep_turns.get(sb, 0) + 1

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
        types = (m.tera,) if m.tera and m.tera != "STELLAR" else tuple(t.upper() for t in e.get("types") or [])
        if key[0] == self.me:
            st = info.get("stats")
            if st is None:
                return None
            if D.to_id(info.get("species", m.species)) != D.to_id(m.species):
                st = _reform(st, info.get("species", m.species), m.species)
            stats = st[None, :]
        else:
            stats = option_stats(m.species).T  # [N_OPT, 6]: row o, option o of every stat
        frac = m.hp / m.max_hp if m.max_hp else 1.0
        return D.Fighter(m.species, types, stats, 50, item or "", ability or "", dict(m.boosts), m.status, frac, m.tera), b

    def _move(self, p: list[str]) -> None:
        line = "|".join(p)
        self._block = None
        if "[from]" not in line and len(p) >= 4 and self._mon(p[2]) is not None:
            self.last_move[self._sb(p[2])] = D.to_id(p[3])
        if "[from]" in line or "[still]" in line or len(p) < 4:
            return  # called by another move or ability, or a charging turn
        src = self._key(p[2])
        mid = D.to_id(p[3])
        # Showdown tags a move that had more than one target [spread] (even when some missed)
        self._block = (src, mid, "[spread]" in line, set())
        self._hit = set()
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
            if "psn" in p[4] and m.status == "tox":
                sb = (tgt[0], base_species(m.species))
                self.toxic_turns[sb] = self.toxic_turns.get(sb, 0) + 1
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
        if "STELLAR" in (att.tera, dfn.tera):
            return
        if mid in UNMODELED_MOVES or src in self._helped or {att.ability, dfn.ability} & SELF_UNMODELED:
            return
        if (src, tgt) in self._hit:  # a multi-hit move: only its first hit on each target counts
            return
        self._hit.add((src, tgt))
        if self._field_abilities() & FIELD_UNMODELED:
            return
        if tgt in self._weaken:
            dfn.item = self._weaken.pop(tgt)
        dfn.hp_frac = before / m.max_hp if m.max_hp else 1.0
        fld = D.Field(self.weather, self.terrain, frozenset(self.side_cond[tgt[0]]), spread)
        crit = tgt in crits
        dealt = before - hp[0]
        fainted = hp[0] <= 0
        if tgt[0] == self.me:  # they hit us: exact HP; which of their stats decides it?
            cols = _relevant(att, dfn, mid, fld, crit, "att")
            if len(cols) != 1:
                return  # none (fixed damage) or more than one: nothing clean to learn
            c = cols[0]
            out = D.damage(att, dfn, mid, fld, crit=crit)  # att.stats: N_OPT rows
            if out is None:
                return
            dmg, _ = out
            lo, hi = dmg.min(-1)[:, 0], dmg.max(-1)[:, 0]
            tol = 1.0 + 0.02 * m.max_hp
            ok = (hi >= dealt - tol) if fainted else (lo - tol <= dealt) & (dealt <= hi + tol)
            self._evidence("damage", ab, {c: ok})
        else:  # we hit them: a percentage, so their HP and one defensive stat together
            cols = _relevant(dfn, att, mid, fld, crit, "dfn")
            if len(cols) > 1:
                return
            a = self.possible(db)
            vals = option_stats(dfn.species)
            hp_i = np.flatnonzero(a[0])
            c_i = np.flatnonzero(a[cols[0]]) if cols else np.array([MID])
            rows = np.tile(vals[:, MID], (len(hp_i) * len(c_i), 1))
            rows[:, 0] = np.repeat(vals[0, hp_i], len(c_i))
            if cols:
                rows[:, cols[0]] = np.tile(vals[cols[0], c_i], len(hp_i))
            dfn.stats = rows
            out = D.damage(att, dfn, mid, fld, crit=crit)
            if out is None:
                return
            dmg, maxhp = out
            mh = maxhp[0, :, 0]
            lo, hi = dmg.min(-1)[0] / mh * 100.0, dmg.max(-1)[0] / mh * 100.0
            ok = ((hi >= dealt - 1.5) if fainted else (lo - 1.5 <= dealt) & (dealt <= hi + 1.5))
            ok = ok.reshape(len(hp_i), len(c_i))
            masks = {0: np.zeros(N_OPT, bool)}
            masks[0][hp_i] = ok.any(1)
            if cols:
                masks[cols[0]] = np.zeros(N_OPT, bool)
                masks[cols[0]][c_i] = ok.any(0)
            self._evidence("damage", db, masks)

    def _ability_of(self, key) -> str:
        m = self.mons.get(key)
        if m is None:
            return ""
        if m.ability is not None:
            return m.ability
        return self.info.get(base_species(m.species), {}).get("ability", "")

    def _field_abilities(self) -> set:
        return {self._ability_of(k) for k in self.active.values()}

    def _evidence(self, kind: str, base: str, masks: dict) -> None:
        """Rules out the options the observation contradicts (masks: stat -> [N_OPT] still
        fits). An observation nothing possible fits is ignored: the calculator or the
        log reading is off, not the rules."""
        alive = self.possible(base)
        a = alive.copy()
        for c, ok in masks.items():
            a[c] &= ok
        if propagate(a) is None:
            self.void += 1
            self.kinds[kind][1] += 1
            return
        st = self.strikes.setdefault(base, np.zeros((6, N_OPT), np.int8))
        for c, ok in masks.items():
            st[c] += alive[c] & ~ok
        a = propagate(alive & (st < STRIKES))
        if a is not None:
            self.alive[base] = a
        self.evidence += 1
        self.kinds[kind][0] += 1

    def _speed(self, src: tuple[str, str], mid: str) -> None:
        e = D.move_entry(mid)
        f = self._fighter(src)
        if f is None or not e:
            return
        att, base = f
        if att.ability in SPEED_UNMODELED or att.item in ("laggingtail", "fullincense", "ironball", "quickclaw"):
            self._order.append((src[0], base, None, None))  # its speed says nothing clean
            return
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
                if side == src[0] or other_pr is None or other_pr != pr:
                    continue
                # `other` moved before this one: other >= this (<= under Trick Room)
                if src[0] == self.me:  # we moved second: their speed >= ours (one stat line each side)
                    ok = other_spe >= spe[0] if not self.trick_room else other_spe <= spe[0]
                    b = other_base
                else:  # they moved second
                    ok = spe <= other_spe[0] if not self.trick_room else spe >= other_spe[0]
                    b = base
                self._evidence("speed", b, {D.SI["spe"]: np.atleast_1d(ok)})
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
MEGA_USED = FIELD_F - 7  # ours, then theirs (encoder's last block of field features)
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
    """The Pokémon of token k as a Fighter, and a weight per stat line: ours, its one
    true line; theirs, lines from every stat at its lowest possible to every stat at its
    highest (vgcbot.belief.quantile_rows), equally weighted."""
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
        stats = np.round(x[STATS_OFF : STATS_OFF + 6] * np.float32(250.0)).astype(np.float64)[None, :]  # exact in float64
    else:
        a = tracker.possible(base_species(name)) if tracker is not None else _ALL
        stats = _rows(name, level, a.tobytes())
    w = np.full(len(stats), 1.0 / len(stats))
    f = D.Fighter(name, types, stats, level, item_name(int(obs["items"][k])), ability_name(int(obs["abilities"][k])),
                  boosts, status, float(x[6]), _tera_of(obs, k, -1))
    return f, w


def _tera_of(obs: dict, k: int, sign: int) -> str:
    """The type token k has Terastallized to (sign -1) or still could (sign 1), "" for none."""
    t = sign * int(obs["tera"][k]) if "tera" in obs else 0
    return TYPES[t - 1].name if t > 0 else ""


def _tera_fighter(f: D.Fighter, obs: dict, k: int) -> D.Fighter | None:
    """The Pokémon Terastallized, where it still can (Stellar, which keeps its types, aside)."""
    t = _tera_of(obs, k, 1)
    if not t or t == "STELLAR":
        return None
    f = copy.copy(f)
    f.types, f.tera = (t,), t
    return f


_ROWS: dict = {}


def _rows(name: str, level: int, key: bytes) -> np.ndarray:
    hit = _ROWS.get((name, level, key))
    if hit is None:
        a = np.frombuffer(key, bool).reshape(6, N_OPT)
        hit = quantile_rows(option_stats(name, level), a)
        if len(_ROWS) > 20000:
            _ROWS.clear()
        _ROWS[(name, level, key)] = hit
    return hit


def _mega_fighter(f: D.Fighter, tracker: Tracker | None) -> D.Fighter | None:
    """The Pokémon in the Mega form its stone gives it, everything else as it is."""
    hit = D.megas().get((D.to_id(f.species), f.item))
    if hit is None:
        return None
    name, ability = hit
    if len(f.stats) == 1:  # ours
        stats = _reform(f.stats[0], f.species, name)[None, :]
    else:
        a = tracker.possible(base_species(f.species)) if tracker is not None else _ALL
        stats = _rows(name, f.level, a.tobytes())
    types = tuple(str(t).upper() for t in D.species_entry(name).get("types") or [])
    return D.Fighter(name, types, stats, f.level, f.item, ability, f.boosts, f.status, f.hp_frac)


def _est_row(f: D.Fighter) -> np.ndarray:
    """Per stat: lowest possible, middle, highest possible (the same for ours: exact)."""
    lo, mid, hi = f.stats[0], f.stats[len(f.stats) // 2], f.stats[-1]
    return np.stack([lo, mid, hi], 1).ravel() / 250.0


def _matchup(att: D.Fighter, wa: np.ndarray, dfn: D.Fighter, wd: np.ndarray, mid: str, fld: D.Field) -> tuple:
    """(least, most damage as a share of the target's max HP, over everything still
    possible for both sides and every roll; KO chance over the lines and rolls);
    (0, 0, 0) when it does no damage."""
    out = D.damage(att, dfn, mid, fld)
    if out is None:
        return (0.0, 0.0, 0.0)
    d, mh = out
    # [Ha, Hd, 16]; a move whose damage ignores the stats (fixed damage) comes back unbroadcast
    share = np.broadcast_to(d * D.hits(mid) / mh, (len(wa), len(wd), d.shape[-1]))
    w2 = (wa[:, None] * wd[None, :]).ravel()
    ko = (share >= dfn.hp_frac - 1e-9).mean(-1).ravel()
    return (min(float(share.min()), 2.0), min(float(share.max()), 2.0), float(ko @ w2 / w2.sum()))


def field_of(obs: dict) -> tuple[str, str, list[frozenset]]:
    """The weather, the terrain and each side's screens (ours, theirs) in an observation."""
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
    return weather, terrain, sides


def derive(obs: dict, tracker: Tracker | None) -> dict:
    """The observation with est_x and dmg_x added (see the module docstring)."""
    if isinstance(tracker, FastTracker):
        est, dmg = tracker.inner.derive(obs)
        if dmg.shape[-1] != DMG_F:
            raise RuntimeError("this pikapro is older than vgcbot: rebuild it (scripts/build_pikapro.sh)")
        return {**obs, "est_x": est, "dmg_x": dmg}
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
        est[k, :18] = _est_row(f)
        if tracker is not None:
            sb = (tracker.me if k < 6 else tracker.foe, base_species(f.species))
            est[k, 18] = min(tracker.sleep_turns.get(sb, 0), SLEEP_CAP) / SLEEP_CAP
            est[k, 19] = min(tracker.toxic_turns.get(sb, 0), TOXIC_CAP) / TOXIC_CAP
            last = tracker.last_move.get(sb)
            if last:
                for slot in range(N_MOVE_SLOTS):
                    if move_name(int(obs["moves"][k, slot])) == last:
                        dmg[k, slot, 6] = 1.0
    weather, terrain, sides = field_of(obs)
    own_act = [int(i) for i in obs["own_active_idx"]]
    opp_act = [int(obs["target_idx"][3]), int(obs["target_idx"][4])]
    used = obs["field_x"][MEGA_USED : MEGA_USED + 2] > 0.5
    mega = {}
    for k in own_act + opp_act:
        if k in fighters and not used[0 if k < 6 else 1]:
            m = _mega_fighter(fighters[k][0], tracker)
            if m is not None:
                mega[k] = m, np.full(len(m.stats), 1.0 / len(m.stats))
        if k in fighters and k not in mega:
            m = _tera_fighter(fighters[k][0], obs, k)
            if m is not None:
                mega[k] = m, fighters[k][1]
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
                    for at, a, d, m in ((DMG_MEGA, mega.get(k), fighters[j], mega.get(k)),
                                        (DMG_VS_MEGA, fighters[k], mega.get(j), mega.get(j))):
                        if m is not None:
                            w = weather if m[0].tera else D.ABILITY_WEATHER.get(m[0].ability, weather)
                            f2 = D.Field(w, terrain, foe_screens, n_foes > 1)
                            dmg[k, slot, at + 3 * t : at + 3 * t + 3] = _matchup(*a, *d, mid, f2)
    return {**obs, "est_x": est, "dmg_x": dmg}

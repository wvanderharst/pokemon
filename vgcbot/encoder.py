"""Turns a poke-env DoubleBattle into the model's input.

The battle becomes a set of entity tokens, the representation that worked for
ps-ppo, pokemon-showdown-rl and MewsTruck: one token per Pokémon (our six in
battle.team order, then the opponent's six) and one field token. Each Pokémon
token carries ids (species, item, ability, four moves) for the embeddings,
plus numbers: HP, status, boosts, types, stats, volatiles, and for each move
its power, type, target and how well it hits the Pokémon on the other side.

Only what a player can see is used. Opponent moves, items and abilities are
known from open team sheets or once revealed; otherwise they are "unknown".

It also reads the battle log (poke-env keeps every protocol message) for the
opponent's actual choice each turn: the label of the opponent-action head,
an auxiliary task that Jaxcalibur found made its bot much stronger.

encode_battle() returns a dict of numpy arrays with fixed shapes, so many
battles can be stacked into one batch for the GPU.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from poke_env.battle import (
    STACKABLE_CONDITIONS,
    DoubleBattle,
    Effect,
    Field,
    Move,
    MoveCategory,
    Pokemon,
    PokemonType,
    SideCondition,
    Status,
    Weather,
)
from poke_env.environment.doubles_env import DoublesEnv

from .game import TERA
from . import pokeenv_fixes  # noqa: F401  (corrections to poke-env, on import)
from .actions import N_ACTIONS
from .vocab import PAD, UNK, Vocab, default_vocab, to_id

N_TOKENS_MON = 12  # 6 ours + 6 theirs
N_MOVE_SLOTS = 4

TYPES = list(PokemonType)
STATUSES = list(Status)
CATEGORIES = list(MoveCategory)
WEATHERS = list(Weather)
FIELDS = list(Field)
SIDE_CONDITIONS = list(SideCondition)
STAT_KEYS = ["hp", "atk", "def", "spa", "spd", "spe"]
BOOST_KEYS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
SHOWDOWN_TARGETS = [
    "normal", "any", "adjacentAlly", "adjacentAllyOrSelf", "adjacentFoe",
    "allAdjacent", "allAdjacentFoes", "allies", "allySide", "allyTeam",
    "foeSide", "all", "randomNormal", "scripted", "self",
]
TIMED_SIDE_CONDITIONS = [
    SideCondition.TAILWIND, SideCondition.REFLECT,
    SideCondition.LIGHT_SCREEN, SideCondition.AURORA_VEIL,
]
EFFECTS = [
    getattr(Effect, n) for n in (
        "PROTECT SUBSTITUTE TAUNT ENCORE CONFUSION LEECH_SEED YAWN PERISH0 PERISH1 "
        "PERISH2 PERISH3 FOLLOW_ME RAGE_POWDER HELPING_HAND DESTINY_BOND SALT_CURE "
        "HEAL_BLOCK DISABLE TORMENT FOCUS_ENERGY CHARGE ROOST TRAPPED PARTIALLY_TRAPPED "
        "INFESTATION QUICK_GUARD WIDE_GUARD SPOTLIGHT POWDER ENDURE FLINCH LOCKED_MOVE "
        "STOCKPILE TAR_SHOT GLAIVE_RUSH DRAGON_CHEER NO_RETREAT THROAT_CHOP IMPRISON "
        "INGRAIN AQUA_RING MAGNET_RISE SMACK_DOWN LASER_FOCUS MINIMIZE FLASH_FIRE "
        "SLOW_START QUARK_DRIVE PROTOSYNTHESIS ATTRACT CURSE SYRUP_BOMB COMMANDER "
        "MUST_RECHARGE SPIKY_SHIELD BANEFUL_BUNKER BURNING_BULWARK KINGS_SHIELD "
        "SILK_TRAP CRAFTY_SHIELD MAT_BLOCK"
    ).split()
    if hasattr(Effect, n)
]

# Positions in the lists above, so a feature vector is filled from what is
# present (usually nothing) instead of testing every member (enum hashing is
# slow and the encoder runs for every decision).
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}
STATUS_INDEX = {s: i for i, s in enumerate(STATUSES)}
EFFECT_INDEX = {e: i for i, e in enumerate(EFFECTS)}

# What a move does, spelled out (move_extra), so the network need not learn it
# from the move's name: the stat changes on the target and on the user (sure
# and by chance), the status and volatile it starts, the field it sets, flags.
MOVE_VOLATILES = (
    "followme ragepowder spotlight helpinghand taunt encore disable torment yawn confusion "
    "flinch substitute leechseed healblock destinybond imprison saltcure partiallytrapped"
).split()
MOVE_STATUSES = ["brn", "par", "slp", "psn", "tox", "frz"]
MOVE_WEATHERS = ["sunnyday", "raindance", "sandstorm", "snowscape"]
MOVE_TERRAINS = ["electricterrain", "grassyterrain", "psychicterrain", "mistyterrain"]
MOVE_SIDES = ["tailwind", "reflect", "lightscreen", "auroraveil", "safeguard"]
MOVE_PSEUDO = ["trickroom", "gravity"]
MOVE_FLAGS = ["contact", "sound", "punch", "bite", "slicing", "pulse", "wind", "powder", "bullet"]
REDIRECT_MOVES = {"followme", "ragepowder"}
# effects Showdown writes in code, not in the move's data
MOVE_GROUPS = {
    "redirect": REDIRECT_MOVES | {"spotlight"},
    "first_turn": {"fakeout", "firstimpression", "matblock"},
    "perish": {"perishsong"},
    "order": {"afteryou", "quash", "instruct"},
    "allyswitch": {"allyswitch"},
    "haze": {"haze", "clearsmog"},
    "swap": {"trick", "switcheroo", "skillswap", "speedswap", "psychup", "soak", "worryseed",
             "reflecttype", "magicpowder", "entrainment", "topsyturvy", "simplebeam", "gastroacid"},
}
BOOSTS_IN_CODE = {"partingshot": {"atk": -1, "spa": -1}, "strengthsap": {"atk": -1}}
SELF_BOOSTS_IN_CODE = {"bellydrum": {"atk": 6}}
HEAL_IN_CODE = {m: 0.5 for m in "morningsun synthesis moonlight shoreup healpulse floralhealing "
                "junglehealing lunarblessing strengthsap".split()}
MOVE_EXTRA_F = (
    4 * len(BOOST_KEYS) + len(MOVE_STATUSES) + len(MOVE_VOLATILES) + len(MOVE_WEATHERS)
    + len(MOVE_TERRAINS) + len(MOVE_SIDES) + len(MOVE_PSEUDO) + len(MOVE_FLAGS) + len(MOVE_GROUPS) + 3
)
MOVE_F = (
    1 + 1 + 1 + 1                 # present, power, accuracy, priority
    + len(CATEGORIES) + len(TYPES) + 1  # category, type, pp left
    + len(SHOWDOWN_TARGETS)
    + 19                          # effect flags
    + 1                           # STAB
    + 4                           # effectiveness on, and presence of, the two foes in front
    + MOVE_EXTRA_F                # move_extra
)

MON_F = (
    10                            # identity and state flags, hp, level
    + len(STATUSES) + 1
    + len(BOOST_KEYS)
    + len(TYPES)
    + 6 + 7                       # base stats, stats + known flag
    + len(EFFECTS)
    + 4                           # protect counter, first turn, recharge, preparing
    + 5                           # mega form, mega stone, item known, no item, ability known
    + 1                           # moves known
)
FIELD_F = (
    len(WEATHERS) + 1 + 1
    + len(FIELDS) + 1
    + 2 * (len(SIDE_CONDITIONS) + len(TIMED_SIDE_CONDITIONS))
    + 11
)


def _onehot(n: int, i: int | None) -> list[float]:
    v = [0.0] * n
    if i is not None and 0 <= i < n:
        v[i] = 1.0
    return v


def _effectiveness(mtype, is_status: bool, target: Pokemon | None) -> float:
    """log2 of the type effectiveness of a move of type `mtype` on `target`, in [-1, 1]; -1 also for immune."""
    if target is None or is_status:
        return 0.0
    try:
        types = tuple(_types(target))
    except Exception:  # unknown types on an unrevealed form
        return 0.0
    key = (mtype, types)
    hit = _EFFECTIVENESS.get(key)
    if hit is None:
        try:
            mult = target.damage_multiplier(mtype)
        except Exception:
            return 0.0
        hit = -2.0 if mult <= 0 else max(-2.0, min(2.0, math.log2(mult))) / 2.0
        _EFFECTIVENESS[key] = hit
    return hit


# Everything about a move that doesn't change during a battle, by move. Reading
# poke-env's move data is most of the encoder's cost, so it is read once.
_MOVE_STATIC: dict[tuple, tuple[list[float], list[float], object, bool]] = {}
_EFFECTIVENESS: dict[tuple, float] = {}


def _move_static(move: Move) -> tuple[list[float], list[float], object, bool]:
    key = (type(move), move.id, move._base_power_override, getattr(move, "_request_target", None))
    hit = _MOVE_STATIC.get(key)
    if hit is not None:
        return hit
    try:
        target = move.target
    except Exception:
        target = None
    acc = move.accuracy
    acc = 1.0 if acc is True else float(acc or 0.0)
    secondary = move.secondary or []
    sec_chance = max((s.get("chance", 0) or 0 for s in secondary if isinstance(s, dict)), default=0)
    head = [
        1.0,
        min(move.base_power / 150.0, 2.0),
        acc,
        move.priority / 5.0,
    ]
    head += _onehot(len(CATEGORIES), CATEGORIES.index(move.category) if move.category in CATEGORIES else None)
    head += _onehot(len(TYPES), TYPES.index(move.type) if move.type in TYPES else None)
    tail = _onehot(len(SHOWDOWN_TARGETS), SHOWDOWN_TARGETS.index(target) if target in SHOWDOWN_TARGETS else None)
    tail += [
        float(move.is_protect_move),
        float(move.is_side_protect_move),
        float((move.heal or 0) > 0),
        float((move.drain or 0) > 0),
        float((move.recoil or 0) > 0),
        float(bool(move.self_switch)),
        float(bool(move.force_switch)),
        float(move.weather is not None),
        float(move.terrain is not None),
        float(move.side_condition is not None),
        float(move.pseudo_weather is not None),
        float(move.status is not None),
        float(bool(move.boosts)),
        float(bool(move.self_boost)),
        float(move.volatile_status is not None),
        float(bool(move.breaks_protect)),
        min(move.crit_ratio, 3) / 3.0,
        min(move.expected_hits, 5) / 5.0,
        sec_chance / 100.0,
    ]
    try:
        extra = move_extra(move.id, move.entry)
    except Exception:
        extra = [0.0] * MOVE_EXTRA_F
    hit = (head, tail, move.type, move.category == MoveCategory.STATUS, extra)
    _MOVE_STATIC[key] = hit
    return hit


def _boost_vec(boosts: dict | None, scale: float = 1.0) -> list[float]:
    boosts = boosts or {}
    return [max(-1.0, min(1.0, scale * (boosts.get(k) or 0) / 2.0)) for k in BOOST_KEYS]


def _frac(x) -> float:
    if isinstance(x, (list, tuple)) and len(x) == 2 and x[1]:
        return float(x[0]) / float(x[1])
    return 0.0


def move_extra(move_id: str, entry: dict) -> list[float]:
    """move_extra of a move's data entry (poke-env's, with the Champions changes)."""
    secondaries = entry.get("secondaries") or ([entry["secondary"]] if entry.get("secondary") else [])
    secondaries = [x for x in secondaries if isinstance(x, dict)]
    user = entry.get("self") or {}
    self_boosts = dict(user.get("boosts") or {})
    for k, v in ((entry.get("selfBoost") or {}).get("boosts") or {}).items():
        self_boosts[k] = self_boosts.get(k, 0) + v
    for k, v in SELF_BOOSTS_IN_CODE.get(move_id, {}).items():
        self_boosts[k] = v
    f = _boost_vec(entry.get("boosts") or BOOSTS_IN_CODE.get(move_id)) + _boost_vec(self_boosts)
    sec_t, sec_s = [0.0] * len(BOOST_KEYS), [0.0] * len(BOOST_KEYS)
    status = [0.0] * len(MOVE_STATUSES)
    vol = [0.0] * len(MOVE_VOLATILES)
    if entry.get("status") in MOVE_STATUSES:
        status[MOVE_STATUSES.index(entry["status"])] = 1.0
    for v in (entry.get("volatileStatus"), user.get("volatileStatus")):
        if v in MOVE_VOLATILES:
            vol[MOVE_VOLATILES.index(v)] = 1.0
    for x in secondaries:
        chance = (x.get("chance") or 100) / 100.0
        for i, b in enumerate(_boost_vec(x.get("boosts"), chance)):
            sec_t[i] += b
        for i, b in enumerate(_boost_vec((x.get("self") or {}).get("boosts"), chance)):
            sec_s[i] += b
        if x.get("status") in MOVE_STATUSES:
            j = MOVE_STATUSES.index(x["status"])
            status[j] = max(status[j], chance)
        if x.get("volatileStatus") in MOVE_VOLATILES:
            j = MOVE_VOLATILES.index(x["volatileStatus"])
            vol[j] = max(vol[j], chance)
    f += [max(-1.0, min(1.0, b)) for b in sec_t + sec_s] + status + vol
    f += [float(to_id(entry.get("weather") or "") == w) for w in MOVE_WEATHERS]
    f += [float(entry.get("terrain") == t) for t in MOVE_TERRAINS]
    f += [float(entry.get("sideCondition") == c) for c in MOVE_SIDES]
    f += [float(entry.get("pseudoWeather") == c) for c in MOVE_PSEUDO]
    flags = entry.get("flags") or {}
    f += [float(bool(flags.get(fl))) for fl in MOVE_FLAGS]
    f += [float(move_id in group) for group in MOVE_GROUPS.values()]
    heal = _frac(entry.get("heal")) or HEAL_IN_CODE.get(move_id, 0.0)
    f += [heal, _frac(entry.get("drain")), _frac(entry.get("recoil"))]
    assert len(f) == MOVE_EXTRA_F
    return f


def _types(mon: Pokemon) -> list:
    """Its types now. Stellar keeps a Pokémon's own types, and fainting undoes Terastallization."""
    if mon.is_terastallized and (mon.fainted or mon.tera_type is PokemonType.STELLAR):
        return mon.base_types
    return mon.types


def _foes(foes_in_front: list[Pokemon | None]) -> tuple[list, list[float]]:
    """The two foes in front, read once per battle: (their types or None, the Pokémon) and alive flags."""
    info, alive = [], []
    for foe in foes_in_front[:2]:
        types = None
        if foe is not None:
            try:
                types = tuple(_types(foe))
            except Exception:  # unknown types on an unrevealed form
                types = None
        info.append((types, foe))
        alive.append(float(foe is not None and not foe.fainted))
    return info, alive


def _move_features(move: Move | None, user_types, foes: tuple[list, list[float]]) -> list[float]:
    """`user_types`: the user's types; `foes`: what _foes() returns for the foes in front of it."""
    if move is None:
        return [0.0] * MOVE_F
    head, tail, mtype, is_status, extra = _move_static(move)
    try:  # not static: a Transformed Pokémon's copied moves have 5 PP
        pp_left = move.current_pp / move.max_pp if move.max_pp else 1.0
    except Exception:
        pp_left = 1.0
    f = head + [pp_left] + tail
    f.append(float(mtype in user_types))
    info, alive = foes
    for types, foe in info:
        if foe is None or is_status or types is None:
            f.append(0.0)
            continue
        key = (mtype, types)
        hit = _EFFECTIVENESS.get(key)
        if hit is None:
            hit = _effectiveness(mtype, is_status, foe)
        f.append(hit)
    f += alive
    f += extra
    return f


def _mon_features(
    mon: Pokemon | None,
    *,
    is_own: bool,
    slot: int | None,
    brought: bool,
    revealed: bool,
    vocab: Vocab,
) -> tuple[list[int], list[float]]:
    if mon is None:
        return [PAD, PAD, PAD], [0.0] * MON_F
    item = mon.item
    item_known = item not in (None, "unknown_item")
    ability = mon.ability
    ids = [
        vocab.species_id(mon.species),
        vocab.item_id(item) if item_known and item else (PAD if item == "" else UNK),
        vocab.ability_id(ability) if ability else UNK,
    ]
    f = [
        float(is_own),
        1.0,
        float(slot is not None),
        float(slot == 0),
        float(slot == 1),
        float(mon.fainted),
        float(mon.current_hp_fraction),
        float(revealed),
        float(brought),
        mon.level / 100.0,
    ]
    status = mon.status
    f += _onehot(len(STATUSES) + 1, STATUS_INDEX[status] + 1 if status is not None and status in STATUS_INDEX else 0)
    boosts = mon.boosts
    f += [boosts.get(k, 0) / 6.0 for k in BOOST_KEYS]
    tf = [0.0] * len(TYPES)
    for t in _types(mon):
        i = TYPE_INDEX.get(t)
        if i is not None:
            tf[i] = 1.0
    f += tf
    f += [mon.base_stats.get(k, 0) / 200.0 for k in STAT_KEYS]
    stats = mon.stats or {}
    known = is_own and all(stats.get(k) for k in STAT_KEYS[1:])
    f += [(stats.get(k) or 0) / 250.0 if known else 0.0 for k in STAT_KEYS] + [float(known)]
    ef = [0.0] * len(EFFECTS)
    for e in mon.effects:
        i = EFFECT_INDEX.get(e)
        if i is not None:
            ef[i] = 1.0
    f += ef
    f += [
        min(mon.protect_counter, 3) / 3.0,
        float(mon.first_turn),
        float(mon.must_recharge),
        float(bool(mon.preparing)),
    ]
    species_id = to_id(mon.species)
    f += [
        float("mega" in species_id and species_id not in ("meganium", "yanmega")),
        float(item_known and to_id(item) in vocab.mega_stones),
        float(item_known),
        float(item == ""),
        float(bool(ability)),
    ]
    f.append(min(len(mon.moves), 4) / 4.0)
    return ids, f


def own_team(battle: DoubleBattle) -> list[Pokemon]:
    return list(battle.team.values())[:6]


def known_opponents(battle: DoubleBattle) -> list[Pokemon]:
    """Every opponent Pokémon poke-env holds full information on.

    With open team sheets that is all six from the start (with their sets);
    otherwise the ones that have appeared.
    """
    return list(getattr(battle, "_opponent_team", {}).values())


def seen_opponents(battle: DoubleBattle) -> list[Pokemon]:
    """Opponent Pokémon that have actually come onto the field.

    Not opponent_team (it falls back to the team preview six) and not
    known_opponents (with open team sheets it holds all six from turn 0):
    only these were brought, so only these count for HP balance and KOs.
    """
    return [m for m in known_opponents(battle) if m.revealed]


def opponent_team(battle: DoubleBattle) -> list[Pokemon]:
    """The opponent's six: team preview order merged with what is known."""
    seen = known_opponents(battle)
    preview = sorted(battle.teampreview_opponent_team, key=lambda m: m.species)
    out: list[Pokemon] = []
    used: set[int] = set()
    for p in preview:
        match = None
        for i, m in enumerate(seen):
            if i not in used and m.base_species == p.base_species:
                match = i
                break
        if match is not None:
            used.add(match)
            out.append(seen[match])
        else:
            out.append(p)
    out += [m for i, m in enumerate(seen) if i not in used]
    return out[:6]


def _side_features(conditions: dict, turn: int) -> list[float]:
    f = []
    for sc in SIDE_CONDITIONS:
        if sc not in conditions:
            f.append(0.0)
        elif sc in STACKABLE_CONDITIONS:
            f.append(min(conditions[sc], 3) / 3.0)
        else:
            f.append(1.0)
    for sc in TIMED_SIDE_CONDITIONS:
        f.append(min(max(turn - conditions[sc], 0), 8) / 8.0 if sc in conditions else 0.0)
    return f


def potential(battle: DoubleBattle) -> float:
    """HP balance in [-1, 1]: our brought HP minus theirs, for reward shaping."""
    ours = [m for m in own_team(battle) if m.selected_in_teampreview or m.revealed]
    own_hp = sum(m.current_hp_fraction for m in ours[:4])
    opp_seen = seen_opponents(battle)
    opp_hp = sum(m.current_hp_fraction for m in opp_seen[:4]) + max(0, 4 - len(opp_seen))
    return (own_hp - opp_hp) / 4.0


# ------------------------------------------------------- opponent actions
OPP_SWITCH = N_MOVE_SLOTS  # classes: 0-3 the move in that slot, 4 switch
N_OPP_CLASSES = N_MOVE_SLOTS + 1
_NO_LABEL = (-1, -1)


def turn_events(battle: DoubleBattle) -> dict[int, list[list[str]]]:
    """The battle log split by turn: messages after |turn|t, up to the next."""
    return turn_events_from(getattr(battle, "_replay_data", []))


def turn_events_from(messages: Iterable[list[str]]) -> dict[int, list[list[str]]]:
    """turn_events of protocol messages split on "|" (poke-env's _replay_data)."""
    out: dict[int, list[list[str]]] = {}
    turn = 0
    for msg in messages:
        if len(msg) > 2 and msg[1] == "turn":
            try:
                turn = int(msg[2])
            except ValueError:
                continue
            out[turn] = []
        elif turn:
            out[turn].append(msg)
    return out


def opponent_choices(battle: DoubleBattle) -> dict[int, list[tuple[str, str] | None]]:
    """What each opponent slot chose at the start of each turn.

    Per turn, [slot a, slot b], each ("move", move id), ("switch", "") or None
    (unknown: it could not move, fainted first, or the log does not say). The
    first action of the slot before |upkeep| is the choice; switch-ins after
    |upkeep| replace fainted Pokémon and moves "[from]" an ability or another
    move were not chosen.
    """
    role = battle.opponent_role
    if role is None:
        return {}
    return opponent_choices_from(getattr(battle, "_replay_data", []), role)


def opponent_choices_from(messages: Iterable[list[str]], role: str) -> dict[int, list[tuple[str, str] | None]]:
    """opponent_choices of protocol messages split on "|", for the opponent `role` ("p1" or "p2")."""
    out = {}
    for turn, events in turn_events_from(messages).items():
        choice: list[tuple[str, str] | None] = [None, None]
        done = [False, False]
        for msg in events:
            kind = msg[1] if len(msg) > 1 else ""
            if kind == "upkeep":
                break
            if kind not in ("move", "switch", "cant", "drag") or len(msg) < 3:
                continue
            who = msg[2]
            if not who.startswith(role) or len(who) < 3 or who[2] not in "ab":
                continue
            s = 0 if who[2] == "a" else 1
            if done[s]:
                continue
            done[s] = True
            if kind == "move" and len(msg) > 3 and not any(p.startswith("[from]") for p in msg[4:]):
                choice[s] = ("move", to_id(msg[3]))
            elif kind == "switch":
                choice[s] = ("switch", "")
        out[turn] = choice
    return out


def opponent_action_labels(
    obs: dict[str, np.ndarray], choice: list[tuple[str, str] | None] | None, vocab: Vocab | None = None
) -> np.ndarray:
    """Labels [2] for the opponent-action head (-1 where unknown)."""
    labels = np.full(2, -1, np.int64)
    if not choice:
        return labels
    vocab = vocab or default_vocab()
    for s in range(2):
        tok = int(obs["target_idx"][3 + s])
        c = choice[s]
        if tok < 0 or c is None:
            continue
        if c[0] == "switch":
            labels[s] = OPP_SWITCH
            continue
        mid = vocab.move_id(c[1])
        hits = np.nonzero(obs["moves"][tok] == mid)[0]
        if mid not in (PAD, UNK) and len(hits):
            labels[s] = int(hits[0])
    return labels


def encode_battle(battle: DoubleBattle, vocab: Vocab | None = None, derived: bool = True) -> dict[str, np.ndarray]:
    """The network's input for `battle`. With `derived` (the default) also est_x and dmg_x
    (vgcbot.belief): the opponents' estimated stats, read from the battle's log by a
    tracker kept on the battle (so copies of the battle carry it), and damage matchups."""
    obs = _encode(battle, vocab)
    if derived:
        from .belief import derive, tracker_for

        obs = derive(obs, tracker_for(battle))
    return obs


def _encode(battle: DoubleBattle, vocab: Vocab | None = None) -> dict[str, np.ndarray]:
    vocab = vocab or default_vocab()
    own = own_team(battle)
    opp = opponent_team(battle)
    own_active = list(battle.active_pokemon)
    opp_active = list(battle.opponent_active_pokemon)

    species = np.zeros(N_TOKENS_MON, np.int64)
    items = np.zeros(N_TOKENS_MON, np.int64)
    abilities = np.zeros(N_TOKENS_MON, np.int64)
    moves = np.zeros((N_TOKENS_MON, N_MOVE_SLOTS), np.int64)
    mon_x = np.zeros((N_TOKENS_MON, MON_F), np.float32)
    move_x = np.zeros((N_TOKENS_MON, N_MOVE_SLOTS, MOVE_F), np.float32)
    present = np.zeros(N_TOKENS_MON, bool)

    def slot_of(mon: Pokemon, actives: list[Pokemon | None]) -> int | None:
        for s, a in enumerate(actives):
            if a is not None and a is mon:
                return s
        return None

    sides: list[tuple[list[Pokemon], list[Pokemon | None], list[Pokemon | None], bool, int]] = [
        (own, own_active, opp_active, True, 0),
        (opp, opp_active, own_active, False, 6),
    ]
    seen = seen_opponents(battle)
    for team, actives, foes, is_own, offset in sides:
        foe_info = _foes(foes)
        for i in range(6):
            mon = team[i] if i < len(team) else None
            k = offset + i
            if mon is None:
                continue
            seen_in_battle = is_own or any(m is mon for m in seen)
            brought = mon.selected_in_teampreview if is_own else seen_in_battle
            ids, f = _mon_features(
                mon, is_own=is_own, slot=slot_of(mon, actives), brought=brought,
                revealed=mon.revealed if is_own else seen_in_battle, vocab=vocab,
            )
            species[k], items[k], abilities[k] = ids
            if not seen_in_battle:
                f[6] = 1.0  # not yet seen: assume full HP

            mon_x[k] = f
            present[k] = True
            user_types = _types(mon)
            for j, mv in enumerate(list(mon.moves.values())[:N_MOVE_SLOTS]):
                moves[k, j] = vocab.move_id(mv.id)
                move_x[k, j] = _move_features(mv, user_types, foe_info)

    def token_index(mon: Pokemon | None, team: list[Pokemon], offset: int) -> int:
        if mon is None:
            return -1
        for i, m in enumerate(team):
            if m is mon:
                return offset + i
        return -1

    own_active_idx = [token_index(m, own, 0) for m in own_active[:2]] + [-1] * (2 - len(own_active[:2]))
    opp_active_idx = [token_index(m, opp, 6) for m in opp_active[:2]] + [-1] * (2 - len(opp_active[:2]))
    # Showdown targets -2, -1, 0, 1, 2 -> the token they point at (-1: none).
    target_idx = [own_active_idx[1], own_active_idx[0], -1, opp_active_idx[0], opp_active_idx[1]]

    turn = battle.turn
    fx: list[float] = []
    weather = next(iter(battle.weather), None)
    fx += _onehot(len(WEATHERS) + 1, WEATHERS.index(weather) + 1 if weather in WEATHERS else 0)
    fx.append(min(max(turn - battle.weather[weather], 0), 8) / 8.0 if weather is not None else 0.0)
    # Neutralizing Gas is an ability, which the engine-side observation does not list as a field
    fx += [float(fl in battle.fields and fl is not Field.NEUTRALIZING_GAS) for fl in FIELDS]
    tr = battle.fields.get(Field.TRICK_ROOM)
    fx.append(min(max(turn - tr, 0), 5) / 5.0 if tr is not None else 0.0)
    fx += _side_features(battle.side_conditions, turn)
    fx += _side_features(battle.opponent_side_conditions, turn)
    can_mega = list(battle.can_mega_evolve) + [False, False]
    force = list(battle.force_switch) + [False, False]
    own_alive = sum(1 for m in own if (m.selected_in_teampreview or m.revealed) and not m.fainted)
    opp_seen = seen
    opp_alive = sum(1 for m in opp_seen if not m.fainted) + max(0, 4 - len(opp_seen))
    fx += [
        min(turn, 20) / 20.0,
        float(battle.teampreview),
        float(can_mega[0]),
        float(can_mega[1]),
        float(battle.used_mega_evolve),
        float(battle.opponent_used_mega_evolve),
        float(force[0]),
        float(force[1]),
        min(own_alive, 4) / 4.0,
        min(opp_alive, 4) / 4.0,
        float(len(battle.teampreview_opponent_team) > 0),
    ]
    field_x = np.asarray(fx, np.float32)
    assert field_x.shape[0] == FIELD_F, (field_x.shape, FIELD_F)

    mask = np.zeros((2, N_ACTIONS), bool)
    if not battle.teampreview:
        for pos in range(2):
            mask[pos] = np.asarray(DoublesEnv.get_action_mask_individual(battle, pos), bool)
    preview_mask = np.zeros(6, bool)
    preview_mask[: len(own)] = True

    out = {
        "species": species,
        "items": items,
        "abilities": abilities,
        "moves": moves,
        "mon_x": mon_x,
        "move_x": move_x,
        "field_x": field_x,
        "present": present,
        "own_active_idx": np.asarray(own_active_idx, np.int64),
        "target_idx": np.asarray(target_idx, np.int64),
        "mask": mask,
        "preview_mask": preview_mask,
    }
    if TERA:
        out["tera"] = _tera(battle, own, opp)
    return out


def _tera(battle: DoubleBattle, own: list, opp: list) -> np.ndarray:
    """[12] per Pokémon: 1 + the index in TYPES of the type it could still Terastallize to,
    the same negative once it has, 0 for neither."""
    out = np.zeros(N_TOKENS_MON, np.int64)
    for team, offset, used in ((own, 0, battle.used_tera), (opp, 6, battle.opponent_used_tera)):
        for i, m in enumerate(team[:6]):
            t = TYPE_INDEX.get(m.tera_type)
            if t is None and offset == 0:  # poke-env leaves our own unset until it is used
                name = str((m._last_request or {}).get("teraType") or "").upper()
                t = next((j for x, j in TYPE_INDEX.items() if x.name == name), None)
            if t is not None:
                out[offset + i] = (0 if m.fainted else -(t + 1)) if m.is_terastallized else 0 if used else t + 1
    return out


def collate(obs_list: Iterable[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    obs_list = list(obs_list)
    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}

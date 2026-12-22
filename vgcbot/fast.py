"""The observation in Rust: pikapro's `Battle.vgc_obs`, when pikapro is built with it.

`vgcbot.encoder.encode_battle` reads a poke-env DoubleBattle that pikapro's
Feeder keeps in sync, in Python, for every decision: most of what a battle
costs besides the network. A pikapro built by `scripts/build_pikapro.sh`
has `Battle.vgc_obs(side, tables)`, the same dict of arrays written in Rust
from the player's view (rust/vgcbot_obs.rs).

What never changes in a battle comes from here, once, as tables indexed by
pikapro's ids, computed with poke-env's data and the encoder's own helpers,
so the two encoders agree: move features, base stats, the type chart and
the vocabulary ids. tests/test_fast.py holds them to each other.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache

import numpy as np
import pikapro
from poke_env.battle import Effect, Move, PokemonType
from poke_env.data import GenData

from . import actions as enc_actions
from . import encoder as enc
from . import game
from .vocab import UNK, Vocab, default_vocab, to_id

FORMAT = game.ENGINE_FORMAT


def available() -> bool:
    """pikapro was built with vgcbot's observation."""
    return hasattr(pikapro.Battle, "vgc_obs") and hasattr(pikapro._pikapro, "VgcTables")


def _mega(species_id: str) -> bool:
    return "mega" in species_id and species_id not in ("meganium", "yanmega")


@lru_cache(maxsize=4)
def tables(vocab: Vocab | None = None):
    """pikapro.VgcTables for `vocab` (the default vocabulary when None)."""
    vocab = vocab or default_vocab()
    data = GenData.from_gen(9)
    dex = data.pokedex

    species = pikapro.names("species", FORMAT)
    s_vocab = np.array([vocab.species_id(n) for n in species], np.int64)
    s_base = np.zeros((len(species), 6), np.float32)
    keys = []
    s_mega = np.zeros(len(species), bool)
    for i, name in enumerate(species):
        sid = to_id(name)
        entry = dex.get(sid, {})
        stats = entry.get("baseStats", {})
        s_base[i] = [stats.get(k, 0) / 200.0 for k in enc.STAT_KEYS]
        s_mega[i] = _mega(sid)
        # opponent_team sorts team preview's species: a Mega shows as its base form there
        keys.append(to_id(entry.get("baseSpecies", name)) if s_mega[i] else sid)
    rank = {k: r for r, k in enumerate(sorted(set(keys)))}
    s_key = np.array([rank[k] for k in keys], np.int64)

    items = pikapro.names("items", FORMAT)
    i_vocab = np.array([vocab.item_id(n) for n in items], np.int64)
    i_stone = np.array([to_id(n) in vocab.mega_stones for n in items], bool)
    abilities = pikapro.names("abilities", FORMAT)
    a_vocab = np.array([vocab.ability_id(n) for n in abilities], np.int64)

    moves = pikapro.names("moves", FORMAT)
    head_n = 4 + len(enc.CATEGORIES) + len(enc.TYPES)
    tail_n = len(enc.SHOWDOWN_TARGETS) + 19
    m_vocab = np.array([vocab.move_id(n) for n in moves], np.int64)
    m_head = np.zeros((len(moves), head_n), np.float32)
    m_tail = np.zeros((len(moves), tail_n), np.float32)
    m_type = np.full(len(moves), -1, np.int64)
    m_status = np.ones(len(moves), bool)
    m_maxpp = np.zeros(len(moves), np.float32)
    m_target = np.full(len(moves), -1, np.int64)
    m_stall = np.zeros(len(moves), bool)
    m_extra = np.zeros((len(moves), enc.MOVE_EXTRA_F), np.float32)
    for i, name in enumerate(moves):
        try:
            mv = Move(to_id(name), gen=9)
            head, tail, mtype, is_status, extra = enc._move_static(mv)
        except Exception:  # not in poke-env's data
            continue
        m_head[i], m_tail[i], m_extra[i] = head, tail, extra
        m_type[i] = enc.TYPE_INDEX.get(mtype, -1)
        m_status[i] = is_status
        m_maxpp[i] = mv.max_pp
        m_stall[i] = mv.is_protect_counter
        target = mv.entry.get("target")
        m_target[i] = enc.SHOWDOWN_TARGETS.index(target) if target in enc.SHOWDOWN_TARGETS else -1

    types = pikapro.names("types", FORMAT)
    by_name = {t.name: i for i, t in enumerate(enc.TYPES)}
    alias = {"???": "THREE_QUESTION_MARKS"}
    type_map = np.array([by_name.get(alias.get(n, n.upper()), -1) for n in types], np.int64)

    n = len(enc.TYPES)
    chart = data.type_chart
    eff = np.zeros((n, n + 1, n + 1), np.float32)
    for a, at in enumerate(enc.TYPES):
        for t1, d1 in enumerate(enc.TYPES):
            for t2 in range(n + 1):
                d2 = enc.TYPES[t2] if t2 < n else None
                try:
                    mult = at.damage_multiplier(d1, d2, type_chart=chart)
                except Exception:
                    mult = 1.0
                eff[a, t1, t2] = -2.0 if mult <= 0 else max(-2.0, min(2.0, math.log2(mult))) / 2.0

    # `-singleturn|<mon>|<move>`: the effect poke-env starts (Effect.from_showdown_message)
    effect_index = {e: k for k, e in enumerate(enc.EFFECTS)}
    single_turn = np.full(len(moves), -1, np.int64)
    quiet = logging.getLogger("poke-env").disabled
    logging.getLogger("poke-env").disabled = True  # every other name is an "unexpected effect"
    for i, name in enumerate(moves):
        effect = Effect.from_showdown_message(name)
        if effect in effect_index:
            single_turn[i] = effect_index[effect]
    logging.getLogger("poke-env").disabled = quiet
    fx_turn = np.array([e.ends_on_turn for e in enc.EFFECTS], bool)
    # rust/vgcbot_obs.rs (mod fx) numbers these effects as encoder.EFFECTS does
    names = [e.name for e in enc.EFFECTS]
    assert len(names) == 61 and [names.index(x) for x in ("PROTECT", "QUICK_GUARD", "WIDE_GUARD", "ENDURE")] == [0, 25, 26, 29]

    def index(table, name):
        names = pikapro.names(table, FORMAT)
        return [to_id(x) for x in names].index(name)

    return pikapro._pikapro.VgcTables(
        s_vocab, s_base, s_key, s_mega, i_vocab, i_stone, a_vocab,
        m_vocab, m_head, m_tail, m_type, m_status, m_maxpp, m_target, type_map, eff,
        single_turn, fx_turn, m_stall, index("moves", "curse"), index("moves", "pollenpuff"),
        index("abilities", "quarkdrive"), index("moves", "infestation"), m_extra,
    )


def observe(battle, side: int, vocab: Vocab | None = None) -> dict[str, np.ndarray]:
    """`side`'s observation of a pikapro battle: encode_battle's dict, plus what a
    choice needs ("_switch_pos", "_move_slot": see choice()); strip() drops those."""
    obs = battle.vgc_obs(side, tables(vocab))
    if game.TERA:
        obs["tera"] = obs["_tera"]
    return obs


def strip(obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The observation the model reads (without the choice helpers)."""
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _slot_choice(obs: dict, pos: int, a: int) -> str:
    if a == enc_actions.PASS:
        return "pass"
    if enc_actions.SWITCH_START <= a < enc_actions.SWITCH_END:
        p = int(obs["_switch_pos"][a - 1])
        return f"switch {p}" if p else "pass"
    d = enc_actions.decode_action(a)
    if obs["_locked"][pos]:  # locked in, Struggle, recharge: the one move, which takes no target
        return "move 1 terastallize" if d["gimmick"] == 4 else "move 1"
    slot = int(obs["_move_slot"][pos][d["move"]]) or 1
    out = f"move {slot}"
    target = d["target"] or int(obs["_default_target"][pos][d["move"]])
    if target:
        out += f" {target}"
    if d["gimmick"] == 1:
        out += " mega"
    elif d["gimmick"] == 4:
        out += " terastallize"
    return out


def choice(obs: dict, a1: int, a2: int) -> str:
    """The Showdown choice for the network's actions (poke-env's action_to_order, without poke-env)."""
    return f"{_slot_choice(obs, 0, a1)}, {_slot_choice(obs, 1, a2)}"


def preview_choice(picks: list[int]) -> str:
    return "team " + "".join(str(i + 1) for i in picks)


def potential(obs: dict) -> float:
    """encoder.potential from the observation: HP balance in [-1, 1]."""
    x = obs["mon_x"]
    present = obs["present"]
    ours = [k for k in range(6) if present[k] and (x[k, 8] > 0 or x[k, 7] > 0)][:4]
    own_hp = float(sum(x[k, 6] for k in ours))
    seen = [k for k in range(6, 12) if present[k] and x[k, 7] > 0][:4]
    opp_hp = float(sum(x[k, 6] for k in seen)) + max(0, 4 - len(seen))
    return (own_hp - opp_hp) / 4.0


def opponent_labels(battle, side: int, steps: list[dict]) -> None:
    """player.label_opponent_actions, from the engine's log instead of a poke-env battle."""
    role = ("p1", "p2")[side]
    messages = [line.split("|") for line in battle.log(role)]
    choices = enc.opponent_choices_from(messages, ("p2", "p1")[side])
    for s in steps:
        if s.get("kind", "turn") != "turn":
            continue
        if s.get("force"):
            s["opp"] = np.full(2, -1, np.int64)
        else:
            s["opp"] = enc.opponent_action_labels(s["obs"], choices.get(s["turn"]))


__all__ = ["available", "tables", "observe", "strip", "choice", "preview_choice", "potential", "opponent_labels"]

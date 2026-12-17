"""Opponent-action labels read from the battle log."""

from types import SimpleNamespace

import numpy as np

from vgcbot.encoder import OPP_SWITCH, opponent_action_labels, opponent_choices, turn_events
from vgcbot.vocab import default_vocab


def fake_battle(lines, opponent_role="p2"):
    return SimpleNamespace(_replay_data=[l.split("|") for l in lines], opponent_role=opponent_role)


LOG = [
    "|poke|p2|Machamp, L50",
    "|turn|1",
    "|move|p2a: Passimian|Close Combat|p1b: Absol",
    "|faint|p1b: Absol",
    "|move|p2b: Machamp|Dynamic Punch|p1a: Hippowdon",
    "|move|p1a: Hippowdon|Stealth Rock|p2b: Machamp",
    "|upkeep",
    "|switch|p1b: Pawmot|Pawmot, L50, M|156/156",
    "|turn|2",
    "|switch|p2b: Emolga|Emolga, L50, M|100/100",
    "|move|p2a: Passimian|Close Combat|p1b: Pawmot",
    "|faint|p2a: Passimian",
    "|upkeep",
    "|switch|p2a: Lopunny|Lopunny, L50, F|100/100",
    "|turn|3",
    "|cant|p2a: Lopunny|par",
    "|move|p2b: Oricorio|Quiver Dance|p2b|[from]ability: Dancer",
    "|move|p2b: Emolga|Thunderbolt|p1b: Pawmot",
]


def test_turn_events_split_on_turn_markers():
    ev = turn_events(fake_battle(LOG))
    assert sorted(ev) == [1, 2, 3]
    assert ev[1][0][1] == "move" and ev[3][0][1] == "cant"


def test_opponent_choices_first_action_before_upkeep():
    ch = opponent_choices(fake_battle(LOG))
    assert ch[1] == [("move", "closecombat"), ("move", "dynamicpunch")]
    # Turn 2: slot b switched; slot a's replacement came after |upkeep|.
    assert ch[2] == [("move", "closecombat"), ("switch", "")]
    # Turn 3: slot a could not move; a Dancer copy is not a choice.
    assert ch[3] == [None, None]


def test_opponent_choices_from_the_other_side():
    ch = opponent_choices(fake_battle(LOG, opponent_role="p1"))
    assert ch[1] == [("move", "stealthrock"), None]


def test_labels_index_the_encoded_moves():
    v = default_vocab()
    moves = np.zeros((12, 4), np.int64)
    moves[6] = [v.move_id(m) for m in ("knockoff", "closecombat", "uturn", "protect")]
    moves[7] = [v.move_id(m) for m in ("dynamicpunch", "protect", "", "")]
    obs = {"target_idx": np.array([1, 0, -1, 6, 7]), "moves": moves}
    y = opponent_action_labels(obs, [("move", "closecombat"), ("move", "dynamicpunch")], v)
    assert y.tolist() == [1, 0]
    y = opponent_action_labels(obs, [("switch", ""), ("move", "thunderbolt")], v)
    assert y.tolist() == [OPP_SWITCH, -1]  # a move it is not known to have: no label
    assert opponent_action_labels(obs, None, v).tolist() == [-1, -1]

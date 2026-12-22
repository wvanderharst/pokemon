"""What the bot says about its turn in the battle chat (vgcbot/commentary.py)."""

from types import SimpleNamespace

import numpy as np

from vgcbot import commentary
from vgcbot.actions import move_action
from vgcbot.vocab import default_vocab


def _obs(own, foes, moves):
    v = default_vocab()
    obs = {"species": np.zeros(12, int), "present": np.zeros(12, bool), "mon_x": np.zeros((12, 20)),
           "moves": np.zeros((12, 4), int), "own_active_idx": np.array([0, 1])}
    for k, sp in [*enumerate(own), *((6 + i, s) for i, s in enumerate(foes))]:
        obs["species"][k], obs["present"][k] = v.species_id(sp), True
    for base in (0, 6):
        for s in (0, 1):
            obs["mon_x"][base + s, commentary.SLOT + s] = obs["mon_x"][base + s, commentary.REVEALED] = 1
    for k in range(12):
        obs["moves"][k] = [v.move_id(m) for m in moves]
    return obs


def test_lines_say_what_was_considered():
    mine = _obs(["rillaboom", "basculegion", "garchomp"], ["regidrago", "talonflame"], ["fakeout", "lastrespects", "protect", "earthquake"])
    yours = _obs(["regidrago", "talonflame"], ["rillaboom", "basculegion"], ["dragonenergy", "earthpower", "protect", "bravebird"])
    cands = [(move_action(0, 2), move_action(1, 1)), (move_action(0, 2), move_action(1, -1)), (3, move_action(2, 0))]
    node = SimpleNamespace(obs=mine, opp_obs=yours, cands=cands, prior=np.array([0.95, 0.0002, 0.05]), scores=[0.1, 0.03, 0.2],
                           opp=[((move_action(0, 0), move_action(3, 2)), 0.7)])
    played, before, after, you = commentary.lines(4, node, 2)
    assert played == "Turn 4, I played: Rillaboom switches to a Pokémon in the back + Basculegion Protect"
    assert "1) 95% Rillaboom Fake Out on Talonflame + Basculegion Last Respects on Regidrago" in before
    assert "2) <1% Rillaboom Fake Out on Talonflame + Basculegion Last Respects on its partner Rillaboom" in before
    assert after.index("switches") < after.index("Fake Out") and "1) 20%" in after
    assert "1) 70% Regidrago Dragon Energy + Talonflame Brave Bird on Basculegion" in you
    assert all(len(x) <= 300 for x in (played, before, after, you))


def test_a_seen_switch_in_is_named():
    obs = _obs(["rillaboom", "basculegion", "garchomp"], [], ["fakeout"] * 4)
    obs["mon_x"][2, commentary.REVEALED] = 1
    assert commentary.action(obs, 3, 0) == "Rillaboom switches to Garchomp"

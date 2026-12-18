"""Every Pokémon in the team pools has one of its own abilities (not its Mega's)."""

import pytest

pytest.importorskip("poke_env")

from vgcbot import teams as T  # noqa: E402
from vgcbot.vocab import DATA_DIR  # noqa: E402


@pytest.mark.parametrize("pool", ["teams_regmd.packed", "teams_meta.packed", "teams_tournament.packed"])
def test_pool_abilities_are_legal(pool):
    bad = []
    for team in T.load_pool(DATA_DIR / pool):
        for mon in team.split("]"):
            f = mon.split("|")
            legal = T.legal_abilities(f[1] or f[0])
            if legal and T._id(f[3]) not in legal:
                bad.append((f[1] or f[0], f[3]))
    assert not bad, bad[:10]


def test_own_ability():
    usage = {"charizard": {"blaze": 10, "solarpower": 2}}
    assert T.own_ability("Charizard", "Drought", usage) == "Blaze"
    assert T.own_ability("Charizard", "Solar Power", usage) == "Solar Power"
    assert T.own_ability("Golisopod", "Tough Claws") == "Emergency Exit"
    team = "Gengar||Gengarite|Shadow Tag|Protect|Timid|||||50|]Incineroar||Sitrus Berry|Intimidate|Fake Out|Careful|||||50|"
    assert T.fix_team(team).split("]")[0].split("|")[3] == "Cursed Body"
    assert T.fix_team(team).split("]")[1] == team.split("]")[1]

"""The meta-like team generator (scripts/meta_teams.py) on a small made-up usage table."""
import importlib.util
import random
from pathlib import Path

spec = importlib.util.spec_from_file_location("meta_teams", Path(__file__).resolve().parents[1] / "scripts" / "meta_teams.py")
meta_teams = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meta_teams)


def mon(usage, items, moves, mates, spread="Adamant:2/32/0/0/0/32"):
    return {"usage": usage, "Raw count": 100, "Abilities": {"intimidate": 100}, "Items": items,
            "Spreads": {spread: 100}, "Moves": moves, "Teammates": mates}


STATS = {"data": {
    "Incineroar": mon(0.5, {"sitrusberry": 90, "safetygoggles": 10}, {"fakeout": 100, "partingshot": 95, "flareblitz": 90, "knockoff": 60, "protect": 20}, {"Rillaboom": 80}),
    "Rillaboom": mon(0.4, {"miracleseed": 60, "sitrusberry": 40}, {"fakeout": 100, "grassyglide": 100, "woodhammer": 80, "uturn": 50, "protect": 30}, {"Incineroar": 80}),
    "Charizard-Mega-Y": mon(0.3, {"charizarditey": 100}, {"heatwave": 100, "protect": 100, "solarbeam": 70, "weatherball": 90, "flamethrower": 50}, {}, "Modest:2/0/0/32/0/32"),
    "Garchomp": mon(0.3, {"choicescarf": 50, "garchompite": 50}, {"earthquake": 90, "rockslide": 90, "dragonclaw": 80, "protect": 50, "dracometeor": 20}, {}),
    "Indeedee-F": mon(0.2, {"rockyhelmet": 80, "sitrusberry": 20}, {"followme": 100, "trickroom": 60, "helpinghand": 80, "psychic": 80, "protect": 40}, {}),
    "Indeedee": mon(0.1, {"psychicseed": 100}, {"expandingforce": 100, "followme": 50, "protect": 80, "trickroom": 40, "shadowball": 50}, {}),
    "Kingambit": mon(0.3, {"lifeorb": 60, "blackglasses": 40}, {"kowtowcleave": 100, "suckerpunch": 100, "ironhead": 70, "protect": 60, "swordsdance": 30}, {}),
    "Salamence-Mega": mon(0.2, {"salamencite": 100}, {"protect": 100, "hypervoice": 100, "tailwind": 70, "dracometeor": 70, "flamethrower": 30}, {}, "Modest:2/0/0/32/0/32"),
}}
STONES = {"charizarditey": "Charizard", "garchompite": "Garchomp", "salamencite": "Salamence"}
CATS = {"flareblitz": "Physical", "heatwave": "Special", "solarbeam": "Special", "weatherball": "Special",
        "flamethrower": "Special", "dracometeor": "Special", "hypervoice": "Special"}


def test_teams_keep_the_clauses_and_the_stats():
    gen = meta_teams.Generator(STATS, STONES, CATS)
    rng = random.Random(0)
    incineroars = fake_out = 0
    for _ in range(200):
        sets = gen.team(rng)
        assert len(sets) == 6
        keys = [meta_teams.species_clause_key(s["species"]) for s in sets]
        assert len(set(keys)) == 6, keys                      # Species Clause, Indeedee forms count once
        items = [s["item"] for s in sets if s["item"]]
        assert len(items) == len(set(items))                 # Item Clause
        assert sum(s["item"] in STONES for s in sets) <= 2   # at most two Mega Stones
        for s in sets:
            assert len(s["moves"]) == 4 and len(set(s["moves"])) == 4
            if s["item"] == "charizarditey":
                assert s["species"] == "Charizard"           # the form that Mega Evolves
        for s in sets:
            if s["species"] == "Incineroar":
                incineroars += 1
                fake_out += "fakeout" in s["moves"]
        line = meta_teams.packed(sets)
        assert line.count("]") == 5
    assert incineroars > 50 and fake_out == incineroars     # a move everyone runs is always kept

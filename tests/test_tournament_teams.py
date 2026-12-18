"""Converting tournament team lists (scripts/tournament_teams.py), on made-up data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import tournament_teams as tt  # noqa: E402


def test_default_points_follow_the_nature():
    for nature in tt.NATURES:
        p = tt.default_points(nature)
        assert sum(p) <= 66 and max(p) <= 32 and min(p) >= 0
    hp, atk, de, spa, spd, spe = tt.default_points("Adamant")
    assert atk == 32 and spe == 32
    hp, atk, de, spa, spd, spe = tt.default_points("Brave")  # lowers Speed: HP instead
    assert atk == 32 and hp == 32 and spe == 0


def test_spread_prefers_the_most_used_with_the_nature():
    stats = {"Incineroar": {"Spreads": {"Careful:32/0/6/0/3/25": 10, "Careful:30/0/13/0/21/2": 4,
                                        "Sassy:31/0/24/0/11/0": 20}}}
    assert tt.spread(stats, "Incineroar", "Careful") == [32, 0, 6, 0, 3, 25]
    assert tt.spread(stats, "Incineroar", "Adamant") == tt.default_points("Adamant")
    assert tt.spread(stats, "Pikachu", "Timid") == tt.default_points("Timid")


def _mon(i, **kw):
    m = {"id": f"mon{i}", "name": f"Mon{i}", "item": f"Item{i}", "ability": "Ab", "attacks": ["A", "B", "C", "D"],
         "nature": "Jolly"}
    m.update(kw)
    return m


def test_convert_maps_names_and_mega_forms():
    deck = [_mon(i) for i in range(5)] + [_mon(5, id="floette", item="Floettite")]
    canon = {"species": {**{f"mon{i}": f"Mon{i}" for i in range(5)}, "floette": "Floette"},
             "items": {**{f"Item{i}": f"Item{i}" for i in range(5)}, "Floettite": "Floettite"},
             "abilities": {"Ab": "Ab"}, "moves": {m: m for m in "ABCD"}, "natures": {"Jolly": "Jolly"}}
    sets = tt.convert(deck, canon, {"floettite": "Floette-Eternal"}, {})
    assert sets is not None and len(sets) == 6
    assert sets[5]["species"] == "Floette-Eternal" and sets[5]["item"] == "Floettite"
    assert sets[0]["evs"] == [str(x) for x in tt.default_points("Jolly")]
    # an unknown move makes the list incomplete
    deck[0]["attacks"] = ["A", "B", "C", "Nope"]
    assert tt.convert(deck, canon, {}, {}) is None
    assert tt.convert(deck[:5], canon, {}, {}) is None


def test_side_formats_are_skipped_by_name():
    for name in ("Off Meta Fight Club #15", "UNDERDOG CUP #4 - Banlist Tournament", "Monotype Monday"):
        assert tt.SKIP.search(name), name
    for name in ("Alpensee Tour (Reg M-D) #88", "Tenki's Cart Weekly #131 - Reg M-D"):
        assert not tt.SKIP.search(name), name

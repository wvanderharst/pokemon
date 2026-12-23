"""vgcbot.board: a position put in by hand becomes a battle that shows it."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")

from vgcbot import board, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.board import Analyst, Board, BoardError, build  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(pikapro.Battle, "show_mon"), reason="pikapro without show_mon")

US = """Garchomp||Choice Scarf|Rough Skin|Dragon Claw,Earthquake,Stomping Tantrum,Rock Slide|Jolly|2,32,,,,32||||50|
Incineroar||Sitrus Berry|Intimidate|Fake Out,Protect,Parting Shot,Flare Blitz|Careful|32,2,,,32,||||50|
Charizard||Charizardite Y|Blaze|Heat Wave,Solar Beam,Protect,Weather Ball|Timid|2,,,32,,32||||50|
Farigiraf||Colbur Berry|Armor Tail|Psychic,Trick Room,Helping Hand,Hyper Voice|Quiet|32,,,32,2,||||50|
Whimsicott||Focus Sash|Prankster|Moonblast,Tailwind,Encore,Protect|Timid|2,,,32,,32||||50|
Kingambit||Life Orb|Defiant|Kowtow Cleave,Sucker Punch,Iron Head,Protect|Adamant|32,32,,,2,||||50|""".replace("\n", "]")


@pytest.fixture(scope="module")
def analyst():
    torch.manual_seed(0)
    return Analyst(build_model(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval())


def _dict(**kw):
    side = {"team": US, "active": [0, 1], "bench": [2, 3], "mons": {}}
    d = {"turn": 3, "sides": [dict(side, mons={}), dict(side, mons={})]}
    d.update(kw)
    return d


def _build(analyst, d):
    return build(Board.from_dict(d), analyst.me, analyst.them)


def _mon(m, side, i):
    return next(x for x in m.b.state().sides[side].team if x.id == i)


def test_shows_what_was_put_in(analyst):
    d = _dict(turn=6, weather=["rain", 2], terrain=["grassy", 4], trickroom=3)
    d["sides"][0]["mons"] = {0: {"hp": 40, "status": "brn", "boosts": {"atk": -1, "spe": 2}}, 2: {"hp": 0}, 3: {"hp": 70, "item": False, "seen": True}}
    d["sides"][1].update(active=[2, 1], bench=[0], conditions={"tailwind": 2, "auroraveil": 6})
    d["sides"][1]["mons"] = {2: {"mega": True, "hp": 55}, 1: {"fresh": True, "item": False}, 0: {"hp": 0, "seen": True}}
    m = _build(analyst, d)
    st = m.b.state()
    f, ours, theirs = st.field, st.sides[0], st.sides[1]
    assert (m.b.turn, str(f.weather), f.weather_turns, str(f.terrain), f.terrain_turns, f.trick_room_turns) == (6, "Rain", 2, "Grassy", 4, 3)
    assert (theirs.conditions.tailwind, theirs.conditions.aurora_veil, ours.conditions.tailwind) == (2, 6, 0)
    g = _mon(m, 0, 0)
    assert g.hp == round(0.4 * board._max_hp(g)) and (g.boosts.atk, g.boosts.spe) == (-1, 2) and "Burn" in str(g.status)
    assert _mon(m, 0, 2).hp == 0 and _mon(m, 1, 0).hp == 0 and _mon(m, 0, 3).item is None
    assert "Mega" in str(_mon(m, 1, 2).species) and _mon(m, 1, 1).item is None and _mon(m, 1, 1).active_move_actions == 0
    assert [ours.team[p].id for p in ours.active[:2]] == [0, 1] and [theirs.team[p].id for p in theirs.active[:2]] == [2, 1]
    # and the network sees it: both players' observations have the hp and the fainted
    for s in (0, 1):
        x = sim.fast_obs(m, s)["mon_x"]
        assert np.isclose(x, 0.4, atol=0.011).any(-1).any()


def test_one_pokemon_left_on_each_side(analyst):
    d = _dict(turn=2)
    for s in (0, 1):
        d["sides"][s].update(active=[None, 1] if s else [1, None], bench=[0, 2, 3], mons={i: {"hp": 0} for i in (0, 2, 3)})
    m = _build(analyst, d)
    assert [[p is not None for p in m.b.state().sides[s].active[:2]] for s in (0, 1)] == [[True, False], [False, True]]
    assert m.b.turn > 2  # three can't have fainted in one turn


def test_last_move_locks_a_choice_item_and_fake_out_is_gone(analyst):
    legal = lambda m: sim.fast_obs(m, 0)["mask"]  # noqa: E731
    fake_out = slice(7, 12)  # the first move, without a gimmick
    free = legal(_build(analyst, _dict()))
    assert free[0, 7:27].reshape(4, 5).any(1).all() and not free[1, fake_out].any()
    d = _dict()
    d["sides"][0]["mons"] = {0: {"last": 1}, 1: {"fresh": True}, 2: {"seen": True}}
    m = legal(_build(analyst, d))
    assert m[0, 7:27].reshape(4, 5).any(1).tolist() == [False, True, False, False] and m[1, fake_out].any()


def test_positions_of_real_games_look_the_same(analyst):
    """A game's positions, put on the board: the same moves are possible, the same Pokémon stand there."""
    a, seen, wrong = analyst.me, [], []

    class Hook:
        fast = True

        def __call__(self, i, m):
            if m.b.turn < 1 or not all(m.b.request_kind(s) == "move" for s in (0, 1)):
                return
            d = board.to_dict(m)
            if any(x.get("mega") and x.get("fresh") for s in d["sides"] for x in s["mons"].values()):
                return  # refused (see Board.check)
            k = build(Board.from_dict(d), analyst.me, analyst.them)
            seen.append(m.b.turn)
            for s in (0, 1):
                o, p = sim.fast_obs(m, s), sim.fast_obs(k, s)
                hp = [np.asarray(q["mon_x"], float)[:, 119:127] for q in (o, p)]  # protects, first turn, mega, item
                for q in hp:
                    q[:, 2:4] = 0  # recharging or charging a move: not on the board
                    q[[i for i in range(12) if i not in d["sides"][s]["active"]], 1] = 0  # ours on the field: the first turn
                if not (o["items"] == p["items"]).all() or np.abs(hp[0] - hp[1]).max() > 0.01:
                    wrong.append((m.b.turn, s, [(int(i), int(j) + 119) for i, j in np.argwhere(np.abs(hp[0] - hp[1]) > 0.01)]))

    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:40])
    sim.play([sim.Game(a, analyst.them)] * 3, teams, concurrency=3, seed=5, hook=Hook())
    assert len(seen) >= 10 and len(wrong) <= 0.1 * len(seen), wrong


@pytest.mark.parametrize("change, says", [
    (lambda d: d["sides"][0].update(bench=[2]), "all four"),
    (lambda d: d["sides"][0].update(bench=[2, 0]), "two places"),
    (lambda d: d["sides"][1]["mons"].update({0: {"hp": 0}}), "fainted"),
    (lambda d: d["sides"][1].update(active=[0, None]), "empty slot"),
    (lambda d: d["sides"][0]["mons"].update({0: {"mega": True}}), "Mega Stone"),
    (lambda d: d["sides"][0]["mons"].update({0: {"boosts": {"atk": 9}}}), "stages"),
    (lambda d: d["sides"][0].update(team="nonsense"), "can't be played"),
    (lambda d: d.update(weather=["fog", 3]), "weather"),
    (lambda d: d["sides"][0]["mons"].update({0: {"encore": [1, 9]}}), "Encore"),
    (lambda d: d["sides"][0]["mons"].update({0: {"disable": [1, 2], "fresh": True}, 2: {"seen": True}}), "just came in"),
    (lambda d: d.pop("sides"), "can't read"),
])
def test_impossible_boards_are_explained(analyst, change, says):
    d = _dict()
    change(d)
    with pytest.raises(BoardError, match=says):
        _build(analyst, d)


def test_page_and_advice(analyst):
    from vgcbot.board_server import handler, serve

    srv = serve(analyst, [US], 0)
    port = srv.server_address[1]
    srv.RequestHandlerClass = handler(analyst, [US], port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def ask(path, body=None, host=None):
        r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(),
                                   {"Content-Type": "application/json", **({"Host": host} if host else {})})
        try:
            with opener.open(r, timeout=60) as f:
                return f.status, f.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        assert b"analysis board" in ask("/")[1] and ask("/", host="evil.example")[0] == 403
        code, team = ask("/api/sample")
        assert code == 200 and [x["mega"] for x in json.loads(team)["mons"]] == [False, False, True, False, False, False]
        code, out = ask("/api/analyse", _dict())
        out = json.loads(out)
        assert code == 200 and out["kind"] == "turn" and sum(x["play"] for x in out["moves"]) == pytest.approx(1)
        assert 0 <= out["win"] <= 1 and out["answers"]
        code, out = ask("/api/analyse", _dict(sides=[{"team": US}, {"team": US}]))
        assert code == 200 and json.loads(out)["kind"] == "preview"
        code, out = ask("/api/analyse", {"sides": []})
        assert code == 400 and "two sides" in json.loads(out)["error"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_links_to_pastes(monkeypatch):
    from vgcbot import board_server as srv

    asked = []
    monkeypatch.setattr(srv, "fetch", lambda url: asked.append(url) or "a team\r\n")
    for link in ("https://pokepast.es/0123456789abcdef", "pokepast.es/0123456789abcdef/raw", "https://pastebin.com/AbCd1234",
                 "https://pastebin.com/raw/AbCd1234 "):
        assert srv.team_text(link).strip() == "a team"
    assert asked == ["https://pokepast.es/0123456789abcdef/raw"] * 2 + ["https://pastebin.com/raw/AbCd1234"] * 2
    for link in ("https://example.com/AbCd1234", "http://localhost:8000/x", "https://pastebin.com.evil.example/AbCd1234"):
        with pytest.raises(BoardError, match="only open links"):
            srv.team_text(link)
    assert srv.team_text(US) == US and len(asked) == 4
    asked.clear()
    monkeypatch.setattr(srv, "fetch", lambda url: asked.append(url) or "]" + json.dumps({"team": US}))
    for link in ("https://psim.us/t/123", "https://play.pokemonshowdown.com/t/123", "<<view-team-123>>", "https://teams.pokemonshowdown.com/view/123"):
        assert srv.team_text(link) == US
    assert srv.team_text("psim.us/t/123-ab12") == US
    assert [u.split("?")[1] for u in asked] == ["teamid=123&password="] * 4 + ["teamid=123&password=ab12"]
    monkeypatch.setattr(srv, "fetch", lambda url: ']{"actionerror": "no"}')
    with pytest.raises(BoardError, match="private"):
        srv.team_text("psim.us/t/123")


def test_a_pasted_export():
    from vgcbot.board_server import team_info

    out = []
    for m in US.split("]"):
        f = m.split("|")
        out.append(f"Nick ({f[0]}) (M) @ {f[2]}\nAbility: {f[3]}\nLevel: 50\n{f[5]} Nature\n" + "\n".join(f"- {x}" for x in f[4].split(",")))
    text, want = "\n\n".join(out), team_info(US)["mons"]
    name = "=== [gen9championsvgc2026regmd] My team ===\n\n"
    for t in (text, name + text + "\n\n\n", text.replace("\n", "  \r\n"), "gen9championsvgc2026regmd]My team|" + US):
        assert board.pack(t) == board.pack(t.strip())
        got = team_info(board.pack(t))["mons"]
        assert [(m["name"], m["item"], m["moves"], m["mega"]) for m in got] == [(m["name"], m["item"], m["moves"], m["mega"]) for m in want]
    with pytest.raises(BoardError, match="more than one team"):
        board.pack(name + text + "\n\n" + name + text)


def test_old_evs_become_stat_points():
    first = US.split("]")[0].split("|")
    first[6], first[8] = "4,252,,,,252", ",0,,,,"
    team = "]".join(["|".join(first), *US.split("]")[1:]])
    assert board.old_evs(team) and not board.old_evs(US)
    f = board.pack(team).split("]")[0].split("|")
    assert (f[6], f[8]) == ("1,32,,,,32", "")
    assert board.pack(US) == US


def test_encore_disable_and_perish_count(analyst):
    d = _dict()
    d["sides"][0]["mons"] = {0: {"encore": [1, 2], "perish": 2}, 1: {"disable": [3, 1], "perish": 1}}
    p = analyst.options(d)
    mine = p["board"]["sides"][0]["mons"]
    assert mine[0]["encore"] == [1, 2] and mine[0]["perish"] == 2 and mine[1]["disable"] == [3, 1]
    used = [{x["label"] for x in row if "switches" not in x["label"]} for row in p["options"][0]]
    assert used[0] == {"Garchomp Earthquake"} and not any("Flare Blitz" in x for x in used[1])
    p = _play(analyst, p, [["Garchomp Earthquake", "Incineroar Protect"], ["Garchomp Dragon Claw on Garchomp", "Incineroar Protect"]])
    assert p["kind"] == "replace" and "Your Incineroar fainted." in p["log"] and "Your Garchomp: Perish count 1." in p["log"]
    assert p["board"]["sides"][0]["mons"][0]["encore"] == [1, 1]


def _play(analyst, p, labels):
    ids = [None if o is None else [next(x["id"] for x in row if x["label"] == want) for row, want in zip(o, w)]
           for o, w in zip(p["options"], labels)]
    return analyst.play({"pos": p["pos"], "choices": ids})


def test_a_turn_with_average_luck(analyst):
    d = _dict()
    d["sides"][1]["bench"] = [2]
    p = analyst.options(d)
    turn = [["Garchomp Rock Slide", "Incineroar Protect"], ["Garchomp Dragon Claw on Garchomp", "Incineroar switches to Kingambit"]]
    a, b = _play(analyst, p, turn), _play(analyst, p, turn)
    assert a["log"] == b["log"] and a["board"] == b["board"] and a["board"]["turn"] == 4  # always the same
    assert "Their Kingambit came in (100%)." in a["log"] and not any("missed" in x or "flinched" in x or "critical" in x for x in a["log"])
    assert a["board"]["sides"][1]["active"] == [0, 5]
    # a second Protect in a row fails: a third is less than a half
    c = _play(analyst, a, [["Garchomp Rock Slide", "Incineroar Protect"], ["Garchomp Dragon Claw on Incineroar", "Kingambit Protect"]])
    assert "But it failed." in c["log"]
    # advice for both sides, there and on the first board again
    for pos, side in ((a["pos"], 0), (a["pos"], 1), (p["pos"], 0)):
        out = analyst.analyse({"pos": pos, "side": side})
        assert out["side"] == side and out["moves"] and all(len(x["actions"]) == 2 for x in out["moves"] + out["answers"])


def test_the_opponents_back_is_chosen_until_four_were_seen(analyst):
    d = _dict()
    d["sides"][1]["bench"] = [2]
    p = analyst.options(d)
    names = lambda p: {x["label"].split(" to ")[1] for x in p["options"][1][0] if "switches" in x["label"]}  # noqa: E731
    assert names(p) == {"Charizard", "Farigiraf", "Whimsicott", "Kingambit"} and set(p["board"]["sides"][1]["mons"]) == {0, 1, 2}
    p = _play(analyst, p, [["Garchomp Rock Slide", "Incineroar Protect"], ["Garchomp switches to Whimsicott", "Incineroar Protect"]])
    assert names(p) == {"Garchomp", "Charizard"} and p["board"]["sides"][1]["active"][0] == 4


def test_whole_battles_play_out(analyst):
    import random

    r, ends = random.Random(2), 0
    for g in range(4):
        d = _dict(turn=1)
        d["sides"][1]["bench"] = []
        p = analyst.options({**d, "begin": True})
        assert any("Intimidate" in x for x in p["log"]) and p["board"]["sides"][0]["mons"][0]["boosts"] == {"atk": -1}
        for _ in range(120):
            if p["kind"] == "over":
                ends += 1
                break
            for _ in range(60):
                try:
                    p = analyst.play({"pos": p["pos"], "choices": [o and [r.choice(row)["id"] for row in o] for o in p["options"]]})
                    break
                except BoardError as e:
                    assert "together" in str(e) or "four" in str(e)
            else:
                raise AssertionError(p["options"])
    assert ends == 4
    with pytest.raises(board.Gone):
        analyst.options({"pos": "nothing"})
    with pytest.raises(BoardError, match="over"):
        analyst.play({"pos": p["pos"], "choices": [[0, 0], [0, 0]]})


def test_other_devices_need_the_code(analyst, tmp_path):
    import http.client
    import threading

    from vgcbot.board_server import handler, home_code, serve

    code = home_code(tmp_path / "code")
    assert len(code) >= 16 and home_code(tmp_path / "code") == code
    with pytest.raises(ValueError):
        handler(analyst, [US], 1, "127.0.0.1")
    srv = serve(analyst, [US], 0, "127.0.0.1", code)
    port = srv.server_address[1]
    srv.RequestHandlerClass = handler(analyst, [US], port, "127.0.0.1", code)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def ask(path, method="GET", **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, body="{}" if method == "POST" else None, headers={"Content-Type": "application/json", **headers})
        r = c.getresponse()
        r.read()
        return r

    try:
        for path, method in (("/", "GET"), ("/wrong", "GET"), ("/api/sample", "GET"), ("/api/options", "POST")):
            assert ask(path, method).status == 403
            assert ask(path, method, Cookie="board=wrong").status == 403
        assert ask("/" + code, Host="evil.example").status == 403
        r = ask("/" + code)
        cookie = r.getheader("Set-Cookie").split(";")[0]
        assert r.status == 303 and ask("/", Cookie=cookie).status == 200 and ask("/api/sample", Cookie="a=b; " + cookie).status == 200
    finally:
        srv.shutdown()

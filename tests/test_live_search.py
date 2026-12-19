from vgcbot.live_search import parse_input_log, parse_seed


def test_parse_seed():
    assert parse_seed("sodium,90bf") == bytes.fromhex("90bf".ljust(64, "0"))
    assert parse_seed([1, 2, 3, 4]) == (1, 2, 3, 4)
    assert parse_seed("gen5,0001000200030004") == (1, 2, 3, 4)


def test_parse_input_log():
    text = "\n".join([
        ">version abc",
        '>start {"formatid":"gen9championsvgc2026regmd","seed":"sodium,00ff"}',
        '>player p1 {"name":"a","team":"TEAM1"}',
        '>player p2 {"name":"b","team":"TEAM2"}',
        ">p1 team 1, 2, 3, 4",
        ">p2 team 4, 3, 2, 1",
        ">p1 move 1 1, move 2 2",
        '>chat hello',
    ])
    seed, teams, choices = parse_input_log(text)
    assert len(seed) == 32 and teams == ["TEAM1", "TEAM2"]
    assert choices == [(0, "team 1, 2, 3, 4"), (1, "team 4, 3, 2, 1"), (0, "move 1 1, move 2 2")]

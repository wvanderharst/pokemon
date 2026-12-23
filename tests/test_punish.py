"""vgcbot.punish: every legal reply, and what a punished candidate loses."""
import random

import numpy as np
import pytest
import torch

pytest.importorskip("pikapro")

from vgcbot import counted, punish, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.branch import legal_turn  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not counted.available(), reason="pikapro without the search in Rust")


def _play(rule, monkeypatch, fake=None):
    torch.manual_seed(0)
    a = sim.make_agent("neural", InferenceBatcher(
        build_model(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval(), greedy=True))
    nodes, plain = [], punish.rescore

    def spy(c, n, r):
        before = list(n.scores)
        plain(c, n, r)
        nodes.append((n, before))

    monkeypatch.setattr(punish, "rescore", spy)
    if fake:
        monkeypatch.setattr(punish, "scan", fake)
    hook = counted.CountedLookahead([a], candidates=3, opponent_options=3, robust=counted.Robust(other=0), punish=rule, seed=1)
    _, st = sim.play([sim.Game(a, sim.make_agent("neural", a.batcher))] * 2, sim.usable_teams(load_pool("data/teams_tournament.packed")[:60]),
                     concurrency=2, seed=3, hook=hook)
    assert st.errors == 0 and nodes
    return nodes


def test_replies_are_legal_and_playable(monkeypatch):
    seen = []
    real = punish.scan

    def scan(c, n, ours, theirs):
        v = real(c, n, ours, theirs)
        seen.append((n, theirs, v))
        return v

    _play(counted.Punish(candidates=1, drop=2.0), monkeypatch, scan)
    for n, theirs, v in seen:
        assert len(set(theirs)) == len(theirs) and all(legal_turn(n.opp_obs, *c) for c in theirs)
        assert set(punish.replies(n.opp_obs)) <= set(theirs)
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1


def test_a_punished_candidate_loses_its_share(monkeypatch):
    def scan(c, n, ours, theirs):  # the last reply wins outright for them, the others are even
        v = np.full((1, len(theirs)), 0.5)
        v[0, -1] = 0.1
        return v

    rule = counted.Punish(candidates=1, top=1, lost=0.0)
    for n, before in _play(rule, monkeypatch, scan):
        new = set(punish.replies(n.opp_obs)) - {c for c, _ in n.opp}
        if n.table is None or not new:
            continue
        assert n.danger[0][0] in new and n.danger[0][1] == pytest.approx(0.4 * rule.trust)
        assert n.scores[0] == pytest.approx(before[0] - rule.weight * 0.4 * rule.trust)
        assert n.scores[1:] == before[1:]


def test_a_reply_that_decides_the_game_counts_in_full(monkeypatch):
    first = []

    def scan(c, n, ours, theirs):
        v = np.full((1, len(theirs)), 0.5)
        if n.cands:  # not one of the new guesses
            first[:] = [n.cands[0]]
        if ours[0] == first[0]:
            v[0, -1] = 0.1
        return v

    rule = counted.Punish(candidates=1, top=1)
    for n, before in _play(rule, monkeypatch, scan):
        if n.table is None or not set(punish.replies(n.opp_obs)) - {c for c, _ in n.opp}:
            continue
        assert n.lost == {0} and n.scores[0] == pytest.approx(before[0] - 0.4 * rule.trust)
    rng, u, x = random.Random(0), np.array([0.50, 0.51, 0.3]), np.array([0.9, 0.05, 0.05])
    picks = lambda lost: {counted.robust_choice(u, x, counted.Robust(), rng, lost=lost) for _ in range(300)}  # noqa: E731
    assert picks(()) == {0, 1} and picks({0}) == {1}


def test_with_every_option_lost_it_looks_further(monkeypatch):
    seen = {}

    def scan(c, n, ours, theirs):
        v = np.full((1, len(theirs)), 0.5)
        if n.cands:
            seen["six"] = set(n.cands) if len(n.cands) <= 3 else seen["six"]
        if ours[0] in seen["six"]:
            v[0, -1] = 0.1
        return v

    wider = 0
    for n, before in _play(counted.Punish(top=1), monkeypatch, scan):
        assert len(n.cands) == len(n.scores) == len(n.danger) == len(n.prior) == len(n.mix)
        if len(n.cands) > len(before):
            wider += 1
            assert n.lost == set(range(len(before))) and len(set(n.cands)) == len(n.cands)
            assert n.table.shape == (len(n.cands), len(n.opp)) and not any(n.danger[len(before):])
    assert wider


def test_only_the_networks_own_choice_may_hit_the_partner():
    move = lambda m, t: 7 + 5 * m + t + 2  # noqa: E731
    from vgcbot.vocab import default_vocab

    v = default_vocab()
    obs = {"own_active_idx": np.array([0, 1]),
           "moves": np.array([[v.move_id(x) for x in ("liquidation", "helpinghand", "pollenpuff", "protect")]] * 2)}
    hit, help_, puff, foe = (move(0, -2), move(3, 0)), (move(1, -2), move(0, 1)), (move(2, -2), move(0, 1)), (move(0, 1), move(0, 2))
    hit2 = (move(3, 0), move(0, -1))
    cands, p = punish.spare_partner(obs, [foe, hit, help_, hit2, puff], [0.4, 0.3, 0.1, 0.1, 0.1], 3)
    assert cands == [foe, help_, puff] and p.sum() == pytest.approx(1) and p[0] == pytest.approx(4 / 6)
    assert punish.spare_partner(obs, [hit, foe], [0.6, 0.4], 6)[0] == [hit, foe]


def test_every_pokemon_gets_an_alternative():
    c = [(9, x) for x in range(20, 28)] + [(1, 20), (2, 21), (3, 20)]
    keep = [c[i] for i in punish.varied(c, list(range(len(c))), 6, 2)]
    assert keep == c[:6] + [(1, 20), (2, 21)]
    c = [(9, 20), (9, 21), (9, 22), (9, 23), (1, 20), (2, 20), (3, 20)]
    keep = [c[i] for i in punish.varied(c, list(range(len(c))), 6, 2)]
    assert keep == c[:6]  # both have two already
    c = [(9, x) for x in range(20, 30)]
    assert punish.varied(c, list(range(10)), 6, 2) == list(range(6))  # it has nothing else


def test_it_mixes_between_kinds_of_play():
    rule = counted.Robust()
    u, x = np.array([0.50, 0.50, 0.47, 0.40]), np.array([0.3, 0.3, 0.4, 0.0])
    kinds = ["protect", "protect", "attack", "switch"]
    w = counted.robust_mix(u, x, rule, None, (), kinds)
    assert np.flatnonzero(w).tolist() == [0, 2] and w[0] == pytest.approx(0.625 / 1.05)  # one Protect, no switch
    assert np.flatnonzero(counted.robust_mix(u, x, rule, None, {2}, kinds)).tolist() == [0]
    w = counted.robust_mix(u + 0.48, x, rule, None, (), kinds)  # won already: no games
    assert np.flatnonzero(w).tolist() == [0]


def test_off_by_default():
    assert counted.CountedLookahead([]).opts["punish"] is None

"""vgcbot.punish: every legal reply, and what a punished candidate loses."""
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
    hook = counted.CountedLookahead([a], candidates=3, opponent_options=3, robust=counted.Robust(), punish=rule, seed=1)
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

    rule = counted.Punish(candidates=1, top=1)
    for n, before in _play(rule, monkeypatch, scan):
        new = set(punish.replies(n.opp_obs)) - {c for c, _ in n.opp}
        if n.table is None or not new:
            continue
        assert n.danger[0][0] in new and n.danger[0][1] == pytest.approx(0.4 * rule.trust)
        assert n.scores[0] == pytest.approx(before[0] - rule.weight * 0.4 * rule.trust)
        assert n.scores[1:] == before[1:]


def test_off_by_default():
    assert counted.CountedLookahead([]).opts["punish"] is None

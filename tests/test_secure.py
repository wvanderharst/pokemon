"""vgcbot.secure: a mix that holds against an opponent who knows it."""
import numpy as np
import pytest
import torch

pytest.importorskip("pikapro")

from vgcbot import commentary, counted, punish, secure, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not counted.available(), reason="pikapro without the search in Rust")


def _nodes(monkeypatch, fake=None):
    torch.manual_seed(0)
    b = InferenceBatcher(build_model(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval(), greedy=True)
    a, nodes, plain = sim.make_agent("neural", b), [], secure.solve
    monkeypatch.setattr(secure, "solve", lambda c, n, r: (plain(c, n, r), nodes.append(n)))
    if fake:
        monkeypatch.setattr(secure, "scan", fake)
        monkeypatch.setattr(secure, "count", fake)
    hook = counted.CountedLookahead([a], secure=counted.Secure(candidates=4, other=1), seed=1)
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    _, st = sim.play([sim.Game(a, sim.make_agent("neural", b))], teams, concurrency=1, seed=3, hook=hook)
    assert st.errors == 0 and st.rejected == 0 and nodes and hook.decisions == len(nodes)
    return nodes


def test_plays_a_legal_mix(monkeypatch):
    for n in _nodes(monkeypatch):
        assert np.sum(n.mix) == pytest.approx(1) and len(n.mix) == len(n.cands) == len(n.scores)
        assert 0 <= n.value <= 1 and set(c for c, _ in n.opp) <= set(punish.replies(n.opp_obs))
        said = commentary.lines(1, n, 0)
        assert said[-1].startswith("If you knew that") and all(len(x) <= commentary.LIMIT for x in said)


def test_even_guessing_game_is_mixed_evenly(monkeypatch):
    # our option i beats every reply but those with index i mod 2: like matching pennies
    fake = lambda c, n, ours, theirs: np.array([[0.2 if (i + hash(t)) % 2 else 0.8 for t in theirs] for i in range(len(ours))])  # noqa: E731
    for n in _nodes(monkeypatch, fake):
        if len(n.cands) == 4 and len({hash(c) % 2 for c in punish.replies(n.opp_obs)}) == 2:
            assert 0.45 < n.value <= 0.5 and np.max(n.mix) < 0.7

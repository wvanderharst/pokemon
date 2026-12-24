"""vgcbot.mixed: the calculated mix, and the habit-knower that is told it."""
import numpy as np
import pytest
import torch

pytest.importorskip("pikapro")

from vgcbot import abuser, counted, mixed, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not counted.available(), reason="pikapro without the search in Rust")
TINY = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)


def test_solve_mixes_where_one_option_is_punished():
    x, v = mixed.solve([[1, 0], [0, 1]], [0.9, 0.1], pull=0.0)
    assert np.allclose(x, 0.5, atol=0.02) and abs(v - 0.5) < 0.02
    x, v = mixed.solve([[1, 0], [0.4, 0.4]], [0.5, 0.5], pull=0.0, pure=True)
    assert x.tolist() == [0, 1] and v == 0.4
    x, _ = mixed.solve([[0.6, 0.7], [0.2, 0.3]], [0.5, 0.5])
    assert x.tolist() == [1, 0]  # nothing to mix: one option is always better


def test_it_plays_its_mix_and_the_abuser_hears_it(monkeypatch):
    torch.manual_seed(0)
    b = InferenceBatcher(build_model(TINY).eval())
    bot, bad = sim.make_agent("neural", b, name="bot"), sim.make_agent("neural", b, name="abuse")
    hook = mixed.Mixed(bot, options=3, other=1, replies=6, seed=1)
    ab = abuser.Abuser(bad, bot, options=8, replies=6, seed=1, known=hook.known)
    told = []
    plain = ab.after

    def after():
        told.append({k: v for k, v in hook.known.items()})
        plain()

    monkeypatch.setattr(ab, "after", after)
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    res, st = sim.play([sim.Game(bot, bad)] * 4, teams, concurrency=4, seed=2, hook=abuser.Hooks(hook, ab))
    assert st.errors == 0 and st.rejected == 0 and all(r.error is None for r in res)
    assert hook.turns > 4 and ab.turns > 4
    assert sum(len(t) for t in told) == hook.turns
    assert all(abs(sum(p for _, p in v) - 1) < 1e-9 for t in told for v in t.values())

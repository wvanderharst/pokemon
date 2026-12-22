"""Search at team preview (vgcbot/preview_search.py)."""

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")

from vgcbot import sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.counted import CountedLookahead  # noqa: E402
from vgcbot.encoder import encode_battle  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.preview_search import expand_previews  # noqa: E402
from vgcbot.teams import DATA_DIR, load_pool  # noqa: E402


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool(DATA_DIR / "teams_tournament.packed")[:30])


@pytest.fixture(scope="module")
def batcher():
    torch.manual_seed(0)
    return InferenceBatcher(build_model(ModelConfig.small()), greedy=True)


def test_every_line_up_once_and_the_networks_own_first(teams, batcher):
    h = sim.make_agent("heuristic")
    ms = [sim._Match(sim.Game(h, h), 0, [teams[i], teams[i + 1]], i, sim.SimStats()) for i in range(3)]
    obs = [encode_battle(m.feeders[0].battle) for m in ms]
    for (cands, p), (picks, _, _) in zip(expand_previews(batcher, obs, 90), batcher.preview_batch(obs)):
        assert len(cands) == 90 and np.isclose(p.sum(), 1.0, atol=1e-4)
        assert len({(frozenset(c[:2]), frozenset(c[2:])) for c in cands}) == 90
        assert cands[0] == list(picks)
        assert (np.diff(p[1:]) <= 1e-9).all()
    few, p = expand_previews(batcher, obs[:1], 5)[0]
    assert len(few) == 5 and p.sum() < 1


def test_games_with_preview_search(teams, batcher):
    a, b = (sim.make_agent("neural", batcher, name=n) for n in "ab")
    look = CountedLookahead([a], turns=False, preview=dict(candidates=3, opponent_options=3), seed=1)
    res, stats = sim.play([sim.Game(a, b) for _ in range(4)], teams, concurrency=4, seed=2, hook=look)
    assert stats.errors == 0 and stats.fallbacks == 0 and all(r.winner is not None for r in res)
    assert look.previews == 4 and look.decisions == 0
    n, best = look.last_preview
    assert n.table.shape == (3, 3) and not np.isnan(n.table).any() and 0 <= best < 3

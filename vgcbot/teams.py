"""The team pool: packed Showdown teams, one per line."""

from __future__ import annotations

import random
from pathlib import Path

from poke_env.teambuilder import Teambuilder

from .vocab import DATA_DIR

DEFAULT_POOL = DATA_DIR / "teams_regmd.packed"


def load_pool(path: str | Path | None = None) -> list[str]:
    lines = Path(path or DEFAULT_POOL).read_text().splitlines()
    return [line.strip() for line in lines if line.strip()]


def split_pool(teams: list[str], holdout: int, seed: int = 0) -> tuple[list[str], list[str]]:
    """A fixed held-out set of teams for evaluation, never trained on."""
    rng = random.Random(seed)
    order = list(range(len(teams)))
    rng.shuffle(order)
    held = set(order[:holdout])
    return [t for i, t in enumerate(teams) if i not in held], [t for i, t in enumerate(teams) if i in held]


class PoolTeambuilder(Teambuilder):
    """Hands out a random team from the pool for every battle."""

    def __init__(self, teams: list[str], seed: int | None = None):
        if not teams:
            raise ValueError("empty team pool")
        self.teams = list(teams)
        self.rng = random.Random(seed)

    def yield_team(self) -> str:
        return self.rng.choice(self.teams)

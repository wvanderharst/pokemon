"""The team pool: packed Showdown teams, one per line."""

from __future__ import annotations

import random
from pathlib import Path

from poke_env.teambuilder import Teambuilder

from .vocab import DATA_DIR

DEFAULT_POOL = DATA_DIR / "teams_regmd.packed"


def load_pool(path: str | Path | None = None) -> list[str]:
    lines = Path(path or DEFAULT_POOL).read_text(encoding="utf-8").splitlines()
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


# Abilities ------------------------------------------------------------------
# Showdown's validator lets a Mega Stone holder carry its Mega's ability (Drought
# on a Charizard with Charizardite Y), and the engine plays it so: sun before it
# Mega Evolves. Usage statistics list the Mega's ability under the Mega form, so
# pools built from them had it on the base form. In the game a Pokémon has one of
# its own abilities; these put that back.


def _id(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def legal_abilities(species: str) -> list[str]:
    """The abilities `species` can have (ids, in dex order); [] if unknown."""
    from poke_env.data import GenData

    entry = GenData.from_gen(9).pokedex.get(_id(species), {})
    return [_id(a) for a in entry.get("abilities", {}).values()]


def ability_usage(paths=None) -> dict[str, dict[str, int]]:
    """How often each legal ability appears per species in pools (for choosing a replacement)."""
    counts: dict[str, dict[str, int]] = {}
    for path in paths or [DATA_DIR / "teams_tournament.packed", DATA_DIR / "teams_regmd.packed"]:
        for team in load_pool(path):
            for mon in team.split("]"):
                f = mon.split("|")
                if len(f) < 4:
                    continue
                sp, ab = _id(f[1] or f[0]), _id(f[3])
                if ab in legal_abilities(sp):
                    counts.setdefault(sp, {})[ab] = counts.setdefault(sp, {}).get(ab, 0) + 1
    return counts


def own_ability(species: str, ability: str, usage: dict[str, dict[str, int]] | None = None) -> str:
    """`ability` if `species` can have it, else its most used legal one (else its first)."""
    legal = legal_abilities(species)
    if not legal or _id(ability) in legal:
        return ability
    from poke_env.data import GenData

    names = {_id(a): a for a in GenData.from_gen(9).pokedex[_id(species)]["abilities"].values()}
    seen = (usage or {}).get(_id(species), {})
    best = max(legal, key=lambda a: (seen.get(a, 0), -legal.index(a)))
    return names[best]


def fix_team(team: str, usage: dict[str, dict[str, int]] | None = None) -> str:
    """A packed team with every Pokémon's ability one of its own."""
    mons = []
    for mon in team.split("]"):
        f = mon.split("|")
        if len(f) >= 4:
            fixed = own_ability(f[1] or f[0], f[3], usage)
            if _id(fixed) != _id(f[3]):
                f[3] = fixed
        mons.append("|".join(f))
    return "]".join(mons)

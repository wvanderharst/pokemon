"""Team variants: the pool's teams with other stat spreads and natures.

A first step toward evolving teams. Every team keeps its species, items,
abilities and moves; each Pokémon's spread and nature is either taken from
another copy of that species in the pool (how players really build it) or
mutated (a few points moved between stats, sometimes another nature), always
within Champions' rules (0-32 points a stat, 66 in all).

Two uses:
  * training on more varied spreads, so the policy cannot rely on one fixed
    spread per team sheet;
  * the belief model (vgcbot.belief_model): on a fixed pool it learns each
    team sheet's exact spread by heart, which says nothing about a team it has
    never seen and, in search, comes close to reading the real spreads. On
    variants it has to learn the spread from species, item and moves.

    python -m vgcbot.team_variants --teams data/teams_tournament.packed --per-team 2 \\
        --out data/teams_variants.packed
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict

from .belief import MAX_PER_STAT, MAX_POINTS, NATURE_NAMES, base_species
from .teams import load_pool

# field order of a packed mon: name|species|item|ability|moves|nature|evs|gender|ivs|shiny|level|...
NATURE, EVS = 5, 6
NATURES = ["Serious"] + [n.capitalize() for n in NATURE_NAMES.values()]


def _points(field: str) -> list[int]:
    v = [int(x) if x else 0 for x in field.split(",")] if field else []
    return (v + [0] * 6)[:6]


def _field(points: list[int]) -> str:
    return ",".join(str(p) if p else "" for p in points)


def _species(f: list[str]) -> str:
    return base_species(f[1] or f[0])


def spread_pool(teams: list[str]) -> dict[str, list[tuple[str, list[int]]]]:
    """Every (nature, points) each base species has in `teams`."""
    pool = defaultdict(list)
    for t in teams:
        for mon in t.split("]"):
            f = mon.split("|")
            if len(f) > EVS:
                pool[_species(f)].append((f[NATURE], _points(f[EVS])))
    return pool


def legal(points: list[int]) -> bool:
    return all(0 <= p <= MAX_PER_STAT for p in points) and sum(points) <= MAX_POINTS


def mutate(points: list[int], nature: str, rng: random.Random, moves: int = 3, chunk: int = 8,
           p_nature: float = 0.25) -> tuple[list[int], str]:
    """`moves` times, up to `chunk` points from one stat to another; sometimes another nature."""
    pts = list(points)
    for _ in range(moves):
        a, b = rng.sample(range(6), 2)
        k = rng.randint(1, chunk)
        k = min(k, pts[a], MAX_PER_STAT - pts[b])
        pts[a] -= k
        pts[b] += k
    if rng.random() < p_nature:
        nature = rng.choice(NATURES)
    return pts, nature


def variant(team: str, pool: dict, rng: random.Random, p_swap: float = 0.7) -> str:
    """`team` with every Pokémon's spread and nature redrawn (see the module doc)."""
    mons = []
    for mon in team.split("]"):
        f = mon.split("|")
        if len(f) > EVS:
            sp = _species(f)
            nature, pts = f[NATURE], _points(f[EVS])
            if pool.get(sp) and rng.random() < p_swap:
                nature, pts = rng.choice(pool[sp])
                pts = list(pts)
            else:
                pts, nature = mutate(pts, nature, rng)
            if legal(pts):
                f[NATURE], f[EVS] = nature, _field(pts)
        mons.append("|".join(f))
    return "]".join(mons)


def _item(f: list[str]) -> str:
    return f[2].lower().replace(" ", "").replace("-", "") if len(f) > 2 else ""


def mon_pool(teams: list[str]) -> list[str]:
    """Every Pokemon set (one packed mon) in `teams`."""
    return [m for t in teams for m in t.split("]") if len(m.split("|")) > EVS]


def evolve(team: str, spreads: dict, mons: list[str], rng: random.Random, p_replace: float = 0.3,
           p_more: float = 0.35, max_changes: int = 3) -> str:
    """A small step from `team`: one change, sometimes two or three (each with chance p_more).
    A change is one Pokemon's spread and nature redrawn or mutated, or (p_replace) one
    Pokemon swapped for a set from another team, keeping species and items all different."""
    fs = [m.split("|") for m in team.split("]")]
    n = 1
    while n < max_changes and rng.random() < p_more:
        n += 1
    for _ in range(n):
        k = rng.randrange(len(fs))
        if rng.random() < p_replace:
            taken_sp = {_species(f) for j, f in enumerate(fs) if j != k}
            taken_it = {_item(f) for j, f in enumerate(fs) if j != k}
            for _try in range(20):
                g = rng.choice(mons).split("|")
                if _species(g) not in taken_sp and (_item(g) not in taken_it or not _item(g)):
                    fs[k] = g
                    break
            continue
        f = fs[k]
        sp = _species(f)
        nature, pts = f[NATURE], _points(f[EVS])
        if spreads.get(sp) and rng.random() < 0.6:
            nature, pts = rng.choice(spreads[sp])
            pts = list(pts)
        else:
            pts, nature = mutate(pts, nature, rng)
        if legal(pts):
            f[NATURE], f[EVS] = nature, _field(pts)
    return "]".join("|".join(f) for f in fs)


class Evolver:
    """A fresh pool every call: `original` of the teams as they are, the rest a small
    step (evolve) from a random team. Teams the engine cannot load are dropped."""

    def __init__(self, teams: list[str], extra: list[str] | None = None, original: float = 1 / 3):
        self.teams = list(teams)
        self.spreads = spread_pool(self.teams + (extra or []))
        self.mons = mon_pool(self.teams)
        self.original = original

    def pool(self, seed: int, size: int | None = None) -> list[str]:
        import pikapro

        from .sim import FORMAT

        rng = random.Random(seed)
        size = size or len(self.teams)
        out = [t for t in self.teams if rng.random() < self.original]
        while len(out) < size:
            v = evolve(rng.choice(self.teams), self.spreads, self.mons, rng)
            try:
                pikapro.Battle(FORMAT, [v, v], seed=0)
            except Exception:
                continue
            out.append(v)
        return out


def variants(teams: list[str], per_team: int, seed: int = 0, extra_pool: list[str] | None = None) -> list[str]:
    rng = random.Random(seed)
    pool = spread_pool(teams + (extra_pool or []))
    out = []
    for t in teams:
        for _ in range(per_team):
            out.append(variant(t, pool, rng))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teams", default="data/teams_tournament.packed")
    ap.add_argument("--spreads-from", nargs="*", default=["data/teams_meta.packed"],
                    help="more teams whose spreads may be drawn (besides --teams)")
    ap.add_argument("--per-team", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from . import sim

    teams = load_pool(args.teams)
    extra = [t for p in args.spreads_from for t in load_pool(p)]
    out = sim.usable_teams(variants(teams, args.per_team, args.seed, extra))
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    changed = sum(1 for v in out if v not in set(teams))
    print(f"{len(out)} variants of {len(teams)} teams ({changed} differ from every original) -> {args.out}")


if __name__ == "__main__":
    main()

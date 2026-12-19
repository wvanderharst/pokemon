"""An evolving team population: better teams survive, variety stays.

The tournament teams are the anchor: they are always in the population and never
removed, so the pool cannot drift away from real play. Around them live variants,
each a small step (vgcbot.team_variants.evolve: one Pokemon's spread changed or one
Pokemon replaced, sometimes two or three changes) from a parent in the population,
so a line of variants can keep improving step by step.

  * fitness: every team's record in the training games it played, older games
    counting less (decay); smoothed, (wins + 1) / (games + 2), so a team with few
    games sits near 0.5.
  * selection: parents by tournament (the fittest of a few drawn at random);
  * survival: a family (an original team and every variant descended from it)
    holds at most `family_cap` variants; a child takes the place of its family's
    weakest variant once that one has `min_games`, so one strong style cannot
    take over the pool: variety stays. The population keeps a fixed size.

Teams are drawn uniformly from the population for the battles.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass

from .team_variants import evolve, mon_pool, spread_pool


@dataclass
class Member:
    family: int  # index of the original team it descends from
    original: bool
    born: int  # iteration
    wins: float = 0.0
    games: float = 0.0
    generation: int = 0

    @property
    def fitness(self) -> float:
        return (self.wins + 1.0) / (self.games + 2.0)


class TeamPopulation:
    def __init__(self, originals: list[str], extra: float = 0.5, family_cap: int = 4, min_games: float = 12.0,
                 decay: float = 0.99, children: float = 0.03, tournament: int = 4, seed: int = 0,
                 spread_teams: list[str] | None = None):
        """extra: variants per original in a full population; children: share of the
        population born at every step()."""
        self.originals = list(originals)
        self.size = int(len(originals) * (1 + extra))
        self.family_cap, self.min_games, self.decay_f = family_cap, min_games, decay
        self.children, self.tournament = children, tournament
        self.rng = random.Random(seed)
        self.spreads = spread_pool(self.originals + (spread_teams or []))
        self.mons = mon_pool(self.originals)
        self.members: dict[str, Member] = {t: Member(i, True, 0) for i, t in enumerate(self.originals)}
        self.births = self.deaths = 0

    # -- the battles
    def pool(self) -> list[str]:
        return list(self.members)

    def record(self, results) -> int:
        """Folds in finished games (sim.GameResult with .teams). Returns how many counted."""
        n = 0
        for r in results:
            teams = getattr(r, "teams", None)
            if r.error is not None or not teams:
                continue
            a = 0.5 if r.winner is None else float(r.winner == 0)
            a_team, b_team = teams[r.a_side], teams[1 - r.a_side]
            for team, score in ((a_team, a), (b_team, 1.0 - a)):
                m = self.members.get(team)
                if m is not None:
                    m.wins += score
                    m.games += 1.0
            n += 1
        return n

    def decay(self) -> None:
        for m in self.members.values():
            m.wins *= self.decay_f
            m.games *= self.decay_f

    # -- evolution
    def _parent(self) -> str:
        teams = self.rng.sample(list(self.members), min(self.tournament, len(self.members)))
        return max(teams, key=lambda t: self.members[t].fitness)

    def step(self, it: int) -> dict:
        """One generation: children of fit parents, each into its family's place."""
        import pikapro

        from .sim import FORMAT

        fam: dict[int, list[str]] = {}
        for t, m in self.members.items():
            if not m.original:
                fam.setdefault(m.family, []).append(t)
        born = died = 0
        for _ in range(max(1, int(self.children * self.size))):
            parent = self._parent()
            pm = self.members[parent]
            child = evolve(parent, self.spreads, self.mons, self.rng)
            if child in self.members:
                continue
            try:
                pikapro.Battle(FORMAT, [child, child], seed=0)
            except Exception:
                continue
            kin = fam.setdefault(pm.family, [])
            n_var = len(self.members) - len(self.originals)
            if len(kin) >= self.family_cap or n_var >= self.size - len(self.originals):
                # a place must free up: the family's weakest variant once it has played enough,
                # else (the population full but this family small) the weakest anywhere
                pool = kin if len(kin) >= self.family_cap else [t for t in self.members
                                                                if not self.members[t].original]
                ripe = [t for t in pool if self.members[t].games >= self.min_games]
                if not ripe:
                    continue
                out = min(ripe, key=lambda t: self.members[t].fitness)
                if self.members[out].fitness > pm.fitness:
                    continue  # the child of a weaker parent does not push out a stronger team
                of = fam.get(self.members[out].family, [])
                if out in of:
                    of.remove(out)
                del self.members[out]
                died += 1
            self.members[child] = Member(pm.family, False, it, generation=pm.generation + 1)
            kin.append(child)
            born += 1
        self.births += born
        self.deaths += died
        return {"born": born, "died": died, **self.summary()}

    def summary(self) -> dict:
        var = [m for m in self.members.values() if not m.original]
        played = [m for m in self.members.values() if m.games >= self.min_games]
        top = sorted(played, key=lambda m: -m.fitness)[: max(1, len(played) // 10)]
        return {"size": len(self.members), "variants": len(var),
                "families_with_variants": len({m.family for m in var}),
                "max_generation": max((m.generation for m in var), default=0),
                "fitness_top10pct": round(sum(m.fitness for m in top) / len(top), 3) if top else None,
                "fitness_originals": round(sum(m.fitness for m in self.members.values() if m.original and
                                               m.games >= self.min_games) /
                                           max(1, sum(1 for m in self.members.values() if m.original and
                                                      m.games >= self.min_games)), 3),
                "fitness_variants": round(sum(m.fitness for m in var if m.games >= self.min_games) /
                                          max(1, sum(1 for m in var if m.games >= self.min_games)), 3)}

    # -- saving
    def save(self, path) -> None:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"members": {t: asdict(m) for t, m in self.members.items()},
                       "births": self.births, "deaths": self.deaths, "rng": self.rng.getstate()}, fh)
        os.replace(tmp, path)

    def load(self, path) -> None:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        self.members = {t: Member(**m) for t, m in d["members"].items()}
        for i, t in enumerate(self.originals):  # the anchor is always there
            self.members.setdefault(t, Member(i, True, 0))
        self.births, self.deaths = d.get("births", 0), d.get("deaths", 0)
        st = d.get("rng")
        if st:
            self.rng.setstate((st[0], tuple(st[1]), st[2]))

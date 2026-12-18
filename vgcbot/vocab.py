"""Vocabularies for species, moves, items and abilities.

The lists live in data/vocab.json, written by scripts/gen_vocab.js from a
Pokémon Showdown checkout. Index 0 is padding (no entity), index 1 is
"unknown" (hidden or out of vocabulary).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PAD, UNK = 0, 1


_NOT_ID = re.compile(r"[^a-z0-9]")


@lru_cache(maxsize=1 << 16)
def _to_id(name) -> str:
    return _NOT_ID.sub("", str(name).lower())


def to_id(name: str | None) -> str:
    """Showdown's toID: lowercase, letters and digits only."""
    if not name:
        return ""
    try:
        return _to_id(name)
    except TypeError:  # unhashable
        return _NOT_ID.sub("", str(name).lower())


@dataclass(frozen=True)
class Vocab:
    species: dict[str, int]
    moves: dict[str, int]
    items: dict[str, int]
    abilities: dict[str, int]
    mega_stones: frozenset[str]

    @staticmethod
    def _index(names: list[str]) -> dict[str, int]:
        return {n: i + 2 for i, n in enumerate(names)}

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Vocab":
        raw = json.loads(Path(path or DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
        return cls(
            species=cls._index(raw["species"]),
            moves=cls._index(raw["moves"]),
            items=cls._index(raw["items"]),
            abilities=cls._index(raw["abilities"]),
            mega_stones=frozenset(raw["mega_stones"]),
        )

    def sizes(self) -> dict[str, int]:
        return {
            "species": len(self.species) + 2,
            "moves": len(self.moves) + 2,
            "items": len(self.items) + 2,
            "abilities": len(self.abilities) + 2,
        }

    @staticmethod
    def _get(table: dict[str, int], name: str | None) -> int:
        key = to_id(name)
        if not key or key in ("unknownitem", "unknown"):
            return UNK
        return table.get(key, UNK)

    def species_id(self, name: str | None) -> int:
        return self._get(self.species, name)

    def move_id(self, name: str | None) -> int:
        return self._get(self.moves, name)

    def item_id(self, name: str | None) -> int:
        return self._get(self.items, name)

    def ability_id(self, name: str | None) -> int:
        return self._get(self.abilities, name)


@lru_cache(maxsize=1)
def default_vocab() -> Vocab:
    return Vocab.load()

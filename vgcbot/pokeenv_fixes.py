"""Corrections to poke-env's battle tracking, applied on import (vgcbot.encoder imports this).

Mega Evolution: poke-env's ``Pokemon.mega_evolve`` takes ``<species>mega`` whenever
the dex has it, so the ``-mega`` line after Absol-Mega-Z's ``detailschange`` turned
it back into Absol-Mega (wrong types, ability and stats); likewise Garchomp-Mega-Z.
(Its ``-mega`` handler passes the species where the stone belongs, so the stone's
X, Y or Z never reaches it.) Showdown sends the forme in the ``detailschange``
line just before ``-mega``: that forme stays.

Mega formes named after another forme (Tatsugiri-Curly-Mega: forme "Curly-Mega")
get their own ability too; poke-env checks only for a forme starting "Mega".

Moves: Champions changes 60-odd moves (power, accuracy, PP, type, Milk Drink's
target: the user or its ally); poke-env has gen 9's. data/champions_moves.json
(scripts/team_tools.js championsmoves, from Showdown's Champions mod) holds them.

Pokédex: poke-env's copy predates some Champions Megas' abilities; the engine
(pikapro, built from Showdown's data) uses Showdown's.
"""

from __future__ import annotations

import json
from pathlib import Path

from poke_env.battle.pokemon import Pokemon
from poke_env.data import GenData
from poke_env.data.normalize import to_id_str

from .game import CHAMPIONS


def _mega_evolve(self: Pokemon, stone: str) -> None:
    base = to_id_str(self.species)
    base = base if base.endswith("mega") else base + "mega"
    dex = GenData.from_gen(self.gen).pokedex
    formes = [f for f in (base + "x", base + "y", base + "z", base) if f in dex]
    self.temporary_ability = None
    for forme in formes:  # detailschange already showed it: keep that one
        if dex[forme]["baseStats"] == self._base_stats:
            self._update_from_pokedex(forme, store_species=False)
            return
    suffix = to_id_str(stone)[-1:] if stone else ""
    for forme in ([base + suffix] if suffix in ("x", "y", "z") else []) + [base]:
        if forme in dex:
            self._update_from_pokedex(forme, store_species=False)
            return


Pokemon.mega_evolve = _mega_evolve

_update_from_pokedex = Pokemon._update_from_pokedex


def _update_with_mega_ability(self: Pokemon, species: str, store_species: bool = True) -> None:
    _update_from_pokedex(self, species, store_species)
    entry = GenData.from_gen(self.gen).pokedex[to_id_str(species)]
    if entry.get("forme", "").endswith("-Mega"):
        self.forme_change_ability = entry["abilities"]["0"]


Pokemon._update_from_pokedex = _update_with_mega_ability

# Showdown's abilities where poke-env's bundled dex differs (Champions Megas).
DEX_ABILITIES = {
    "heatranmega": {"0": "Water Compaction"},
    "tatsugiricurlymega": {"0": "Special Order"},
    "tatsugiridroopymega": {"0": "Special Order"},
    "tatsugiristretchymega": {"0": "Special Order"},
}
for _species, _abilities in DEX_ABILITIES.items():
    _entry = GenData.from_gen(9).pokedex.get(_species)
    if _entry is not None:
        _entry["abilities"] = dict(_abilities)

# The Champions moves (format legality, "isNonstandard", is not ours to change).
_CHAMPIONS_MOVES = Path(__file__).resolve().parents[1] / "data" / "champions_moves.json"
if CHAMPIONS and _CHAMPIONS_MOVES.exists():
    _moves = GenData.from_gen(9).moves
    for _id, _fields in json.loads(_CHAMPIONS_MOVES.read_text(encoding="utf-8")).items():
        _fields = {k: v for k, v in _fields.items() if k != "isNonstandard"}
        if _id in _moves and _fields:
            _moves[_id].update(_fields)

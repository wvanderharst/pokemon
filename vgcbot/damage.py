"""A damage calculator for the bot's own use: how much a move does, as a range.

Showdown's damage formula (Gen 9, doubles) with the modifiers that matter most in
VGC: STAB (Adaptability), type effectiveness, spread moves, weather, terrain,
screens, burn, boosts, crits, the common items (Life Orb, Choice Band/Specs,
Expert Belt, type boosters, Assault Vest, Eviolite, resist berries) and abilities
(Huge Power, Technician, Tough Claws, Sheer Force, -ate abilities, Multiscale,
Filter, Fluffy, Thick Fat, the absorbing immunities, ...). It is an estimate, not
the engine: features for the network and evidence for the opponent's spread
(vgcbot.belief), both of which tolerate a few percent.

Either side's stats may be uncertain: `stats` is then an array of candidate stat
lines (one per hypothesis, vgcbot.belief), and the damage comes out per
(attacker hypothesis, defender hypothesis, roll), rolls 85..100.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
SI = {s: i for i, s in enumerate(STATS)}
ROLLS = np.arange(85, 101, dtype=np.float64)  # the 16 random factors

TYPE_ITEMS = {
    "charcoal": "FIRE", "mysticwater": "WATER", "miracleseed": "GRASS", "magnet": "ELECTRIC",
    "nevermeltice": "ICE", "blackbelt": "FIGHTING", "poisonbarb": "POISON", "softsand": "GROUND",
    "sharpbeak": "FLYING", "twistedspoon": "PSYCHIC", "silverpowder": "BUG", "hardstone": "ROCK",
    "spelltag": "GHOST", "dragonfang": "DRAGON", "blackglasses": "DARK", "metalcoat": "STEEL",
    "silkscarf": "NORMAL", "fairyfeather": "FAIRY", "pixieplate": "FAIRY", "flameplate": "FIRE",
    "splashplate": "WATER", "meadowplate": "GRASS", "zapplate": "ELECTRIC", "icicleplate": "ICE",
    "fistplate": "FIGHTING", "toxicplate": "POISON", "earthplate": "GROUND", "skyplate": "FLYING",
    "mindplate": "PSYCHIC", "insectplate": "BUG", "stoneplate": "ROCK", "spookyplate": "GHOST",
    "dracoplate": "DRAGON", "dreadplate": "DARK", "ironplate": "STEEL", "seaincense": "WATER",
    "waveincense": "WATER", "roseincense": "GRASS", "oddincense": "PSYCHIC", "rockincense": "ROCK",
}
OGERPON_MASKS = {"wellspringmask": "WATER", "hearthflamemask": "FIRE", "cornerstonemask": "ROCK"}
RESIST_BERRIES = {
    "occaberry": "FIRE", "passhoberry": "WATER", "wacanberry": "ELECTRIC", "rindoberry": "GRASS",
    "yacheberry": "ICE", "chopleberry": "FIGHTING", "kebiaberry": "POISON", "shucaberry": "GROUND",
    "cobaberry": "FLYING", "payapaberry": "PSYCHIC", "tangaberry": "BUG", "chartiberry": "ROCK",
    "kasibberry": "GHOST", "habanberry": "DRAGON", "colburberry": "DARK", "babiriberry": "STEEL",
    "roseliberry": "FAIRY", "chilanberry": "NORMAL",
}
ATE = {"pixilate": "FAIRY", "aerilate": "FLYING", "refrigerate": "ICE", "galvanize": "ELECTRIC"}
ABSORB = {
    "flashfire": "FIRE", "wellbakedbody": "FIRE", "waterabsorb": "WATER", "stormdrain": "WATER",
    "dryskin": "WATER", "voltabsorb": "ELECTRIC", "lightningrod": "ELECTRIC", "motordrive": "ELECTRIC",
    "sapsipper": "GRASS", "levitate": "GROUND", "eartheater": "GROUND",
}
MOLD_BREAKERS = {"moldbreaker", "teravolt", "turboblaze", "myceliummight"}
SPREAD_TARGETS = {"allAdjacentFoes", "allAdjacent"}
WEATHER_TYPES = {"sunnyday": "FIRE", "raindance": "WATER", "sandstorm": "ROCK", "snowscape": "ICE", "snow": "ICE"}
TERRAIN_TYPES = {"electricterrain": "ELECTRIC", "grassyterrain": "GRASS", "psychicterrain": "PSYCHIC",
                 "mistyterrain": "FAIRY"}


@lru_cache(maxsize=65536)
def _to_id(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def to_id(s) -> str:
    return _to_id(str(s or ""))


@lru_cache(maxsize=None)
def _data():
    from poke_env.data import GenData

    from . import pokeenv_fixes  # noqa: F401  (Champions data)

    return GenData.from_gen(9)


def type_chart() -> dict:
    return _data().type_chart


@lru_cache(maxsize=8192)
def species_entry(species: str) -> dict:
    return _data().pokedex.get(to_id(species)) or {}


@lru_cache(maxsize=None)
def megas() -> dict[tuple[str, str], tuple[str, str]]:
    """(species, its Mega Stone) -> (the Mega form, that form's ability), all as ids."""
    dex = _data().pokedex
    forms: dict[str, list[str]] = {}
    for k, e in dex.items():
        if e.get("requiredItem") and str(e.get("forme") or "").endswith(("Mega", "Mega-X", "Mega-Y", "Mega-Z")):
            forms.setdefault(to_id(e.get("baseSpecies")), []).append(k)
    out = {}
    for k, e in dex.items():
        fs = forms.get(to_id(e.get("baseSpecies") or k), [])
        if not fs or k in fs:
            continue
        for stone in {to_id(dex[f]["requiredItem"]) for f in fs}:
            fit = [f for f in fs if to_id(dex[f]["requiredItem"]) == stone]
            own = [f for f in fit if f.startswith(k)]  # Meowstic-F has its own Mega
            f = (own or fit)[0]
            out[k, stone] = (f, to_id((dex[f].get("abilities") or {}).get("0")))
    return out


ABILITY_WEATHER = {"drought": "sunnyday", "drizzle": "raindance", "sandstream": "sandstorm", "snowwarning": "snowscape"}


@lru_cache(maxsize=8192)
def move_entry(move: str) -> dict:
    return _data().moves.get(to_id(move)) or {}


@lru_cache(maxsize=65536)
def effectiveness(mtype: str, types: tuple[str, ...]) -> float:
    chart = type_chart()
    m = 1.0
    for t in types:
        m *= chart.get(t, {}).get(mtype, 1.0)
    return m


def calc_stats(base: dict, points: tuple[int, ...], nature_mult: tuple[float, ...], level: int = 50) -> np.ndarray:
    """Champions stats from stat points (0-32, worth 2*sp-1 in the formula, as EVs/4) and
    a nature (multipliers per stat, 1.0 for HP), IVs 31."""
    out = np.zeros(6)
    for i, s in enumerate(STATS):
        b = base.get(s, 0)
        sp = points[i]
        core = (2 * b + 31 + (2 * sp - 1 if sp > 0 else 0)) * level // 100
        out[i] = core + level + 10 if i == 0 else math.floor((core + 5) * nature_mult[i])
    return out


@dataclass
class Fighter:
    """A Pokémon as the calculator sees it. `stats`: [H, 6] candidate stat lines."""

    species: str
    types: tuple[str, ...]
    stats: np.ndarray
    level: int = 50
    item: str = ""
    ability: str = ""
    boosts: dict = field(default_factory=dict)
    status: str = ""
    hp_frac: float = 1.0
    tera: str = ""  # the type it has Terastallized to (then `types` is that type; STELLAR keeps its own)

    @property
    def grounded(self) -> bool:
        return "FLYING" not in self.types and self.ability != "levitate" and self.item != "airballoon"


@dataclass
class Field:
    weather: str = ""  # sunnyday, raindance, sandstorm, snowscape
    terrain: str = ""  # electricterrain, ...
    screens: frozenset = frozenset()  # of the defender's side: reflect, lightscreen, auroraveil
    spread: bool = False  # a spread move with more than one target


def _boost(stat: np.ndarray, stage: int) -> np.ndarray:
    stage = max(-6, min(6, int(stage)))
    return np.floor(stat * (2 + stage) / 2) if stage >= 0 else np.floor(stat * 2 / (2 - stage))


def _mod(x: np.ndarray, m: int) -> np.ndarray:
    """Showdown's modify(value, m/4096): halves round down."""
    return np.floor((x * m + 2047) / 4096)


def _weight_power(weight: float, move: str, target_weight: float, user_weight: float) -> int:
    if move in ("lowkick", "grassknot"):
        w = target_weight
        return 20 if w < 10 else 40 if w < 25 else 60 if w < 50 else 80 if w < 100 else 100 if w < 200 else 120
    r = user_weight / max(target_weight, 0.1)
    return 120 if r >= 5 else 100 if r >= 4 else 80 if r >= 3 else 60 if r >= 2 else 40


def _stab(mtype: str, att: Fighter, tera: str) -> int:
    """The same-type bonus, in 4096ths. Terastallized: its own types keep theirs, and one
    that is also the Tera type doubles."""
    adapt = att.ability == "adaptability"
    if not tera:
        return (8192 if adapt else 6144) if mtype in att.types else 4096
    own = mtype in {str(t).upper() for t in species_entry(att.species).get("types") or []}
    if mtype == tera:
        return (9216 if adapt else 8192) if own else (8192 if adapt else 6144)
    return 6144 if own else 4096


def damage(att: Fighter, dfn: Fighter, move_id: str, fld: Field, crit: bool = False,
           ally_ability: str = "") -> tuple[np.ndarray, np.ndarray] | None:
    """Damage of one hit of `move_id` from att to dfn: an array [Ha, Hd, 16] of HP, and the
    defender's max HP [1, Hd, 1]. None for a status move or one that does no damage.
    Multi-hit moves give one hit (vgcbot.belief reads hits one at a time; matchups
    multiply by `hits`)."""
    e = move_entry(move_id)
    cat = e.get("category")
    if not e or cat == "Status":
        return None
    move = to_id(move_id)
    a_st = att.stats[:, None, :]  # [Ha, 1, 6]
    d_st = dfn.stats[None, :, :]  # [1, Hd, 6]
    d_hp = d_st[..., 0:1]
    shape = (att.stats.shape[0], dfn.stats.shape[0], 1)
    mold = att.ability in MOLD_BREAKERS
    d_ab = "" if mold else dfn.ability

    fixed = e.get("damage")
    if fixed == "level":
        return np.full(shape, float(att.level)) * np.ones(16), d_hp
    if move in ("superfang", "ruination", "naturesmadness"):
        return np.maximum(1, np.floor(d_hp * dfn.hp_frac / 2)) * np.ones((att.stats.shape[0], 1, 16)), d_hp
    if isinstance(fixed, int):
        return np.full(shape, float(fixed)) * np.ones(16), d_hp

    # type
    mtype = str(e.get("type", "")).upper()
    bp = float(e.get("basePower") or 0)
    flags = e.get("flags") or {}
    ate = False
    if move == "weatherball" and fld.weather in WEATHER_TYPES:
        mtype, bp = WEATHER_TYPES[fld.weather], 100.0
    elif move == "terrainpulse" and fld.terrain in TERRAIN_TYPES and att.grounded:
        mtype, bp = TERRAIN_TYPES[fld.terrain], 100.0
    elif move == "terablast" and att.tera and att.tera != "STELLAR":
        mtype = att.tera
        mid = att.stats[len(att.stats) // 2]
        if _boost(mid[1], int(att.boosts.get("atk", 0))) > _boost(mid[3], int(att.boosts.get("spa", 0))):
            cat = "Physical"
    elif move == "ivycudgel" and att.item in OGERPON_MASKS:
        mtype = OGERPON_MASKS[att.item]
    elif mtype == "NORMAL" and att.ability in ATE:
        mtype, ate = ATE[att.ability], True
    elif flags.get("sound") and att.ability == "liquidvoice":
        mtype = "WATER"

    # immunities
    eff = effectiveness(mtype, dfn.types)
    if att.ability == "scrappy" or att.ability == "mindseye":
        if "GHOST" in dfn.types and mtype in ("NORMAL", "FIGHTING"):
            eff = effectiveness(mtype, tuple(t for t in dfn.types if t != "GHOST"))
    if mtype == "GROUND" and move != "thousandarrows" and ("FLYING" in dfn.types or dfn.item == "airballoon"):
        eff = 0.0
    if ABSORB.get(d_ab) == mtype:
        eff = 0.0
    if (d_ab == "windrider" and flags.get("wind")) or (d_ab == "bulletproof" and flags.get("bullet")) or (
            d_ab == "soundproof" and flags.get("sound")):
        eff = 0.0
    if eff == 0.0:
        return np.zeros(shape) * np.ones(16), d_hp

    # base power
    if move in ("eruption", "waterspout", "dragonenergy"):
        bp = max(1.0, math.floor(150 * att.hp_frac))
    elif move in ("lowkick", "grassknot", "heavyslam", "heatcrash"):
        bp = float(_weight_power(0, move, species_entry(dfn.species).get("weightkg", 50),
                                 species_entry(att.species).get("weightkg", 50)))
    elif move == "knockoff" and dfn.item:
        bp *= 1.5
    elif move == "facade" and att.status:
        bp *= 2
    elif move == "hex" and dfn.status:
        bp *= 2
    elif move == "acrobatics" and not att.item:
        bp *= 2
    if bp <= 0:
        return None
    bpm = 4096
    if att.ability == "technician" and bp <= 60:
        bpm = bpm * 6144 // 4096
    if ate:
        bpm = bpm * 4915 // 4096
    if att.ability == "toughclaws" and flags.get("contact"):
        bpm = bpm * 5325 // 4096
    if att.ability == "sheerforce" and e.get("secondary"):
        bpm = bpm * 5325 // 4096
    if att.ability == "strongjaw" and flags.get("bite"):
        bpm = bpm * 6144 // 4096
    if att.ability == "ironfist" and flags.get("punch"):
        bpm = bpm * 4915 // 4096
    if att.ability == "megalauncher" and flags.get("pulse"):
        bpm = bpm * 6144 // 4096
    if att.ability == "sharpness" and flags.get("slicing"):
        bpm = bpm * 6144 // 4096
    if att.ability == "punkrock" and flags.get("sound"):
        bpm = bpm * 5325 // 4096
    if att.ability == "reckless" and (e.get("recoil") or e.get("hasCrashDamage")):
        bpm = bpm * 4915 // 4096
    if att.ability == "sandforce" and fld.weather == "sandstorm" and mtype in ("ROCK", "GROUND", "STEEL"):
        bpm = bpm * 5325 // 4096
    if TYPE_ITEMS.get(att.item) == mtype or (att.item in OGERPON_MASKS and to_id(att.species).startswith("ogerpon")):
        bpm = bpm * 4915 // 4096
    if att.item == "muscleband" and cat == "Physical":
        bpm = bpm * 4505 // 4096
    if att.item == "wiseglasses" and cat == "Special":
        bpm = bpm * 4505 // 4096
    if att.item == "punchingglove" and flags.get("punch"):
        bpm = bpm * 4506 // 4096
    if att.grounded and fld.terrain in TERRAIN_TYPES and TERRAIN_TYPES[fld.terrain] == mtype and mtype != "FAIRY":
        bpm = bpm * 5325 // 4096
    if fld.terrain == "mistyterrain" and mtype == "DRAGON" and dfn.grounded:
        bpm = bpm * 2048 // 4096
    if fld.terrain == "grassyterrain" and move in ("earthquake", "bulldoze", "magnitude") and dfn.grounded:
        bpm = bpm * 2048 // 4096
    bp = max(1.0, float(np.floor((bp * bpm + 2047) / 4096)))
    tera = att.tera if att.tera != "STELLAR" else ""
    if tera == mtype and bp < 60 and not e.get("multihit") and int(e.get("priority") or 0) <= 0:
        bp = 60.0

    # attack and defense
    physical = cat == "Physical"
    if move == "bodypress":
        a_key, a_src, a_boost_src = "def", a_st, att
    elif move == "foulplay":
        a_key, a_src, a_boost_src = "atk", d_st, dfn
    else:
        a_key, a_src, a_boost_src = ("atk" if physical else "spa"), a_st, att
    d_key = "def" if (physical or e.get("overrideDefensiveStat") == "def") else "spd"
    atk = a_src[..., SI[a_key]]
    dfs = d_st[..., SI[d_key]]
    a_stage = 0 if d_ab == "unaware" else int(a_boost_src.boosts.get(a_key, 0))
    d_stage = 0 if att.ability == "unaware" else int(dfn.boosts.get(d_key, 0))
    if crit:
        a_stage, d_stage = max(a_stage, 0), min(d_stage, 0)
    atk = _boost(atk, a_stage)
    dfs = _boost(dfs, d_stage)
    am = 4096
    if att.ability in ("hugepower", "purepower") and a_key == "atk" and a_src is a_st:
        am = am * 2
    if att.ability == "hustle" and physical:
        am = am * 6144 // 4096
    if att.ability == "guts" and att.status and physical:
        am = am * 6144 // 4096
    if att.ability == "gorillatactics" and physical:
        am = am * 6144 // 4096
    if att.ability == "solarpower" and not physical and fld.weather == "sunnyday":
        am = am * 6144 // 4096
    if att.ability == "orichalcumpulse" and physical and fld.weather == "sunnyday":
        am = am * 5461 // 4096
    if att.ability == "hadronengine" and not physical and fld.terrain == "electricterrain":
        am = am * 5461 // 4096
    if att.ability == "waterbubble" and mtype == "WATER":
        am = am * 2
    if att.ability == "dragonsmaw" and mtype == "DRAGON":
        am = am * 6144 // 4096
    if att.ability == "transistor" and mtype == "ELECTRIC":
        am = am * 5325 // 4096
    if att.ability in ("steelworker", "steelyspirit") and mtype == "STEEL":
        am = am * 6144 // 4096
    if att.ability == "rockypayload" and mtype == "ROCK":
        am = am * 6144 // 4096
    if att.ability in ("blaze", "torrent", "overgrow", "swarm") and att.hp_frac <= 1 / 3 and mtype == {
            "blaze": "FIRE", "torrent": "WATER", "overgrow": "GRASS", "swarm": "BUG"}[att.ability]:
        am = am * 6144 // 4096
    if d_ab in ("thickfat",) and mtype in ("FIRE", "ICE"):
        am = am * 2048 // 4096
    if d_ab == "heatproof" and mtype == "FIRE":
        am = am * 2048 // 4096
    if d_ab == "waterbubble" and mtype == "FIRE":
        am = am * 2048 // 4096
    if d_ab == "purifyingsalt" and mtype == "GHOST":
        am = am * 2048 // 4096
    if att.item == "choiceband" and physical:
        am = am * 6144 // 4096
    if att.item == "choicespecs" and not physical:
        am = am * 6144 // 4096
    atk = np.maximum(1, _mod(atk, am))
    dm = 4096
    if dfn.item == "assaultvest" and d_key == "spd":
        dm = dm * 6144 // 4096
    if dfn.item == "eviolite" and species_entry(dfn.species).get("evos"):
        dm = dm * 6144 // 4096
    if d_ab == "furcoat" and d_key == "def":
        dm = dm * 2
    if d_ab == "marvelscale" and dfn.status and d_key == "def":
        dm = dm * 6144 // 4096
    if fld.weather == "sandstorm" and "ROCK" in dfn.types and d_key == "spd":
        dm = dm * 6144 // 4096
    if fld.weather in ("snowscape", "snow") and "ICE" in dfn.types and d_key == "def":
        dm = dm * 6144 // 4096
    dfs = np.maximum(1, _mod(dfs, dm))

    base = np.floor(np.floor(np.floor(2 * att.level / 5 + 2) * bp * atk / dfs) / 50) + 2  # [Ha, Hd]
    if fld.spread and e.get("target") in SPREAD_TARGETS:
        base = _mod(base, 3072)
    if fld.weather == "sunnyday" and mtype in ("FIRE", "WATER"):
        base = _mod(base, 6144 if mtype == "FIRE" else 2048)
    if fld.weather == "raindance" and mtype in ("FIRE", "WATER"):
        base = _mod(base, 6144 if mtype == "WATER" else 2048)
    if crit:
        base = np.floor(base * (2.25 if att.ability == "sniper" else 1.5))
    d = np.floor(base[..., None] * ROLLS / 100)  # [Ha, Hd, 16]
    stab = _stab(mtype, att, tera)
    if stab != 4096:
        d = _mod(d, stab)
    d = np.floor(d * eff)
    if att.status == "brn" and physical and att.ability != "guts" and move != "facade":
        d = _mod(d, 2048)
    fm = 4096
    screen = "auroraveil" in fld.screens or ("reflect" in fld.screens if physical else "lightscreen" in fld.screens)
    if screen and not crit and att.ability != "infiltrator":
        fm = fm * 2732 // 4096
    if d_ab in ("multiscale", "shadowshield") and dfn.hp_frac >= 1.0:
        fm = fm * 2048 // 4096
    if d_ab == "fluffy" and flags.get("contact") and mtype != "FIRE":
        fm = fm * 2048 // 4096
    if d_ab == "fluffy" and mtype == "FIRE":
        fm = fm * 2
    if d_ab == "icescales" and not physical:
        fm = fm * 2048 // 4096
    if d_ab == "punkrock" and flags.get("sound"):
        fm = fm * 2048 // 4096
    if d_ab in ("filter", "solidrock", "prismarmor") and eff > 1:
        fm = fm * 3072 // 4096
    if ally_ability == "friendguard":
        fm = fm * 3072 // 4096
    if att.ability == "tintedlens" and eff < 1:
        fm = fm * 2
    if att.item == "expertbelt" and eff > 1:
        fm = fm * 4915 // 4096
    if att.item == "lifeorb":
        fm = fm * 5324 // 4096
    if RESIST_BERRIES.get(dfn.item) == mtype and (eff > 1 or mtype == "NORMAL"):
        fm = fm * 2048 // 4096
    d = np.maximum(1, _mod(d, fm))
    return d, d_hp


def hits(move_id: str) -> float:
    """Expected hits of a multi-hit move (2-5 hit: 3, as Showdown's average is ~3.1)."""
    mh = move_entry(move_id).get("multihit")
    if isinstance(mh, list):
        return 3.0 if mh[1] >= 5 else float(mh[0] + mh[1]) / 2
    return float(mh or 1)

//! Game data, loaded from the JSON that `scripts/gen_engine_data.js` exports from
//! Showdown's dex for the format (Champions changes already applied).
//!
//! The JSON is plain data. Effects that Showdown implements in code are matched
//! here by id to the variants of `MoveFx`, `AbilityFx` and `ItemFx`, which the
//! battle code implements; ids with code that the engine does not implement yet
//! are kept as `Unimplemented`/`Other` so the coverage report can list them.

use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

pub type SpeciesId = u16;
pub type MoveId = u16;
pub type ItemId = u16;
pub type AbilityId = u16;

// ------------------------------------------------------------------- types
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Type {
    Bug, Dark, Dragon, Electric, Fairy, Fighting, Fire, Flying, Ghost,
    Grass, Ground, Ice, Normal, Poison, Psychic, Rock, Steel, Water,
    /// No type (second type of a mono-type Pokémon, or a typeless move).
    None,
}

pub const N_TYPES: usize = 18;
pub const TYPE_NAMES: [&str; N_TYPES] = [
    "Bug", "Dark", "Dragon", "Electric", "Fairy", "Fighting", "Fire", "Flying", "Ghost",
    "Grass", "Ground", "Ice", "Normal", "Poison", "Psychic", "Rock", "Steel", "Water",
];

impl Type {
    pub fn from_name(s: &str) -> Type {
        TYPE_NAMES.iter().position(|t| *t == s).map(|i| Type::ALL[i]).unwrap_or(Type::None)
    }
    pub const ALL: [Type; N_TYPES] = [
        Type::Bug, Type::Dark, Type::Dragon, Type::Electric, Type::Fairy, Type::Fighting,
        Type::Fire, Type::Flying, Type::Ghost, Type::Grass, Type::Ground, Type::Ice,
        Type::Normal, Type::Poison, Type::Psychic, Type::Rock, Type::Steel, Type::Water,
    ];
    pub fn name(self) -> &'static str {
        if self == Type::None { "???" } else { TYPE_NAMES[self as usize] }
    }
}

/// Effectiveness of one attacking type on one defending type.
pub const IMMUNE: i8 = -9;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Category { Physical, Special, Status }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    Normal, Any, AdjacentAlly, AdjacentAllyOrSelf, AdjacentFoe, AllAdjacent,
    AllAdjacentFoes, Allies, AllySide, AllyTeam, FoeSide, All, RandomNormal,
    Scripted, SelfTarget,
}

impl Target {
    fn from_name(s: &str) -> Target {
        match s {
            "normal" => Target::Normal,
            "any" => Target::Any,
            "adjacentAlly" => Target::AdjacentAlly,
            "adjacentAllyOrSelf" => Target::AdjacentAllyOrSelf,
            "adjacentFoe" => Target::AdjacentFoe,
            "allAdjacent" => Target::AllAdjacent,
            "allAdjacentFoes" => Target::AllAdjacentFoes,
            "allies" => Target::Allies,
            "allySide" => Target::AllySide,
            "allyTeam" => Target::AllyTeam,
            "foeSide" => Target::FoeSide,
            "all" => Target::All,
            "randomNormal" => Target::RandomNormal,
            "scripted" => Target::Scripted,
            _ => Target::SelfTarget,
        }
    }
    /// Moves for which the player picks a target slot.
    pub fn needs_choice(self) -> bool {
        matches!(self, Target::Normal | Target::Any | Target::AdjacentAlly | Target::AdjacentAllyOrSelf | Target::AdjacentFoe)
    }
    pub fn is_spread(self) -> bool {
        matches!(self, Target::AllAdjacent | Target::AllAdjacentFoes)
    }
}

// ------------------------------------------------------------- move flags
pub mod flag {
    pub const CONTACT: u64 = 1 << 0;
    pub const PROTECT: u64 = 1 << 1;
    pub const SOUND: u64 = 1 << 2;
    pub const PUNCH: u64 = 1 << 3;
    pub const BITE: u64 = 1 << 4;
    pub const SLICING: u64 = 1 << 5;
    pub const PULSE: u64 = 1 << 6;
    pub const WIND: u64 = 1 << 7;
    pub const POWDER: u64 = 1 << 8;
    pub const BULLET: u64 = 1 << 9;
    pub const HEAL: u64 = 1 << 10;
    pub const DANCE: u64 = 1 << 11;
    pub const REFLECTABLE: u64 = 1 << 12;
    pub const DEFROST: u64 = 1 << 13;
    pub const BYPASSSUB: u64 = 1 << 14;
    pub const CHARGE: u64 = 1 << 15;
    pub const RECHARGE: u64 = 1 << 16;
    pub const FAILENCORE: u64 = 1 << 17;
    pub const CANTUSETWICE: u64 = 1 << 18;
    pub const NONSKY: u64 = 1 << 19;
    pub const ALLYANIM: u64 = 1 << 20;
    pub const MIRROR: u64 = 1 << 21;
    pub const SNATCH: u64 = 1 << 22;
    pub const GRAVITY: u64 = 1 << 23;
    pub const METRONOME: u64 = 1 << 24;

    pub fn from_name(s: &str) -> u64 {
        match s {
            "contact" => CONTACT,
            "protect" => PROTECT,
            "sound" => SOUND,
            "punch" => PUNCH,
            "bite" => BITE,
            "slicing" => SLICING,
            "pulse" => PULSE,
            "wind" => WIND,
            "powder" => POWDER,
            "bullet" => BULLET,
            "heal" => HEAL,
            "dance" => DANCE,
            "reflectable" => REFLECTABLE,
            "defrost" => DEFROST,
            "bypasssub" => BYPASSSUB,
            "charge" => CHARGE,
            "recharge" => RECHARGE,
            "failencore" => FAILENCORE,
            "cantusetwice" => CANTUSETWICE,
            "nonsky" => NONSKY,
            "allyanim" => ALLYANIM,
            "mirror" => MIRROR,
            "snatch" => SNATCH,
            "gravity" => GRAVITY,
            "metronome" => METRONOME,
            _ => 0,
        }
    }
}

// ------------------------------------------------------------------ boosts
/// Stat stages: atk, def, spa, spd, spe, accuracy, evasion.
pub type Boosts = [i8; 7];
pub const BOOST_NAMES: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];

fn boosts_from(map: &Option<HashMap<String, i32>>) -> Option<Boosts> {
    let map = map.as_ref()?;
    let mut b = [0i8; 7];
    for (k, v) in map {
        if let Some(i) = BOOST_NAMES.iter().position(|n| n == k) {
            b[i] = *v as i8;
        }
    }
    Some(b)
}

// ------------------------------------------------------------------ status
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status { None, Brn, Par, Slp, Frz, Psn, Tox }

impl Status {
    pub fn from_name(s: &str) -> Status {
        match s {
            "brn" => Status::Brn,
            "par" => Status::Par,
            "slp" => Status::Slp,
            "frz" => Status::Frz,
            "psn" => Status::Psn,
            "tox" => Status::Tox,
            _ => Status::None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Weather { None, Sun, Rain, Sand, Snow, HarshSun, HeavyRain, StrongWinds }

impl Weather {
    pub fn from_name(s: &str) -> Weather {
        match s {
            "sunnyday" | "SunnyDay" => Weather::Sun,
            "raindance" | "RainDance" => Weather::Rain,
            "sandstorm" | "Sandstorm" => Weather::Sand,
            "snowscape" | "Snowscape" | "snow" | "hail" | "Hail" => Weather::Snow,
            "desolateland" | "DesolateLand" => Weather::HarshSun,
            "primordialsea" | "PrimordialSea" => Weather::HeavyRain,
            "deltastream" | "DeltaStream" => Weather::StrongWinds,
            _ => Weather::None,
        }
    }
    pub fn is_sun(self) -> bool { matches!(self, Weather::Sun | Weather::HarshSun) }
    pub fn is_rain(self) -> bool { matches!(self, Weather::Rain | Weather::HeavyRain) }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Terrain { None, Electric, Grassy, Misty, Psychic }

impl Terrain {
    pub fn from_name(s: &str) -> Terrain {
        match s {
            "electricterrain" => Terrain::Electric,
            "grassyterrain" => Terrain::Grassy,
            "mistyterrain" => Terrain::Misty,
            "psychicterrain" => Terrain::Psychic,
            _ => Terrain::None,
        }
    }
}

// ------------------------------------------------------------- raw JSON
#[derive(Deserialize)]
struct RawDex {
    format: String,
    types: Vec<String>,
    type_chart: Vec<Vec<i8>>,
    natures: HashMap<String, (Option<String>, Option<String>)>,
    species: Vec<RawSpecies>,
    moves: Vec<RawMove>,
    items: Vec<RawItem>,
    abilities: Vec<RawAbility>,
}

#[derive(Deserialize)]
struct RawSpecies {
    id: String,
    name: String,
    base_species: String,
    types: Vec<String>,
    base_stats: [u16; 6],
    abilities: Vec<String>,
    weight_hg: u32,
    is_mega: bool,
    required_item: Option<String>,
}

#[derive(Deserialize)]
struct RawSecondary {
    chance: u32,
    status: Option<String>,
    volatile: Option<String>,
    boosts: Option<HashMap<String, i32>>,
    self_boosts: Option<HashMap<String, i32>>,
    handlers: Vec<String>,
}

#[derive(Deserialize)]
struct RawSelf {
    boosts: Option<HashMap<String, i32>>,
    volatile: Option<String>,
    side_condition: Option<String>,
    handlers: Vec<String>,
}

#[derive(Deserialize)]
struct RawMove {
    id: String,
    name: String,
    #[serde(rename = "type")]
    typ: String,
    category: String,
    base_power: u32,
    accuracy: Option<u32>,
    priority: i32,
    pp: u32,
    target: String,
    flags: Vec<String>,
    crit_ratio: u32,
    will_crit: bool,
    multihit: Option<Vec<u32>>,
    drain: Option<(u32, u32)>,
    recoil: Option<(u32, u32)>,
    heal: Option<(u32, u32)>,
    damage: Option<serde_json::Value>,
    ohko: bool,
    status: Option<String>,
    boosts: Option<HashMap<String, i32>>,
    volatile: Option<String>,
    side_condition: Option<String>,
    pseudo_weather: Option<String>,
    weather: Option<String>,
    terrain: Option<String>,
    self_switch: Option<serde_json::Value>,
    force_switch: bool,
    self_destruct: Option<serde_json::Value>,
    breaks_protect: bool,
    stalling_move: bool,
    ignore_immunity: Option<serde_json::Value>,
    ignore_ability: bool,
    ignore_defensive: bool,
    ignore_evasion: bool,
    override_offensive_stat: Option<String>,
    override_offensive_pokemon: Option<String>,
    override_defensive_stat: Option<String>,
    has_crash_damage: bool,
    #[serde(rename = "self")]
    self_effect: Option<RawSelf>,
    self_boost: Option<HashMap<String, i32>>,
    secondaries: Vec<RawSecondary>,
    handlers: Vec<String>,
    condition_handlers: Vec<String>,
}

#[derive(Deserialize)]
struct RawItem {
    id: String,
    name: String,
    mega_stone: Option<HashMap<String, String>>,
    is_berry: bool,
    is_choice: bool,
    fling_power: Option<u32>,
    handlers: Vec<String>,
}

#[derive(Deserialize)]
struct RawAbility {
    id: String,
    name: String,
    flags: Vec<String>,
    handlers: Vec<String>,
}

// ------------------------------------------------------------------ species
#[derive(Clone, Debug)]
pub struct Species {
    pub id: String,
    pub name: String,
    pub base_species: String,
    pub types: [Type; 2],
    pub base_stats: [u16; 6],
    pub abilities: Vec<AbilityId>,
    pub weight_hg: u32,
    pub is_mega: bool,
    pub required_item: Option<ItemId>,
}

// ------------------------------------------------------------------- moves
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FixedDamage { None, Level, Value(u16) }

#[derive(Clone, Debug)]
pub struct Secondary {
    pub chance: u8,
    pub status: Status,
    pub volatile: Option<String>,
    pub boosts: Option<Boosts>,
    pub self_boosts: Option<Boosts>,
    pub has_code: bool,
}

#[derive(Clone, Debug)]
pub struct Move {
    pub id: String,
    pub name: String,
    pub typ: Type,
    pub category: Category,
    pub base_power: u16,
    pub accuracy: Option<u8>,
    pub priority: i8,
    pub pp: u8,
    pub target: Target,
    pub flags: u64,
    pub crit_ratio: u8,
    pub will_crit: bool,
    pub multihit: Option<(u8, u8)>,
    pub drain: Option<(u16, u16)>,
    pub recoil: Option<(u16, u16)>,
    pub heal: Option<(u16, u16)>,
    pub fixed_damage: FixedDamage,
    pub ohko: bool,
    pub status: Status,
    pub boosts: Option<Boosts>,
    pub volatile: Option<String>,
    pub side_condition: Option<String>,
    pub pseudo_weather: Option<String>,
    pub weather: Weather,
    pub terrain: Terrain,
    pub self_switch: bool,
    pub force_switch: bool,
    pub self_destruct: bool,
    pub breaks_protect: bool,
    pub stalling: bool,
    pub ignore_immunity: bool,
    pub ignore_ability: bool,
    pub ignore_defensive: bool,
    pub ignore_evasion: bool,
    /// Body Press: attack with the user's Defense.
    pub offensive_stat_def: bool,
    /// Foul Play: the target's Attack.
    pub offensive_target: bool,
    /// Psyshock and friends: hit the physical Defense.
    pub defensive_stat_def: bool,
    pub crash_damage: bool,
    pub self_boosts: Option<Boosts>,
    pub self_volatile: Option<String>,
    pub secondaries: Vec<Secondary>,
    pub fx: MoveFx,
    /// Showdown implements part of this move in code.
    pub has_code: bool,
}

impl Move {
    pub fn has(&self, f: u64) -> bool { self.flags & f != 0 }
    pub fn is_status(&self) -> bool { self.category == Category::Status }
}

/// Moves whose behaviour needs code beyond the data, by what the engine does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoveFx {
    /// Fully described by the data.
    None,
    /// Has code in Showdown that the engine does not implement yet.
    Unimplemented,
    Protect, Detect, SpikyShield, KingsShield, BanefulBunker, SilkTrap, BurningBulwark, Obstruct,
    WideGuard, QuickGuard, Endure,
    FakeOut, FirstImpression,
    KnockOff, SuckerPunch, ThunderClap,
    HelpingHand, FollowMe, RagePowder,
    Tailwind, TrickRoom, Reflect, LightScreen, AuroraVeil,
    Encore, Taunt, Trick, Switcheroo, Haze, ClearSmog,
    Roost, Moonlight, Synthesis, MorningSun, ShoreUp, Rest, StrengthSap, LifeDew, JungleHealing,
    HealPulse, FloralHealing, PollenPuff,
    UTurn, PartingShot,
    HeavySlam, HeatCrash, LowKick, GrassKnot,
    Eruption, WaterSpout, DragonEnergy,
    Facade, Hex, Venoshock, BrineLike, Acrobatics, StompingTantrum, LastRespects, RageFist,
    TripleAxel, PopulationBomb,
    WeatherBall, Hurricane, Thunder, Blizzard, SolarBeam, SolarBlade,
    FreezeDry, Poltergeist, HighJumpKick, FinalGambit, Psyblade, ExpandingForce, RisingVoltage,
    BodyPress, FoulPlay, Yawn, LeechSeed, PerishSong, Substitute, Snarl, Coaching, Howl,
    BeatUp, BurnUp, DoubleShock, IceSpinner, CeaselessEdge, StoneAxe, SaltCure, Spore,
    TerrainPulse, CollisionCourse, ElectroDrift, Bolt, FickleBeam, NoRetreat, ShedTail,
    Teleport, Memento, HealingWish, LunarDance, Wish, Thief, Covet, Bestow, Recycle, AfterYou,
    Quash, AllySwitch, Instruct, Decorate, RevivalBlessing, TemperFlare, Uproar,
}

impl MoveFx {
    fn from_id(id: &str) -> MoveFx {
        use MoveFx::*;
        match id {
            "protect" => Protect,
            "detect" => Detect,
            "spikyshield" => SpikyShield,
            "kingsshield" => KingsShield,
            "banefulbunker" => BanefulBunker,
            "silktrap" => SilkTrap,
            "burningbulwark" => BurningBulwark,
            "obstruct" => Obstruct,
            "wideguard" => WideGuard,
            "quickguard" => QuickGuard,
            "endure" => Endure,
            "fakeout" => FakeOut,
            "firstimpression" => FirstImpression,
            "knockoff" => KnockOff,
            "suckerpunch" => SuckerPunch,
            "thunderclap" => ThunderClap,
            "helpinghand" => HelpingHand,
            "followme" => FollowMe,
            "ragepowder" => RagePowder,
            "tailwind" => Tailwind,
            "trickroom" => TrickRoom,
            "reflect" => Reflect,
            "lightscreen" => LightScreen,
            "auroraveil" => AuroraVeil,
            "encore" => Encore,
            "taunt" => Taunt,
            "trick" => Trick,
            "switcheroo" => Switcheroo,
            "haze" => Haze,
            "clearsmog" => ClearSmog,
            "roost" => Roost,
            "moonlight" => Moonlight,
            "synthesis" => Synthesis,
            "morningsun" => MorningSun,
            "shoreup" => ShoreUp,
            "rest" => Rest,
            "strengthsap" => StrengthSap,
            "lifedew" => LifeDew,
            "junglehealing" => JungleHealing,
            "healpulse" => HealPulse,
            "floralhealing" => FloralHealing,
            "pollenpuff" => PollenPuff,
            "uturn" | "voltswitch" | "flipturn" => UTurn,
            "partingshot" => PartingShot,
            "heavyslam" => HeavySlam,
            "heatcrash" => HeatCrash,
            "lowkick" => LowKick,
            "grassknot" => GrassKnot,
            "eruption" => Eruption,
            "waterspout" => WaterSpout,
            "dragonenergy" => DragonEnergy,
            "facade" => Facade,
            "hex" => Hex,
            "venoshock" => Venoshock,
            "brine" => BrineLike,
            "acrobatics" => Acrobatics,
            "stompingtantrum" => StompingTantrum,
            "lastrespects" => LastRespects,
            "ragefist" => RageFist,
            "tripleaxel" => TripleAxel,
            "populationbomb" => PopulationBomb,
            "weatherball" => WeatherBall,
            "hurricane" => Hurricane,
            "thunder" => Thunder,
            "blizzard" => Blizzard,
            "solarbeam" => SolarBeam,
            "solarblade" => SolarBlade,
            "freezedry" => FreezeDry,
            "poltergeist" => Poltergeist,
            "highjumpkick" | "jumpkick" | "supercellslam" | "axekick" => HighJumpKick,
            "finalgambit" => FinalGambit,
            "psyblade" => Psyblade,
            "expandingforce" => ExpandingForce,
            "risingvoltage" => RisingVoltage,
            "bodypress" => BodyPress,
            "foulplay" => FoulPlay,
            "yawn" => Yawn,
            "leechseed" => LeechSeed,
            "perishsong" => PerishSong,
            "substitute" => Substitute,
            "coaching" => Coaching,
            "beatup" => BeatUp,
            "burnup" => BurnUp,
            "doubleshock" => DoubleShock,
            "icespinner" => IceSpinner,
            "ceaselessedge" => CeaselessEdge,
            "stoneaxe" => StoneAxe,
            "saltcure" => SaltCure,
            "terrainpulse" => TerrainPulse,
            "collisioncourse" => CollisionCourse,
            "electrodrift" => ElectroDrift,
            "boltbeak" | "fishiousrend" => Bolt,
            "ficklebeam" => FickleBeam,
            "noretreat" => NoRetreat,
            "shedtail" => ShedTail,
            "teleport" => Teleport,
            "memento" => Memento,
            "healingwish" => HealingWish,
            "lunardance" => LunarDance,
            "wish" => Wish,
            "thief" => Thief,
            "covet" => Covet,
            "afteryou" => AfterYou,
            "quash" => Quash,
            "allyswitch" => AllySwitch,
            "instruct" => Instruct,
            "decorate" => Decorate,
            "revivalblessing" => RevivalBlessing,
            "temperflare" => TemperFlare,
            _ => None,
        }
    }
}

// ----------------------------------------------------------------- items
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ItemFx {
    None,
    Other,
    MegaStone,
    LifeOrb, ChoiceBand, ChoiceSpecs, ChoiceScarf, Leftovers, BlackSludge, SitrusBerry,
    AssaultVest, FocusSash, LightClay, WhiteHerb, MentalHerb, WideLens, RockyHelmet, FlameOrb,
    ToxicOrb, ChestoBerry, LumBerry, WeaknessPolicy, LightBall, ExpertBelt, ClearAmulet,
    CovertCloak, SafetyGoggles, ScopeLens, RazorClaw, BrightPowder, QuickClaw, EjectButton,
    EjectPack, RedCard, AirBalloon, ShellBell, PunchingGlove, LoadedDice, ProtectivePads,
    Leek, MuscleBand, WiseGlasses, MetalCoat, KingsRock, HeatRock, DampRock, SmoothRock, IcyRock,
    TerrainExtender, BigRoot, Eviolite, AbilityShield, ThroatSpray, RoomService, AdrenalineOrb,
    MirrorHerb, BoosterEnergy, OranBerry, ResistBerry(Type), PinchBerry, StatusBerry,
    /// Type-boosting held items (Charcoal, Mystic Water, ...): 1.2x.
    TypeBoost(Type),
}

fn item_fx(id: &str, is_mega: bool) -> ItemFx {
    use ItemFx::*;
    if is_mega {
        return MegaStone;
    }
    let type_boost = |t: &str| TypeBoost(Type::from_name(t));
    match id {
        "" => None,
        "lifeorb" => LifeOrb,
        "choiceband" => ChoiceBand,
        "choicespecs" => ChoiceSpecs,
        "choicescarf" => ChoiceScarf,
        "leftovers" => Leftovers,
        "blacksludge" => BlackSludge,
        "sitrusberry" => SitrusBerry,
        "assaultvest" => AssaultVest,
        "focussash" => FocusSash,
        "lightclay" => LightClay,
        "whiteherb" => WhiteHerb,
        "mentalherb" => MentalHerb,
        "widelens" => WideLens,
        "rockyhelmet" => RockyHelmet,
        "flameorb" => FlameOrb,
        "toxicorb" => ToxicOrb,
        "chestoberry" => ChestoBerry,
        "lumberry" => LumBerry,
        "weaknesspolicy" => WeaknessPolicy,
        "lightball" => LightBall,
        "expertbelt" => ExpertBelt,
        "clearamulet" => ClearAmulet,
        "covertcloak" => CovertCloak,
        "safetygoggles" => SafetyGoggles,
        "scopelens" => ScopeLens,
        "razorclaw" => RazorClaw,
        "brightpowder" => BrightPowder,
        "quickclaw" => QuickClaw,
        "ejectbutton" => EjectButton,
        "ejectpack" => EjectPack,
        "redcard" => RedCard,
        "airballoon" => AirBalloon,
        "shellbell" => ShellBell,
        "punchingglove" => PunchingGlove,
        "loadeddice" => LoadedDice,
        "protectivepads" => ProtectivePads,
        "leek" | "stick" => Leek,
        "muscleband" => MuscleBand,
        "wiseglasses" => WiseGlasses,
        "kingsrock" | "razorfang" => KingsRock,
        "heatrock" => HeatRock,
        "damprock" => DampRock,
        "smoothrock" => SmoothRock,
        "icyrock" => IcyRock,
        "terrainextender" => TerrainExtender,
        "bigroot" => BigRoot,
        "eviolite" => Eviolite,
        "abilityshield" => AbilityShield,
        "throatspray" => ThroatSpray,
        "roomservice" => RoomService,
        "adrenalineorb" => AdrenalineOrb,
        "mirrorherb" => MirrorHerb,
        "boosterenergy" => BoosterEnergy,
        "oranberry" => OranBerry,
        "silkscarf" => type_boost("Normal"),
        "charcoal" => type_boost("Fire"),
        "mysticwater" => type_boost("Water"),
        "miracleseed" => type_boost("Grass"),
        "magnet" => type_boost("Electric"),
        "nevermeltice" => type_boost("Ice"),
        "blackbelt" => type_boost("Fighting"),
        "poisonbarb" => type_boost("Poison"),
        "softsand" => type_boost("Ground"),
        "sharpbeak" => type_boost("Flying"),
        "twistedspoon" => type_boost("Psychic"),
        "silverpowder" => type_boost("Bug"),
        "hardstone" => type_boost("Rock"),
        "spelltag" => type_boost("Ghost"),
        "dragonfang" => type_boost("Dragon"),
        "blackglasses" => type_boost("Dark"),
        "metalcoat" => type_boost("Steel"),
        "fairyfeather" => type_boost("Fairy"),
        "occaberry" => ResistBerry(Type::Fire),
        "passhoberry" => ResistBerry(Type::Water),
        "wacanberry" => ResistBerry(Type::Electric),
        "rindoberry" => ResistBerry(Type::Grass),
        "yacheberry" => ResistBerry(Type::Ice),
        "chopleberry" => ResistBerry(Type::Fighting),
        "kebiaberry" => ResistBerry(Type::Poison),
        "shucaberry" => ResistBerry(Type::Ground),
        "cobaberry" => ResistBerry(Type::Flying),
        "payapaberry" => ResistBerry(Type::Psychic),
        "tangaberry" => ResistBerry(Type::Bug),
        "chartiberry" => ResistBerry(Type::Rock),
        "kasibberry" => ResistBerry(Type::Ghost),
        "habanberry" => ResistBerry(Type::Dragon),
        "colburberry" => ResistBerry(Type::Dark),
        "babiriberry" => ResistBerry(Type::Steel),
        "roseliberry" => ResistBerry(Type::Fairy),
        "chilanberry" => ResistBerry(Type::Normal),
        _ => Other,
    }
}

#[derive(Clone, Debug)]
pub struct Item {
    pub id: String,
    pub name: String,
    /// base species id -> mega species
    pub mega_stone: Vec<(String, SpeciesId)>,
    pub is_berry: bool,
    pub is_choice: bool,
    pub fling_power: u16,
    pub fx: ItemFx,
    pub has_code: bool,
}

// --------------------------------------------------------------- abilities
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AbilityFx {
    None,
    Other,
    Intimidate, Levitate, Sturdy, Prankster, Regenerator, Defiant, Competitive, CursedBody,
    NaturalCure, ClearBody, WhiteSmoke, FullMetalBody, SpeedBoost, Blaze, Overgrow, Torrent, Swarm,
    FlashFire, InnerFocus, LightningRod, StormDrain, Chlorophyll, SwiftSwim, SandRush, SlushRush,
    Justified, Technician, ThickFat, SapSipper, SnowWarning, Drought, Drizzle, SandStream,
    Sharpness, CompoundEyes, Scrappy, Unaware, Unnerve, RockHead, Limber, HugePower, PurePower,
    NoGuard, HyperCutter, Hospitality, SheerForce, ToughClaws, MotorDrive, VoltAbsorb,
    WaterAbsorb, DrySkin, EarthEater, WellBakedBody, Unburden, PoisonHeal, Bulletproof,
    Soundproof, FlowerVeil, Guts, SurgeSurfer, Infiltrator, IronFist, Berserk, Reckless,
    PsychicSurge, ElectricSurge, GrassySurge, MistySurge, SolidRock, Filter, PrismArmor,
    Multiscale, ShadowShield, Static, FlameBody, PoisonPoint, RainDish, IceBody, Adaptability,
    Contrary, MoldBreaker, Teravolt, Turboblaze, Stamina, MagicGuard, StrongJaw, MegaLauncher,
    RoughSkin, IronBarbs, Moxie, GoodAsGold, FurCoat, Pixilate, Aerilate, Refrigerate,
    Galvanize, Normalize, LiquidVoice, PunkRock, Oblivious, OwnTempo, Steadfast, ShieldDust,
    SkillLink, SereneGrace, Hustle, Analytic, TintedLens, SandForce, SolarPower, Protean,
    Libero, Overcoat, MagicBounce, QueenlyMajesty, Dazzling, ArmorTail, PsychicSurgeLike,
    Simple, AirLock, CloudNine, Pressure, Trace, Frisk, Illusion, Synchronize, WaterBubble,
    Heatproof, IceScales, Fluffy, Steelworker, Transistor, DragonsMaw, RockyPayload,
    SheerCold, GuardDog, Rattled, MirrorArmor, Mummy, Sniper, SuperLuck, Merciless,
    CuteCharm, EffectSpore, Stench, PoisonTouch, Corrosion, Insomnia, VitalSpirit,
    SweetVeil, ImmunityAb, WaterVeil, MagmaArmor, ThermalExchange, PurifyingSalt, Damp,
    BattleArmor, ShellArmor, Truant, Slow, Defeatist, Klutz, Moody, Download, Imposter,
    WindRider, WindPower, ToxicDebris, SeedSower, EmergencyExit, WimpOut, Forecast, AngerPoint,
    WeakArmor, Justice, Hydration, LeafGuard, ShedSkin, Healer, Pickpocket, Magician, Pickup,
    Harvest, Gluttony, Ripen, CheekPouch, Costar, Commander, Opportunist, SupremeOverlord,
    ZeroToHero, Protosynthesis, QuarkDrive, OrichalcumPulse, HadronEngine, SharpnessLike,
    MindsEye, Neuroforce, Gorilla, Parental,
}

fn ability_fx(id: &str) -> AbilityFx {
    use AbilityFx::*;
    match id {
        "" | "noability" => None,
        "intimidate" => Intimidate,
        "levitate" => Levitate,
        "sturdy" => Sturdy,
        "prankster" => Prankster,
        "regenerator" => Regenerator,
        "defiant" => Defiant,
        "competitive" => Competitive,
        "cursedbody" => CursedBody,
        "naturalcure" => NaturalCure,
        "clearbody" => ClearBody,
        "whitesmoke" => WhiteSmoke,
        "fullmetalbody" => FullMetalBody,
        "speedboost" => SpeedBoost,
        "blaze" => Blaze,
        "overgrow" => Overgrow,
        "torrent" => Torrent,
        "swarm" => Swarm,
        "flashfire" => FlashFire,
        "innerfocus" => InnerFocus,
        "lightningrod" => LightningRod,
        "stormdrain" => StormDrain,
        "chlorophyll" => Chlorophyll,
        "swiftswim" => SwiftSwim,
        "sandrush" => SandRush,
        "slushrush" => SlushRush,
        "justified" => Justified,
        "technician" => Technician,
        "thickfat" => ThickFat,
        "sapsipper" => SapSipper,
        "snowwarning" => SnowWarning,
        "drought" => Drought,
        "drizzle" => Drizzle,
        "sandstream" => SandStream,
        "sharpness" => Sharpness,
        "compoundeyes" => CompoundEyes,
        "scrappy" => Scrappy,
        "unaware" => Unaware,
        "unnerve" => Unnerve,
        "rockhead" => RockHead,
        "limber" => Limber,
        "hugepower" => HugePower,
        "purepower" => PurePower,
        "noguard" => NoGuard,
        "hypercutter" => HyperCutter,
        "hospitality" => Hospitality,
        "sheerforce" => SheerForce,
        "toughclaws" => ToughClaws,
        "motordrive" => MotorDrive,
        "voltabsorb" => VoltAbsorb,
        "waterabsorb" => WaterAbsorb,
        "dryskin" => DrySkin,
        "eartheater" => EarthEater,
        "wellbakedbody" => WellBakedBody,
        "unburden" => Unburden,
        "poisonheal" => PoisonHeal,
        "bulletproof" => Bulletproof,
        "soundproof" => Soundproof,
        "flowerveil" => FlowerVeil,
        "guts" => Guts,
        "surgesurfer" => SurgeSurfer,
        "infiltrator" => Infiltrator,
        "ironfist" => IronFist,
        "berserk" => Berserk,
        "reckless" => Reckless,
        "psychicsurge" => PsychicSurge,
        "electricsurge" => ElectricSurge,
        "grassysurge" => GrassySurge,
        "mistysurge" => MistySurge,
        "solidrock" => SolidRock,
        "filter" => Filter,
        "prismarmor" => PrismArmor,
        "multiscale" => Multiscale,
        "shadowshield" => ShadowShield,
        "static" => Static,
        "flamebody" => FlameBody,
        "poisonpoint" => PoisonPoint,
        "raindish" => RainDish,
        "icebody" => IceBody,
        "adaptability" => Adaptability,
        "contrary" => Contrary,
        "moldbreaker" => MoldBreaker,
        "teravolt" => Teravolt,
        "turboblaze" => Turboblaze,
        "stamina" => Stamina,
        "magicguard" => MagicGuard,
        "strongjaw" => StrongJaw,
        "megalauncher" => MegaLauncher,
        "roughskin" => RoughSkin,
        "ironbarbs" => IronBarbs,
        "moxie" => Moxie,
        "goodasgold" => GoodAsGold,
        "furcoat" => FurCoat,
        "pixilate" => Pixilate,
        "aerilate" => Aerilate,
        "refrigerate" => Refrigerate,
        "galvanize" => Galvanize,
        "normalize" => Normalize,
        "liquidvoice" => LiquidVoice,
        "punkrock" => PunkRock,
        "oblivious" => Oblivious,
        "owntempo" => OwnTempo,
        "steadfast" => Steadfast,
        "shielddust" => ShieldDust,
        "skilllink" => SkillLink,
        "serenegrace" => SereneGrace,
        "hustle" => Hustle,
        "analytic" => Analytic,
        "tintedlens" => TintedLens,
        "sandforce" => SandForce,
        "solarpower" => SolarPower,
        "protean" => Protean,
        "libero" => Libero,
        "overcoat" => Overcoat,
        "magicbounce" => MagicBounce,
        "queenlymajesty" => QueenlyMajesty,
        "dazzling" => Dazzling,
        "armortail" => ArmorTail,
        "simple" => Simple,
        "airlock" => AirLock,
        "cloudnine" => CloudNine,
        "pressure" => Pressure,
        "trace" => Trace,
        "frisk" => Frisk,
        "illusion" => Illusion,
        "synchronize" => Synchronize,
        "waterbubble" => WaterBubble,
        "heatproof" => Heatproof,
        "icescales" => IceScales,
        "fluffy" => Fluffy,
        "steelworker" => Steelworker,
        "transistor" => Transistor,
        "dragonsmaw" => DragonsMaw,
        "rockypayload" => RockyPayload,
        "guarddog" => GuardDog,
        "rattled" => Rattled,
        "mirrorarmor" => MirrorArmor,
        "sniper" => Sniper,
        "superluck" => SuperLuck,
        "merciless" => Merciless,
        "cutecharm" => CuteCharm,
        "effectspore" => EffectSpore,
        "stench" => Stench,
        "poisontouch" => PoisonTouch,
        "corrosion" => Corrosion,
        "insomnia" => Insomnia,
        "vitalspirit" => VitalSpirit,
        "sweetveil" => SweetVeil,
        "immunity" => ImmunityAb,
        "waterveil" => WaterVeil,
        "magmaarmor" => MagmaArmor,
        "thermalexchange" => ThermalExchange,
        "purifyingsalt" => PurifyingSalt,
        "damp" => Damp,
        "battlearmor" => BattleArmor,
        "shellarmor" => ShellArmor,
        "truant" => Truant,
        "defeatist" => Defeatist,
        "klutz" => Klutz,
        "moody" => Moody,
        "download" => Download,
        "windrider" => WindRider,
        "windpower" => WindPower,
        "toxicdebris" => ToxicDebris,
        "seedsower" => SeedSower,
        "emergencyexit" => EmergencyExit,
        "wimpout" => WimpOut,
        "forecast" => Forecast,
        "angerpoint" => AngerPoint,
        "weakarmor" => WeakArmor,
        "hydration" => Hydration,
        "leafguard" => LeafGuard,
        "shedskin" => ShedSkin,
        "healer" => Healer,
        "pickpocket" => Pickpocket,
        "magician" => Magician,
        "pickup" => Pickup,
        "harvest" => Harvest,
        "gluttony" => Gluttony,
        "ripen" => Ripen,
        "cheekpouch" => CheekPouch,
        "costar" => Costar,
        "commander" => Commander,
        "opportunist" => Opportunist,
        "supremeoverlord" => SupremeOverlord,
        "zerotohero" => ZeroToHero,
        "protosynthesis" => Protosynthesis,
        "quarkdrive" => QuarkDrive,
        "orichalcumpulse" => OrichalcumPulse,
        "hadronengine" => HadronEngine,
        "mindseye" => MindsEye,
        "neuroforce" => Neuroforce,
        "gorillatactics" => Gorilla,
        "parentalbond" => Parental,
        _ => Other,
    }
}

#[derive(Clone, Debug)]
pub struct Ability {
    pub id: String,
    pub name: String,
    pub breakable: bool,
    pub fx: AbilityFx,
    pub has_code: bool,
}

// -------------------------------------------------------------------- dex
#[derive(Clone, Debug)]
pub struct Dex {
    pub format: String,
    /// type_chart[attacking][defending]: 0, 1 (super effective), -1 (resisted), IMMUNE
    pub type_chart: [[i8; N_TYPES]; N_TYPES],
    pub natures: HashMap<String, (Option<usize>, Option<usize>)>,
    pub species: Vec<Species>,
    pub moves: Vec<Move>,
    pub items: Vec<Item>,
    pub abilities: Vec<Ability>,
    species_index: HashMap<String, SpeciesId>,
    move_index: HashMap<String, MoveId>,
    item_index: HashMap<String, ItemId>,
    ability_index: HashMap<String, AbilityId>,
}

const STAT_NAMES: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];

impl Dex {
    pub fn load(path: impl AsRef<Path>) -> Result<Dex, String> {
        let text = std::fs::read_to_string(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        Dex::from_json(&text)
    }

    /// The dex shipped with the crate (engine/data/dex.json).
    pub fn bundled() -> Dex {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data").join("dex.json");
        Dex::load(path).expect("engine/data/dex.json (run scripts/gen_engine_data.js)")
    }

    pub fn from_json(text: &str) -> Result<Dex, String> {
        let raw: RawDex = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if raw.types.len() != N_TYPES || raw.types.iter().zip(TYPE_NAMES).any(|(a, b)| a != b) {
            return Err(format!("unexpected type list {:?}", raw.types));
        }
        let mut type_chart = [[0i8; N_TYPES]; N_TYPES];
        for (a, row) in raw.type_chart.iter().enumerate() {
            for (d, v) in row.iter().enumerate() {
                type_chart[a][d] = *v;
            }
        }
        let stat_index = |s: &Option<String>| s.as_ref().and_then(|s| STAT_NAMES.iter().position(|n| n == s));
        let natures = raw.natures.iter().map(|(k, (p, m))| (k.clone(), (stat_index(p), stat_index(m)))).collect();

        let ability_index: HashMap<String, AbilityId> =
            raw.abilities.iter().enumerate().map(|(i, a)| (a.id.clone(), i as AbilityId)).collect();
        let item_index: HashMap<String, ItemId> =
            raw.items.iter().enumerate().map(|(i, a)| (a.id.clone(), i as ItemId)).collect();
        let species_index: HashMap<String, SpeciesId> =
            raw.species.iter().enumerate().map(|(i, a)| (a.id.clone(), i as SpeciesId)).collect();
        let move_index: HashMap<String, MoveId> =
            raw.moves.iter().enumerate().map(|(i, a)| (a.id.clone(), i as MoveId)).collect();

        let species = raw
            .species
            .iter()
            .map(|s| Species {
                id: s.id.clone(),
                name: s.name.clone(),
                base_species: s.base_species.clone(),
                types: [
                    Type::from_name(&s.types[0]),
                    s.types.get(1).map(|t| Type::from_name(t)).unwrap_or(Type::None),
                ],
                base_stats: s.base_stats,
                abilities: s.abilities.iter().filter_map(|a| ability_index.get(a).copied()).collect(),
                weight_hg: s.weight_hg,
                is_mega: s.is_mega,
                required_item: s.required_item.as_ref().and_then(|i| item_index.get(i).copied()),
            })
            .collect();

        let moves = raw.moves.iter().map(|m| compile_move(m)).collect();

        let items = raw
            .items
            .iter()
            .map(|it| {
                let mega_stone: Vec<(String, SpeciesId)> = it
                    .mega_stone
                    .as_ref()
                    .map(|ms| {
                        ms.iter()
                            .filter_map(|(base, mega)| species_index.get(mega).map(|&s| (base.clone(), s)))
                            .collect()
                    })
                    .unwrap_or_default();
                let fx = item_fx(&it.id, !mega_stone.is_empty());
                Item {
                    id: it.id.clone(),
                    name: it.name.clone(),
                    is_berry: it.is_berry,
                    is_choice: it.is_choice,
                    fling_power: it.fling_power.unwrap_or(0) as u16,
                    has_code: !it.handlers.is_empty(),
                    mega_stone,
                    fx,
                }
            })
            .collect();

        let abilities = raw
            .abilities
            .iter()
            .map(|a| Ability {
                id: a.id.clone(),
                name: a.name.clone(),
                breakable: a.flags.iter().any(|f| f == "breakable"),
                fx: ability_fx(&a.id),
                has_code: !a.handlers.is_empty(),
            })
            .collect();

        Ok(Dex {
            format: raw.format,
            type_chart,
            natures,
            species,
            moves,
            items,
            abilities,
            species_index,
            move_index,
            item_index,
            ability_index,
        })
    }

    pub fn species_id(&self, id: &str) -> Option<SpeciesId> { self.species_index.get(id).copied() }
    pub fn move_id(&self, id: &str) -> Option<MoveId> { self.move_index.get(id).copied() }
    pub fn item_id(&self, id: &str) -> Option<ItemId> { self.item_index.get(id).copied() }
    pub fn ability_id(&self, id: &str) -> Option<AbilityId> { self.ability_index.get(id).copied() }

    pub fn species(&self, id: SpeciesId) -> &Species { &self.species[id as usize] }
    pub fn mv(&self, id: MoveId) -> &Move { &self.moves[id as usize] }
    pub fn item(&self, id: ItemId) -> &Item { &self.items[id as usize] }
    pub fn ability(&self, id: AbilityId) -> &Ability { &self.abilities[id as usize] }

    /// Type effectiveness exponent of `atk` on a Pokémon of `def` types (IMMUNE if any immunity).
    pub fn effectiveness(&self, atk: Type, def: &[Type; 2]) -> i8 {
        if atk == Type::None {
            return 0;
        }
        let mut total = 0i8;
        for &d in def {
            if d == Type::None {
                continue;
            }
            let e = self.type_chart[atk as usize][d as usize];
            if e == IMMUNE {
                return IMMUNE;
            }
            total += e;
        }
        total
    }

    /// Mega forme of `species` with `item`, if the item is its Mega Stone.
    pub fn mega_forme(&self, species: SpeciesId, item: ItemId) -> Option<SpeciesId> {
        let base = &self.species(species).base_species;
        let name = &self.species(species).id;
        self.item(item)
            .mega_stone
            .iter()
            .find(|(b, _)| b == name || b == base)
            .map(|(_, m)| *m)
    }
}

fn compile_move(m: &RawMove) -> Move {
    let flags = m.flags.iter().fold(0u64, |acc, f| acc | flag::from_name(f));
    let category = match m.category.as_str() {
        "Physical" => Category::Physical,
        "Special" => Category::Special,
        _ => Category::Status,
    };
    let fixed_damage = match &m.damage {
        Some(serde_json::Value::String(s)) if s == "level" => FixedDamage::Level,
        Some(serde_json::Value::Number(n)) => FixedDamage::Value(n.as_u64().unwrap_or(0) as u16),
        _ => FixedDamage::None,
    };
    let multihit = m.multihit.as_ref().map(|v| {
        let lo = v[0] as u8;
        let hi = *v.last().unwrap() as u8;
        (lo, hi)
    });
    let secondaries = m
        .secondaries
        .iter()
        .map(|s| Secondary {
            chance: s.chance.min(100) as u8,
            status: s.status.as_deref().map(Status::from_name).unwrap_or(Status::None),
            volatile: s.volatile.clone(),
            boosts: boosts_from(&s.boosts),
            self_boosts: boosts_from(&s.self_boosts),
            has_code: !s.handlers.is_empty(),
        })
        .collect::<Vec<_>>();
    let self_boosts = m
        .self_effect
        .as_ref()
        .and_then(|s| boosts_from(&s.boosts))
        .or_else(|| boosts_from(&m.self_boost));
    let fx_named = MoveFx::from_id(&m.id);
    let has_code = !m.handlers.is_empty()
        || !m.condition_handlers.is_empty()
        || m.self_effect.as_ref().map_or(false, |s| !s.handlers.is_empty())
        || secondaries.iter().any(|s| s.has_code);
    let fx = if fx_named != MoveFx::None {
        fx_named
    } else if has_code && !data_only_code(&m.id) {
        MoveFx::Unimplemented
    } else {
        MoveFx::None
    };
    Move {
        id: m.id.clone(),
        name: m.name.clone(),
        typ: Type::from_name(&m.typ),
        category,
        base_power: m.base_power as u16,
        accuracy: m.accuracy.map(|a| a.min(255) as u8),
        priority: m.priority as i8,
        pp: m.pp as u8,
        target: Target::from_name(&m.target),
        flags,
        crit_ratio: m.crit_ratio as u8,
        will_crit: m.will_crit,
        multihit,
        drain: m.drain.map(|(a, b)| (a as u16, b as u16)),
        recoil: m.recoil.map(|(a, b)| (a as u16, b as u16)),
        heal: m.heal.map(|(a, b)| (a as u16, b as u16)),
        fixed_damage,
        ohko: m.ohko,
        status: m.status.as_deref().map(Status::from_name).unwrap_or(Status::None),
        boosts: boosts_from(&m.boosts),
        volatile: m.volatile.clone(),
        side_condition: m.side_condition.clone(),
        pseudo_weather: m.pseudo_weather.clone(),
        weather: m.weather.as_deref().map(Weather::from_name).unwrap_or(Weather::None),
        terrain: m.terrain.as_deref().map(Terrain::from_name).unwrap_or(Terrain::None),
        self_switch: m.self_switch.as_ref().map_or(false, |v| !v.is_null() && v != &serde_json::Value::Bool(false)),
        force_switch: m.force_switch,
        self_destruct: m.self_destruct.as_ref().map_or(false, |v| !v.is_null() && v != &serde_json::Value::Bool(false)),
        breaks_protect: m.breaks_protect,
        stalling: m.stalling_move,
        ignore_immunity: matches!(m.ignore_immunity, Some(serde_json::Value::Bool(true))),
        ignore_ability: m.ignore_ability,
        ignore_defensive: m.ignore_defensive,
        ignore_evasion: m.ignore_evasion,
        offensive_stat_def: m.override_offensive_stat.as_deref() == Some("def"),
        offensive_target: m.override_offensive_pokemon.as_deref() == Some("target"),
        defensive_stat_def: m.override_defensive_stat.as_deref() == Some("def"),
        crash_damage: m.has_crash_damage,
        self_boosts,
        self_volatile: m.self_effect.as_ref().and_then(|s| s.volatile.clone()),
        secondaries,
        fx,
    has_code,
    }
}

/// Moves whose Showdown code only does what the engine already derives from data
/// (status/volatile/side condition/weather handled generically).
fn data_only_code(id: &str) -> bool {
    matches!(
        id,
        // weather and terrain setters
        "sunnyday" | "raindance" | "sandstorm" | "snowscape" | "hail"
        | "electricterrain" | "grassyterrain" | "mistyterrain" | "psychicterrain"
        // hazards and their removal handled by side conditions
        | "stealthrock" | "spikes" | "toxicspikes" | "stickyweb"
        // generic confusion/flinch/taunt-like volatiles applied by data
        | "confuseray" | "swagger" | "flatter" | "supersonic" | "sweetkiss" | "teeterdance"
        | "focusenergy" | "lockon" | "minimize" | "defensecurl"
    )
}

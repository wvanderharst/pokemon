//! vgcbot's opponent-stat belief (`vgcbot/belief.py`) and its damage
//! calculator (`vgcbot/damage.py`), written in Rust.
//!
//! The same tracker as `vgcbot.belief.Tracker`: it reads one player's log
//! lines as the battle goes, rules out the opponent's stat options no damage
//! roll or speed order fits, and `derive` turns an observation and the belief
//! into the network's `est_x` and `dmg_x`. Everything is a line-by-line port
//! of the Python, which stays the reference (`tests/test_belief_fast.py`
//! holds the two against each other, game by game). The data (species, moves,
//! the type chart, the vocabulary) comes from Python once (`VgcBeliefTables`,
//! built by `vgcbot.belief.fast_tables` from poke-env's data), so both
//! versions compute from the same numbers.
//!
//! Built into pikapro's Python module by `scripts/build_pikapro.sh` (this
//! file goes in `crates/pikapro-py/src/`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[cfg(feature = "python")]
use numpy::{PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
#[cfg(feature = "python")]
use pikapro::SideId;
#[cfg(feature = "python")]
use pikapro_protocol::Perspective;
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;

#[cfg(feature = "python")]
use crate::python::PyBattle;
use crate::vgcbot_net::File;
use crate::vgcbot_obs::Obs;

const N_PTS: usize = 99; // points x nature effect
/// Then no points and an IV of 0, 2 ... 28, per nature effect: Scarlet/Violet only (`Tables::ivs`).
const N_OPT: usize = N_PTS + 3 * 15;

fn points(o: usize) -> i64 {
    if o < N_PTS { (o / 3) as i64 } else { 0 }
}
const MID: usize = 3 * 16 + 1;
const MAX_POINTS: i64 = 66;
const STRIKES: i8 = 2;
const EFFECT: [f64; 3] = [0.9, 1.0, 1.1];
const N_TOKENS: usize = 12;
const N_MOVES: usize = 4;
pub(crate) const EST_F: usize = 20;
pub(crate) const DMG_F: usize = 19;
const DMG_MEGA: usize = 7; // the user in its Mega form
const DMG_VS_MEGA: usize = 13; // the target in its Mega form
const SLEEP_CAP: i64 = 3;
const TOXIC_CAP: i64 = 8;

type Mask = [[bool; N_OPT]; 6];
type Stats = [f64; 6];
type OptStats = [[f64; N_OPT]; 6];

// ------------------------------------------------------------ types
// vgcbot.encoder.TYPES' order (the observation's type columns).
const TYPE_NAMES: [&str; 20] = [
    "BUG", "DARK", "DRAGON", "ELECTRIC", "FAIRY", "FIGHTING", "FIRE", "FLYING", "GHOST", "GRASS", "GROUND", "ICE",
    "NORMAL", "POISON", "PSYCHIC", "ROCK", "STEEL", "WATER", "THREE_QUESTION_MARKS", "STELLAR",
];
const N_TYPES: usize = 20;
const BUG: u8 = 0;
const DRAGON: u8 = 2;
const ELECTRIC: u8 = 3;
const FAIRY: u8 = 4;
const FIGHTING: u8 = 5;
const FIRE: u8 = 6;
const FLYING: u8 = 7;
const GHOST: u8 = 8;
const GRASS: u8 = 9;
const GROUND: u8 = 10;
const ICE: u8 = 11;
const NORMAL: u8 = 12;
const PSYCHIC: u8 = 14;
const ROCK: u8 = 15;
const STEEL: u8 = 16;
const WATER: u8 = 17;
const NO_TYPE: u8 = 255;

fn type_of(name: &str) -> u8 {
    let up = name.to_uppercase();
    TYPE_NAMES.iter().position(|t| *t == up).map_or(NO_TYPE, |i| i as u8)
}

fn to_id(s: &str) -> String {
    s.chars().flat_map(char::to_lowercase).filter(|c| c.is_alphanumeric()).collect()
}

fn type_item(item: &str) -> Option<u8> {
    Some(match item {
        "charcoal" | "flameplate" => FIRE,
        "mysticwater" | "splashplate" | "seaincense" | "waveincense" => WATER,
        "miracleseed" | "meadowplate" | "roseincense" => GRASS,
        "magnet" | "zapplate" => ELECTRIC,
        "nevermeltice" | "icicleplate" => ICE,
        "blackbelt" | "fistplate" => FIGHTING,
        "poisonbarb" | "toxicplate" => 13,
        "softsand" | "earthplate" => GROUND,
        "sharpbeak" | "skyplate" => FLYING,
        "twistedspoon" | "mindplate" | "oddincense" => PSYCHIC,
        "silverpowder" | "insectplate" => BUG,
        "hardstone" | "stoneplate" | "rockincense" => ROCK,
        "spelltag" | "spookyplate" => GHOST,
        "dragonfang" | "dracoplate" => DRAGON,
        "blackglasses" | "dreadplate" => 1,
        "metalcoat" | "ironplate" => STEEL,
        "silkscarf" => NORMAL,
        "fairyfeather" | "pixieplate" => FAIRY,
        _ => return None,
    })
}

fn resist_berry(item: &str) -> Option<u8> {
    Some(match item {
        "occaberry" => FIRE,
        "passhoberry" => WATER,
        "wacanberry" => ELECTRIC,
        "rindoberry" => GRASS,
        "yacheberry" => ICE,
        "chopleberry" => FIGHTING,
        "kebiaberry" => 13,
        "shucaberry" => GROUND,
        "cobaberry" => FLYING,
        "payapaberry" => PSYCHIC,
        "tangaberry" => BUG,
        "chartiberry" => ROCK,
        "kasibberry" => GHOST,
        "habanberry" => DRAGON,
        "colburberry" => 1,
        "babiriberry" => STEEL,
        "roseliberry" => FAIRY,
        "chilanberry" => NORMAL,
        _ => return None,
    })
}

fn ate_type(ability: &str) -> Option<u8> {
    Some(match ability {
        "pixilate" => FAIRY,
        "aerilate" => FLYING,
        "refrigerate" => ICE,
        "galvanize" => ELECTRIC,
        _ => return None,
    })
}

fn absorb_type(ability: &str) -> Option<u8> {
    Some(match ability {
        "flashfire" | "wellbakedbody" => FIRE,
        "waterabsorb" | "stormdrain" | "dryskin" => WATER,
        "voltabsorb" | "lightningrod" | "motordrive" => ELECTRIC,
        "sapsipper" => GRASS,
        "levitate" | "eartheater" => GROUND,
        _ => return None,
    })
}

fn weather_type(w: &str) -> Option<u8> {
    Some(match w {
        "sunnyday" => FIRE,
        "raindance" => WATER,
        "sandstorm" => ROCK,
        "snowscape" | "snow" => ICE,
        _ => return None,
    })
}

fn terrain_type(t: &str) -> Option<u8> {
    Some(match t {
        "electricterrain" => ELECTRIC,
        "grassyterrain" => GRASS,
        "psychicterrain" => PSYCHIC,
        "mistyterrain" => FAIRY,
        _ => return None,
    })
}

const MOLD_BREAKERS: [&str; 4] = ["moldbreaker", "teravolt", "turboblaze", "myceliummight"];

const UNMODELED_MOVES: &[&str] = &[
    "ragefist", "lastrespects", "boltbeak", "fishiousrend", "payback", "avalanche", "revenge", "assurance",
    "storedpower", "powertrip", "electroball", "gyroball", "hardpress", "crushgrip", "wringout", "temperflare",
    "lashout", "beatup", "punishment", "reversal", "flail", "present", "retaliate", "round", "echoedvoice",
    "furycutter", "rollout", "iceball", "stompingtantrum", "venoshock", "brine", "collisioncourse",
    "electrodrift", "expandingforce", "risingvoltage", "mistyexplosion", "solarbeam", "solarblade",
    "tripleaxel", "triplekick", "barbbarrage", "smellingsalts", "wakeupslap", "terablast", "pursuit",
    "futuresight", "doomdesire", "spitup", "naturalgift", "trumpcard", "fling", "ficklebeam", "psyblade",
    "grassyglide", "poltergeist", "uproar", "ragingbull", "dragondarts", "bittermalice", "infernalparade",
    "terastarstorm", "photongeyser", "shellsidearm",
];
const SELF_UNMODELED: &[&str] = &[
    "protosynthesis", "quarkdrive", "supremeoverlord", "stakeout", "analytic", "rivalry", "neuroforce",
    "flareboost", "toxicboost", "parentalbond", "skilllink", "normalize", "slowstart", "defeatist", "costar",
    "electromorphosis", "windpower", "battlebond", "commander",
];
const FIELD_UNMODELED: &[&str] = &[
    "swordofruin", "beadsofruin", "tabletsofruin", "vesselofruin", "battery", "powerspot", "friendguard",
    "flowergift", "fairyaura", "darkaura", "aurabreak",
];
const SPEED_UNMODELED: &[&str] =
    &["protosynthesis", "quarkdrive", "surgesurfer", "slowstart", "quickfeet", "stall", "costar"];

// move flags
const F_CONTACT: u32 = 1;
const F_SOUND: u32 = 2;
const F_BITE: u32 = 4;
const F_PUNCH: u32 = 8;
const F_PULSE: u32 = 16;
const F_SLICING: u32 = 32;
const F_WIND: u32 = 64;
const F_BULLET: u32 = 128;
// move bits
const B_SECONDARY: u32 = 1;
const B_RECOIL: u32 = 2;
const B_OVERRIDE_DEF: u32 = 4;
const B_SPREAD: u32 = 8;
const B_HEAL: u32 = 16;

const PHYSICAL: u8 = 0;
const STATUS: u8 = 2;
const FIXED_LEVEL: i64 = -2;

// ------------------------------------------------------------ the tables
#[derive(Debug, Clone, Default)]
struct Species {
    base: Option<[i64; 6]>,
    types: Vec<u8>,
    weight: f64,
    evos: bool,
    base_id: String,
}

#[derive(Debug, Clone)]
struct MoveData {
    cat: u8,
    ty: u8,
    bp: f64,
    flags: u32,
    fixed: i64,
    priority: i64,
    hits: f64,
    bits: u32,
}

#[derive(Debug)]
struct Tables {
    species: HashMap<String, Species>,
    moves: HashMap<String, MoveData>,
    eff: [[f64; N_TYPES]; N_TYPES], // [attack][defend]
    vocab_species: Vec<String>,
    vocab_items: Vec<String>,
    vocab_abilities: Vec<String>,
    vocab_moves: Vec<String>,
    status_off: usize,
    boost_off: usize,
    types_off: usize,
    stats_off: usize,
    stats_known: usize,
    f_off: usize,
    own_side: usize,
    opp_side: usize,
    weather_names: Vec<String>, // per index of the weather argmax ("" for 0)
    field_terrain: Vec<String>, // per FIELDS index: its terrain id or ""
    side_screen: Vec<String>,   // per SIDE_CONDITIONS index: reflect / lightscreen / auroraveil or ""
    statuses: Vec<String>,      // STATUSES, lower case
    boost_keys: Vec<usize>,     // per BOOST_KEYS: our boost index
    megas: HashMap<(String, String), (String, String)>, // (species, stone) -> (Mega form, its ability)
    ivs: bool,                  // the game has IVs: any stat may have less than 31
    mega_used: usize,           // field_x: our side's flag, then theirs
    accuracy: HashMap<String, f64>, // moves that can miss: their chance to hit
}

impl Tables {
    fn sp(&self, id: &str) -> Option<&Species> {
        self.species.get(id)
    }

    fn base_of(&self, id: &str) -> String {
        self.sp(id).map_or_else(|| id.to_string(), |s| s.base_id.clone())
    }

    fn types_of(&self, id: &str) -> Vec<u8> {
        self.sp(id).map(|s| s.types.clone()).unwrap_or_default()
    }

    fn weight(&self, id: &str) -> f64 {
        self.sp(id).map_or(50.0, |s| s.weight)
    }

    fn eff1(&self, m: u8, d: u8) -> f64 {
        if (m as usize) < N_TYPES && (d as usize) < N_TYPES { self.eff[m as usize][d as usize] } else { 1.0 }
    }

    fn effectiveness(&self, m: u8, types: &[u8], skip: Option<u8>) -> f64 {
        let mut e = 1.0;
        for &t in types {
            if Some(t) != skip {
                e *= self.eff1(m, t);
            }
        }
        e
    }

    /// vgcbot.belief.option_stats: [6][N_OPT] the stat each option gives.
    fn option_stats(&self, id: &str, level: i64) -> OptStats {
        let base = self.sp(id).and_then(|s| s.base).unwrap_or([80; 6]);
        let mut out = [[0.0; N_OPT]; 6];
        for (i, row) in out.iter_mut().enumerate() {
            let b = base[i];
            for (o, v) in row.iter_mut().enumerate() {
                let sp = points(o);
                let iv = if o < N_PTS { 31 } else { 2 * ((o - N_PTS) / 3) as i64 };
                let core = (2 * b + iv + if sp > 0 { 2 * sp - 1 } else { 0 }) * level / 100;
                *v = if i == 0 { (core + level + 10) as f64 } else { ((core + 5) as f64 * EFFECT[o % 3]).floor() };
            }
        }
        out
    }
}

#[cfg(feature = "python")]
macro_rules! get {
    ($d:expr, $k:expr) => {
        $d.get_item($k)?.ok_or_else(|| PyValueError::new_err(format!("belief tables: no {}", $k)))?.extract()?
    };
}

/// Python's tables for the belief (`vgcbot.belief.fast_tables`).
#[derive(Debug)]
#[cfg_attr(feature = "python", pyclass(module = "pikapro._pikapro", name = "VgcBeliefTables", frozen))]
pub struct VgcBeliefTables {
    inner: Arc<Tables>,
}

#[cfg(feature = "python")]
#[pymethods]
impl VgcBeliefTables {
    #[new]
    fn new(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        let species_rows: Vec<(String, Option<Vec<i64>>, Vec<String>, f64, bool, String)> = get!(d, "species");
        let mut species = HashMap::with_capacity(species_rows.len());
        for (id, base, types, weight, evos, base_id) in species_rows {
            let base = match base {
                Some(b) if b.len() == 6 => Some([b[0], b[1], b[2], b[3], b[4], b[5]]),
                Some(_) => return Err(PyValueError::new_err(format!("{id}: base stats"))),
                None => None,
            };
            let types = types.iter().map(|t| type_of(t)).collect();
            species.insert(id, Species { base, types, weight, evos, base_id });
        }
        let move_rows: Vec<(String, u8, String, f64, u32, i64, i64, f64, u32)> = get!(d, "moves");
        let mut moves = HashMap::with_capacity(move_rows.len());
        for (id, cat, ty, bp, flags, fixed, priority, hits, bits) in move_rows {
            moves.insert(id, MoveData { cat, ty: type_of(&ty), bp, flags, fixed, priority, hits, bits });
        }
        let chart: Vec<Vec<f64>> = get!(d, "chart");
        if chart.len() != N_TYPES || chart.iter().any(|r| r.len() != N_TYPES) {
            return Err(PyValueError::new_err("belief tables: chart must be 20 x 20"));
        }
        let mut eff = [[1.0; N_TYPES]; N_TYPES];
        for a in 0..N_TYPES {
            for b in 0..N_TYPES {
                eff[a][b] = chart[a][b];
            }
        }
        let type_names: Vec<String> = get!(d, "type_names");
        if type_names.iter().map(String::as_str).ne(TYPE_NAMES.iter().copied()) {
            return Err(PyValueError::new_err("belief tables: the observation's types are not in the expected order"));
        }
        let boost_names: Vec<String> = get!(d, "boost_keys");
        let boost_keys = boost_names.iter().map(|k| boost_index(k).unwrap_or(7)).collect();
        Ok(VgcBeliefTables {
            inner: Arc::new(Tables {
                species,
                moves,
                eff,
                vocab_species: get!(d, "vocab_species"),
                vocab_items: get!(d, "vocab_items"),
                vocab_abilities: get!(d, "vocab_abilities"),
                vocab_moves: get!(d, "vocab_moves"),
                status_off: get!(d, "status_off"),
                boost_off: get!(d, "boost_off"),
                types_off: get!(d, "types_off"),
                stats_off: get!(d, "stats_off"),
                stats_known: get!(d, "stats_known"),
                f_off: get!(d, "f_off"),
                own_side: get!(d, "own_side"),
                opp_side: get!(d, "opp_side"),
                weather_names: get!(d, "weather_names"),
                field_terrain: get!(d, "field_terrain"),
                side_screen: get!(d, "side_screen"),
                statuses: get!(d, "statuses"),
                boost_keys,
                megas: {
                    let rows: Vec<(String, String, String, String)> = get!(d, "megas");
                    rows.into_iter().map(|(s, i, f, a)| ((s, i), (f, a))).collect()
                },
                ivs: get!(d, "ivs"),
                mega_used: get!(d, "mega_used"),
                accuracy: match d.get_item("accuracy")? {
                    Some(rows) => rows.extract::<Vec<(String, f64)>>()?.into_iter().collect(),
                    None => HashMap::new(),
                },
            }),
        })
    }
}

impl VgcBeliefTables {
    /// The same tables from a file (vgcbot_net), named as in Python's dict; rows are lines, their cells split by tabs.
    pub(crate) fn from_file(f: &File<'_>) -> Result<VgcBeliefTables, String> {
        fn n<T: std::str::FromStr>(x: &str) -> Result<T, String> {
            x.parse().map_err(|_| format!("belief tables: not a number: {x}"))
        }
        let rows = |k: &str, cells: usize| -> Result<Vec<Vec<String>>, String> {
            let v: Vec<Vec<String>> = f.lines(k)?.iter().map(|l| l.split('\t').map(String::from).collect()).collect();
            if v.iter().any(|r| r.len() != cells) { Err(format!("belief tables: {k}")) } else { Ok(v) }
        };
        let mut species = HashMap::new();
        for r in rows("species", 6)? {
            let base = r[1].split(',').filter(|x| !x.is_empty()).map(n).collect::<Result<Vec<i64>, _>>()?;
            let types = r[2].split(',').filter(|x| !x.is_empty()).map(type_of).collect();
            species.insert(r[0].clone(), Species { base: base.try_into().ok(), types, weight: n(&r[3])?, evos: r[4] == "1", base_id: r[5].clone() });
        }
        let mut moves = HashMap::new();
        for r in rows("moves", 9)? {
            let m = MoveData {
                cat: n(&r[1])?,
                ty: type_of(&r[2]),
                bp: n(&r[3])?,
                flags: n(&r[4])?,
                fixed: n(&r[5])?,
                priority: n(&r[6])?,
                hits: n(&r[7])?,
                bits: n(&r[8])?,
            };
            moves.insert(r[0].clone(), m);
        }
        let chart = f.floats("chart")?;
        if chart.len() != N_TYPES * N_TYPES || f.lines("type_names")?.iter().map(String::as_str).ne(TYPE_NAMES.iter().copied()) {
            return Err("belief tables: the types are not in the expected order".into());
        }
        let one = |k: &str| f.ints(k).map(|v| v[0] as usize);
        Ok(VgcBeliefTables {
            inner: Arc::new(Tables {
                species,
                moves,
                eff: std::array::from_fn(|a| std::array::from_fn(|b| f64::from(chart[a * N_TYPES + b]))),
                vocab_species: f.lines("vocab_species")?,
                vocab_items: f.lines("vocab_items")?,
                vocab_abilities: f.lines("vocab_abilities")?,
                vocab_moves: f.lines("vocab_moves")?,
                status_off: one("status_off")?,
                boost_off: one("boost_off")?,
                types_off: one("types_off")?,
                stats_off: one("stats_off")?,
                stats_known: one("stats_known")?,
                f_off: one("f_off")?,
                own_side: one("own_side")?,
                opp_side: one("opp_side")?,
                weather_names: f.lines("weather_names")?,
                field_terrain: f.lines("field_terrain")?,
                side_screen: f.lines("side_screen")?,
                statuses: f.lines("statuses")?,
                boost_keys: f.lines("boost_keys")?.iter().map(|k| boost_index(k).unwrap_or(7)).collect(),
                megas: rows("megas", 4)?.into_iter().map(|r| ((r[0].clone(), r[1].clone()), (r[2].clone(), r[3].clone()))).collect(),
                ivs: one("ivs")? != 0,
                mega_used: one("mega_used")?,
                accuracy: rows("accuracy", 2)?.into_iter().map(|r| Ok((r[0].clone(), n(&r[1])?))).collect::<Result<_, String>>()?,
            }),
        })
    }

    /// A new belief of player 1 or 2.
    pub(crate) fn tracker(&self, me: u8) -> Tracker {
        Tracker::new(self.inner.clone(), me)
    }

    /// vgcbot.punish._damaging: a move (by the network's number) that hurts whom it is aimed at.
    pub(crate) fn damaging(&self, mv: i64) -> bool {
        let name = vocab(&self.inner.vocab_moves, mv);
        !name.is_empty() && name != "pollenpuff" && self.inner.moves.get(name).is_none_or(|m| m.cat != 2)
    }
}

/// atk, def, spa, spd, spe, accuracy, evasion.
fn boost_index(k: &str) -> Option<usize> {
    Some(match k {
        "atk" => 0,
        "def" => 1,
        "spa" => 2,
        "spd" => 3,
        "spe" => 4,
        "accuracy" => 5,
        "evasion" => 6,
        _ => return None,
    })
}

// ------------------------------------------------------------ the calculator
#[derive(Debug, Clone)]
struct Fighter {
    species: String,
    types: Vec<u8>,
    stats: Vec<Stats>,
    level: f64,
    item: String,
    ability: String,
    boosts: [i64; 7],
    status: String,
    hp_frac: f64,
    /// The type it has Terastallized to (then `types` is that type; STELLAR keeps its own), or NO_TERA.
    tera: u8,
}

const NO_TERA: u8 = 255;

/// The type of an Ogerpon mask (vgcbot.damage.OGERPON_MASKS).
fn ogerpon_mask(item: &str) -> Option<u8> {
    Some(match item {
        "wellspringmask" => WATER,
        "hearthflamemask" => FIRE,
        "cornerstonemask" => ROCK,
        _ => return None,
    })
}

impl Fighter {
    fn grounded(&self) -> bool {
        !self.types.contains(&FLYING) && self.ability != "levitate" && self.item != "airballoon"
    }
}

#[derive(Debug, Clone, Default)]
struct Field {
    weather: String,
    terrain: String,
    reflect: bool,
    lightscreen: bool,
    auroraveil: bool,
    spread: bool,
}

/// [ha][hd][16] damage and the defender's max HP per line.
struct Dmg {
    ha: usize,
    hd: usize,
    d: Vec<f64>,
    dhp: Vec<f64>,
}

impl Dmg {
    fn fill(ha: usize, hd: usize, dhp: Vec<f64>, f: impl Fn(usize, usize) -> f64) -> Dmg {
        let mut d = Vec::with_capacity(ha * hd * 16);
        for i in 0..ha {
            for j in 0..hd {
                let v = f(i, j);
                d.extend(std::iter::repeat_n(v, 16));
            }
        }
        Dmg { ha, hd, d, dhp }
    }

    fn at(&self, i: usize, j: usize) -> &[f64] {
        let k = (i * self.hd + j) * 16;
        &self.d[k..k + 16]
    }
}

/// `floor` of a number that is not negative, as one instruction (the build targets every
/// x86-64 processor, where f64::floor is a call).
trait Down {
    fn down(self) -> f64;
}

impl Down for f64 {
    #[inline(always)]
    fn down(self) -> f64 {
        debug_assert!(self >= 0.0);
        self as i64 as f64
    }
}

fn boost(stat: f64, stage: i64) -> f64 {
    let s = stage.clamp(-6, 6);
    if s >= 0 { (stat * (2 + s) as f64 / 2.0).down() } else { (stat * 2.0 / (2 - s) as f64).down() }
}

fn modf(x: f64, m: i64) -> f64 {
    ((x * m as f64 + 2047.0) / 4096.0).down()
}

fn weight_power(mv: &str, target: f64, user: f64) -> f64 {
    if mv == "lowkick" || mv == "grassknot" {
        let w = target;
        return if w < 10.0 {
            20.0
        } else if w < 25.0 {
            40.0
        } else if w < 50.0 {
            60.0
        } else if w < 100.0 {
            80.0
        } else if w < 200.0 {
            100.0
        } else {
            120.0
        };
    }
    let r = user / target.max(0.1);
    if r >= 5.0 {
        120.0
    } else if r >= 4.0 {
        100.0
    } else if r >= 3.0 {
        80.0
    } else if r >= 2.0 {
        60.0
    } else {
        40.0
    }
}

/// vgcbot.damage.damage: one hit of `mv` from att to dfn, per (att line, dfn line, roll).
fn damage(t: &Tables, att: &Fighter, dfn: &Fighter, mv: &str, fld: &Field, crit: bool) -> Option<Dmg> {
    let e = t.moves.get(mv)?;
    if e.cat == STATUS {
        return None;
    }
    let (ha, hd) = (att.stats.len(), dfn.stats.len());
    let dhp: Vec<f64> = dfn.stats.iter().map(|s| s[0]).collect();
    let ab = att.ability.as_str();
    let mold = MOLD_BREAKERS.contains(&ab);
    let d_ab: &str = if mold { "" } else { dfn.ability.as_str() };

    if e.fixed == FIXED_LEVEL {
        return Some(Dmg::fill(ha, hd, dhp, |_, _| att.level));
    }
    if matches!(mv, "superfang" | "ruination" | "naturesmadness") {
        let frac = dfn.hp_frac;
        let hp = dhp.clone();
        return Some(Dmg::fill(ha, hd, dhp, |_, j| (hp[j] * frac / 2.0).down().max(1.0)));
    }
    if e.fixed >= 0 {
        return Some(Dmg::fill(ha, hd, dhp, |_, _| e.fixed as f64));
    }

    // type
    let flags = e.flags;
    let mut mtype = e.ty;
    let mut bp = e.bp;
    let mut ate = false;
    let mut physical = e.cat == PHYSICAL;
    let tera = if att.tera == type_of("STELLAR") { NO_TERA } else { att.tera };
    if mv == "weatherball"
        && let Some(ty) = weather_type(&fld.weather)
    {
        mtype = ty;
        bp = 100.0;
    } else if mv == "terrainpulse"
        && let Some(ty) = terrain_type(&fld.terrain)
        && att.grounded()
    {
        mtype = ty;
        bp = 100.0;
    } else if mv == "terablast" && tera != NO_TERA {
        mtype = tera;
        let mid = &att.stats[ha / 2];
        if boost(mid[1], att.boosts[0]) > boost(mid[3], att.boosts[2]) {
            physical = true;
        }
    } else if mv == "ivycudgel"
        && let Some(ty) = ogerpon_mask(&att.item)
    {
        mtype = ty;
    } else if mtype == NORMAL
        && let Some(ty) = ate_type(ab)
    {
        mtype = ty;
        ate = true;
    } else if flags & F_SOUND != 0 && ab == "liquidvoice" {
        mtype = WATER;
    }

    // immunities
    let mut eff = t.effectiveness(mtype, &dfn.types, None);
    if (ab == "scrappy" || ab == "mindseye") && dfn.types.contains(&GHOST) && (mtype == NORMAL || mtype == FIGHTING) {
        eff = t.effectiveness(mtype, &dfn.types, Some(GHOST));
    }
    if mtype == GROUND && mv != "thousandarrows" && (dfn.types.contains(&FLYING) || dfn.item == "airballoon") {
        eff = 0.0;
    }
    if absorb_type(d_ab) == Some(mtype) {
        eff = 0.0;
    }
    if (d_ab == "windrider" && flags & F_WIND != 0)
        || (d_ab == "bulletproof" && flags & F_BULLET != 0)
        || (d_ab == "soundproof" && flags & F_SOUND != 0)
    {
        eff = 0.0;
    }
    if eff == 0.0 {
        return Some(Dmg::fill(ha, hd, dhp, |_, _| 0.0));
    }

    // base power
    if matches!(mv, "eruption" | "waterspout" | "dragonenergy") {
        bp = (150.0 * att.hp_frac).down().max(1.0);
    } else if matches!(mv, "lowkick" | "grassknot" | "heavyslam" | "heatcrash") {
        bp = weight_power(mv, t.weight(&dfn.species), t.weight(&att.species));
    } else if mv == "knockoff" && !dfn.item.is_empty() {
        bp *= 1.5;
    } else if mv == "facade" && !att.status.is_empty() {
        bp *= 2.0;
    } else if mv == "hex" && !dfn.status.is_empty() {
        bp *= 2.0;
    } else if mv == "acrobatics" && att.item.is_empty() {
        bp *= 2.0;
    }
    if bp <= 0.0 {
        return None;
    }
    let up = |x: &mut i64, k: i64| *x = *x * k / 4096;
    let has = |f: u32| flags & f != 0;
    let mut bpm: i64 = 4096;
    if ab == "technician" && bp <= 60.0 {
        up(&mut bpm, 6144);
    }
    if ate {
        up(&mut bpm, 4915);
    }
    if ab == "toughclaws" && has(F_CONTACT) {
        up(&mut bpm, 5325);
    }
    if ab == "sheerforce" && e.bits & B_SECONDARY != 0 {
        up(&mut bpm, 5325);
    }
    if ab == "strongjaw" && has(F_BITE) {
        up(&mut bpm, 6144);
    }
    if ab == "ironfist" && has(F_PUNCH) {
        up(&mut bpm, 4915);
    }
    if ab == "megalauncher" && has(F_PULSE) {
        up(&mut bpm, 6144);
    }
    if ab == "sharpness" && has(F_SLICING) {
        up(&mut bpm, 6144);
    }
    if ab == "punkrock" && has(F_SOUND) {
        up(&mut bpm, 5325);
    }
    if ab == "reckless" && e.bits & B_RECOIL != 0 {
        up(&mut bpm, 4915);
    }
    if ab == "sandforce" && fld.weather == "sandstorm" && matches!(mtype, ROCK | GROUND | STEEL) {
        up(&mut bpm, 5325);
    }
    if type_item(&att.item) == Some(mtype)
        || (ogerpon_mask(&att.item).is_some() && att.species.starts_with("ogerpon"))
    {
        up(&mut bpm, 4915);
    }
    if att.item == "muscleband" && physical {
        up(&mut bpm, 4505);
    }
    if att.item == "wiseglasses" && e.cat == 1 {
        up(&mut bpm, 4505);
    }
    if att.item == "punchingglove" && has(F_PUNCH) {
        up(&mut bpm, 4506);
    }
    if att.grounded() && terrain_type(&fld.terrain) == Some(mtype) && mtype != FAIRY {
        up(&mut bpm, 5325);
    }
    if fld.terrain == "mistyterrain" && mtype == DRAGON && dfn.grounded() {
        up(&mut bpm, 2048);
    }
    if fld.terrain == "grassyterrain" && matches!(mv, "earthquake" | "bulldoze" | "magnitude") && dfn.grounded() {
        up(&mut bpm, 2048);
    }
    let mut bp = ((bp * bpm as f64 + 2047.0) / 4096.0).down().max(1.0);
    if tera == mtype && bp < 60.0 && e.hits == 1.0 && e.priority <= 0 {
        bp = 60.0;
    }

    // attack and defense
    let (a_key, a_from_dfn) = if mv == "bodypress" {
        (2usize, false)
    } else if mv == "foulplay" {
        (1usize, true)
    } else {
        (if physical { 1 } else { 3 }, false)
    };
    let d_key = if physical || e.bits & B_OVERRIDE_DEF != 0 { 2usize } else { 4usize };
    let a_boost_src = if a_from_dfn { dfn } else { att };
    let mut a_stage = if d_ab == "unaware" { 0 } else { a_boost_src.boosts[a_key - 1] };
    let mut d_stage = if ab == "unaware" { 0 } else { dfn.boosts[d_key - 1] };
    if crit {
        a_stage = a_stage.max(0);
        d_stage = d_stage.min(0);
    }
    let mut am: i64 = 4096;
    if (ab == "hugepower" || ab == "purepower") && a_key == 1 && !a_from_dfn {
        am *= 2;
    }
    if ab == "hustle" && physical {
        up(&mut am, 6144);
    }
    if ab == "guts" && !att.status.is_empty() && physical {
        up(&mut am, 6144);
    }
    if ab == "gorillatactics" && physical {
        up(&mut am, 6144);
    }
    if ab == "solarpower" && !physical && fld.weather == "sunnyday" {
        up(&mut am, 6144);
    }
    if ab == "orichalcumpulse" && physical && fld.weather == "sunnyday" {
        up(&mut am, 5461);
    }
    if ab == "hadronengine" && !physical && fld.terrain == "electricterrain" {
        up(&mut am, 5461);
    }
    if ab == "waterbubble" && mtype == WATER {
        am *= 2;
    }
    if ab == "dragonsmaw" && mtype == DRAGON {
        up(&mut am, 6144);
    }
    if ab == "transistor" && mtype == ELECTRIC {
        up(&mut am, 5325);
    }
    if (ab == "steelworker" || ab == "steelyspirit") && mtype == STEEL {
        up(&mut am, 6144);
    }
    if ab == "rockypayload" && mtype == ROCK {
        up(&mut am, 6144);
    }
    let pinch = match ab {
        "blaze" => Some(FIRE),
        "torrent" => Some(WATER),
        "overgrow" => Some(GRASS),
        "swarm" => Some(BUG),
        _ => None,
    };
    if pinch.is_some() && att.hp_frac <= 1.0 / 3.0 && pinch == Some(mtype) {
        up(&mut am, 6144);
    }
    if d_ab == "thickfat" && (mtype == FIRE || mtype == ICE) {
        up(&mut am, 2048);
    }
    if d_ab == "heatproof" && mtype == FIRE {
        up(&mut am, 2048);
    }
    if d_ab == "waterbubble" && mtype == FIRE {
        up(&mut am, 2048);
    }
    if d_ab == "purifyingsalt" && mtype == GHOST {
        up(&mut am, 2048);
    }
    if att.item == "choiceband" && physical {
        up(&mut am, 6144);
    }
    if att.item == "choicespecs" && !physical {
        up(&mut am, 6144);
    }
    let mut dm: i64 = 4096;
    if dfn.item == "assaultvest" && d_key == 4 {
        up(&mut dm, 6144);
    }
    if dfn.item == "eviolite" && t.sp(&dfn.species).is_some_and(|s| s.evos) {
        up(&mut dm, 6144);
    }
    if d_ab == "furcoat" && d_key == 2 {
        dm *= 2;
    }
    if d_ab == "marvelscale" && !dfn.status.is_empty() && d_key == 2 {
        up(&mut dm, 6144);
    }
    if fld.weather == "sandstorm" && dfn.types.contains(&ROCK) && d_key == 4 {
        up(&mut dm, 6144);
    }
    if (fld.weather == "snowscape" || fld.weather == "snow") && dfn.types.contains(&ICE) && d_key == 2 {
        up(&mut dm, 6144);
    }

    // final modifiers
    let screen = fld.auroraveil || if physical { fld.reflect } else { fld.lightscreen };
    let mut fm: i64 = 4096;
    if screen && !crit && ab != "infiltrator" {
        up(&mut fm, 2732);
    }
    if (d_ab == "multiscale" || d_ab == "shadowshield") && dfn.hp_frac >= 1.0 {
        up(&mut fm, 2048);
    }
    if d_ab == "fluffy" && has(F_CONTACT) && mtype != FIRE {
        up(&mut fm, 2048);
    }
    if d_ab == "fluffy" && mtype == FIRE {
        fm *= 2;
    }
    if d_ab == "icescales" && !physical {
        up(&mut fm, 2048);
    }
    if d_ab == "punkrock" && has(F_SOUND) {
        up(&mut fm, 2048);
    }
    if matches!(d_ab, "filter" | "solidrock" | "prismarmor") && eff > 1.0 {
        up(&mut fm, 3072);
    }
    if ab == "tintedlens" && eff < 1.0 {
        fm *= 2;
    }
    if att.item == "expertbelt" && eff > 1.0 {
        up(&mut fm, 4915);
    }
    if att.item == "lifeorb" {
        up(&mut fm, 5324);
    }
    if resist_berry(&dfn.item) == Some(mtype) && (eff > 1.0 || mtype == NORMAL) {
        up(&mut fm, 2048);
    }

    let lvl = (2.0 * att.level / 5.0 + 2.0).down();
    let adapt = ab == "adaptability";
    let stab: i64 = if tera == NO_TERA {
        if !att.types.contains(&mtype) { 4096 } else if adapt { 8192 } else { 6144 }
    } else {
        let own = t.types_of(&att.species).contains(&mtype);
        match (mtype == tera, own) {
            (true, true) => if adapt { 9216 } else { 8192 },
            (true, false) => if adapt { 8192 } else { 6144 },
            (false, true) => 6144,
            (false, false) => 4096,
        }
    };
    let burn = att.status == "brn" && physical && ab != "guts" && mv != "facade";
    let mut d = Vec::with_capacity(ha * hd * 16);
    for ia in 0..ha {
        for id in 0..hd {
            let raw = if a_from_dfn { dfn.stats[id][a_key] } else { att.stats[ia][a_key] };
            let atk = modf(boost(raw, a_stage), am).max(1.0);
            let dfs = modf(boost(dfn.stats[id][d_key], d_stage), dm).max(1.0);
            let mut base = ((lvl * bp * atk / dfs).down() / 50.0).down() + 2.0;
            if fld.spread && e.bits & B_SPREAD != 0 {
                base = modf(base, 3072);
            }
            if fld.weather == "sunnyday" && (mtype == FIRE || mtype == WATER) {
                base = modf(base, if mtype == FIRE { 6144 } else { 2048 });
            }
            if fld.weather == "raindance" && (mtype == FIRE || mtype == WATER) {
                base = modf(base, if mtype == WATER { 6144 } else { 2048 });
            }
            if crit {
                base = (base * if ab == "sniper" { 2.25 } else { 1.5 }).down();
            }
            for r in 85..=100 {
                let mut x = (base * r as f64 / 100.0).down();
                if stab != 4096 {
                    x = modf(x, stab);
                }
                x = (x * eff).down();
                if burn {
                    x = modf(x, 2048);
                }
                d.push(modf(x, fm).max(1.0));
            }
        }
    }
    Some(Dmg { ha, hd, d, dhp })
}

// ------------------------------------------------------------ what is still possible
fn all_possible(ivs: bool) -> Mask {
    let mut a = [[true; N_OPT]; 6];
    for o in 0..N_OPT {
        a[0][o] = o % 3 == 1;
    }
    if !ivs {
        for row in &mut a {
            row[N_PTS..].fill(false);
        }
    }
    a
}

/// Every nature as the effect it gives stats 1-5 (0: x0.9, 1: neutral, 2: x1.1).
fn natures() -> Vec<[usize; 5]> {
    let mut out = vec![[1; 5]];
    for upn in 1..=5 {
        for down in 1..=5 {
            if upn != down {
                out.push(std::array::from_fn(|i| {
                    let c = i + 1;
                    if c == upn {
                        2
                    } else if c == down {
                        0
                    } else {
                        1
                    }
                }));
            }
        }
    }
    out
}

fn count(a: &Mask) -> usize {
    a.iter().map(|r| r.iter().filter(|&&x| x).count()).sum()
}

fn rows_ok(a: &Mask) -> bool {
    a.iter().all(|r| r.iter().any(|&x| x))
}

/// vgcbot.belief.propagate.
fn propagate(a: &Mask, nat: &[[usize; 5]]) -> Option<Mask> {
    let mut a = *a;
    for _ in 0..20 {
        if !rows_ok(&a) {
            return None;
        }
        let before = count(&a);
        let minp: [i64; 6] =
            std::array::from_fn(|c| (0..N_OPT).filter(|&o| a[c][o]).map(points).min().unwrap_or(0));
        let sum: i64 = minp.iter().sum();
        for c in 0..6 {
            let cap = MAX_POINTS - (sum - minp[c]);
            for o in 0..N_OPT {
                if points(o) > cap {
                    a[c][o] = false;
                }
            }
        }
        if !rows_ok(&a) {
            return None;
        }
        let mut has = [[false; 3]; 5];
        for c in 1..6 {
            for o in 0..N_OPT {
                if a[c][o] {
                    has[c - 1][o % 3] = true;
                }
            }
        }
        let mut allowed = [[false; 3]; 5];
        let mut any = false;
        for k in nat {
            if (0..5).all(|c| has[c][k[c]]) {
                any = true;
                for c in 0..5 {
                    allowed[c][k[c]] = true;
                }
            }
        }
        if !any {
            return None;
        }
        for c in 1..6 {
            for o in 0..N_OPT {
                if !allowed[c - 1][o % 3] {
                    a[c][o] = false;
                }
            }
        }
        if count(&a) == before {
            break;
        }
    }
    if rows_ok(&a) { Some(a) } else { None }
}

/// vgcbot.belief.quantile_rows at (0, .25, .5, .75, 1): numpy's round (half to even).
fn quantile_rows(vals: &OptStats, a: &Mask) -> Vec<Stats> {
    let qs = [0.0, 0.25, 0.5, 0.75, 1.0];
    let mut out = vec![[0.0; 6]; qs.len()];
    for c in 0..6 {
        let every: Vec<f64> = (0..N_OPT).filter(|&o| a[c][o]).map(|o| vals[c][o]).collect();
        if every.is_empty() {
            continue;
        }
        let mut v: Vec<f64> = (0..N_PTS).filter(|&o| a[c][o]).map(|o| vals[c][o]).collect();
        if v.is_empty() {
            v.clone_from(&every);
        }
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        for (r, q) in qs.iter().enumerate() {
            let i = ((q * (v.len() - 1) as f64).round_ties_even() as usize).min(v.len() - 1);
            out[r][c] = v[i];
        }
        out[0][c] = every.iter().copied().fold(f64::INFINITY, f64::min);
        out[qs.len() - 1][c] = every.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    }
    out
}

// ------------------------------------------------------------ the tracker
pub(crate) type Key = (u8, String);
/// Which base species a Pokémon of the log is.
pub(crate) type Names = HashMap<Key, String>;

#[derive(Debug, Clone)]
struct Mon {
    species: String,
    item: Option<String>,
    ability: Option<String>,
    hp: f64,
    max_hp: f64,
    status: String,
    boosts: [i64; 7],
    tera: u8, // the type it has Terastallized to, or NO_TERA
}

#[derive(Debug, Clone, Default)]
struct Info {
    item0: Option<String>,
    ability: Option<String>,
    stats: Option<Stats>,
    species: Option<String>,
}

#[derive(Debug, Clone)]
struct Block {
    src: Key,
    mv: String,
    spread: bool,
    crits: HashSet<Key>,
}

#[derive(Debug, Clone)]
struct Order {
    side: u8,
    base: String,
    pr: Option<i64>,
    spe: Vec<f64>,
}

const DAMAGE: usize = 0;
const SPEED: usize = 1;

#[derive(Clone, Debug)]
pub(crate) struct Tracker {
    t: Arc<Tables>,
    nat: Arc<Vec<[usize; 5]>>,
    me: u8,
    foe: u8,
    n: usize,
    alive: HashMap<String, Mask>,
    mons: HashMap<Key, Mon>,
    active: HashMap<String, Key>,
    weather: String,
    terrain: String,
    trick_room: bool,
    side_cond: [HashSet<String>; 3],
    info: HashMap<String, Info>,
    block: Option<Block>,
    order: Vec<Order>,
    skip_turn: bool,
    helped: HashSet<Key>,
    hit: HashSet<(Key, Key)>,
    strikes: HashMap<String, [[i8; N_OPT]; 6]>,
    weaken: HashMap<Key, String>,
    evidence: u32,
    void: u32,
    kinds: [[u32; 2]; 2],
    last_move: HashMap<(u8, String), String>,
    sleep_turns: HashMap<(u8, String), i64>,
    toxic_turns: HashMap<(u8, String), i64>,
}

fn side_num(s: &str) -> u8 {
    match s.as_bytes().get(..2) {
        Some(b"p1") => 1,
        Some(b"p2") => 2,
        _ => 0,
    }
}

/// vgcbot.belief._hp: "45/100 par" -> (45, 100); "0 fnt" -> (0, 100).
fn parse_hp(text: &str) -> Option<(f64, f64)> {
    let s = text.trim();
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    let cur: f64 = s[..digits].parse().ok()?;
    let rest = &s[digits..];
    let mut max = 100.0;
    if let Some(r) = rest.strip_prefix('/') {
        let d2 = r.bytes().take_while(u8::is_ascii_digit).count();
        if d2 > 0 {
            max = r[..d2].parse().ok()?;
        }
    }
    Some((cur, max))
}

fn key_of(ident: &str) -> Key {
    let (side, name) = match ident.find(": ") {
        Some(i) => (&ident[..i], &ident[i + 2..]),
        None => (ident, ""),
    };
    (side_num(side), name.trim().to_string())
}

impl Tracker {
    fn new(t: Arc<Tables>, me: u8) -> Tracker {
        Tracker {
            t,
            nat: Arc::new(natures()),
            me,
            foe: if me == 1 { 2 } else { 1 },
            n: 0,
            alive: HashMap::new(),
            mons: HashMap::new(),
            active: HashMap::new(),
            weather: String::new(),
            terrain: String::new(),
            trick_room: false,
            side_cond: Default::default(),
            info: HashMap::new(),
            block: None,
            order: Vec::new(),
            skip_turn: false,
            helped: HashSet::new(),
            hit: HashSet::new(),
            strikes: HashMap::new(),
            weaken: HashMap::new(),
            evidence: 0,
            void: 0,
            kinds: [[0; 2]; 2],
            last_move: HashMap::new(),
            sleep_turns: HashMap::new(),
            toxic_turns: HashMap::new(),
        }
    }

    fn possible(&self, base: &str) -> Mask {
        self.alive.get(base).copied().unwrap_or_else(|| all_possible(self.t.ivs))
    }

    fn sb(&self, ident: &str) -> Option<(u8, String)> {
        let k = key_of(ident);
        let m = self.mons.get(&k)?;
        Some((k.0, self.t.base_of(&m.species)))
    }

    fn mon_mut(&mut self, ident: &str) -> Option<&mut Mon> {
        self.mons.get_mut(&key_of(ident))
    }

    fn has_mon(&self, ident: &str) -> bool {
        self.mons.contains_key(&key_of(ident))
    }

    pub(crate) fn update<S: AsRef<str>>(&mut self, lines: &[S]) {
        for line in lines.iter().skip(self.n) {
            self.line(line.as_ref());
        }
        self.n = self.n.max(lines.len());
    }

    /// Reads the lines that follow the ones read so far.
    pub(crate) fn extend(&mut self, lines: &[String]) {
        for line in lines {
            self.line(line);
        }
        self.n += lines.len();
    }

    fn line(&mut self, line: &str) {
        let p: Vec<&str> = line.split('|').collect();
        if p.len() < 2 {
            return;
        }
        let t = p[1];
        let at = |i: usize| p.get(i).copied();
        match t {
            "switch" | "drag" | "replace" => {
                let (Some(id), Some(det)) = (at(2), at(3)) else { return };
                let key = key_of(id);
                let species = to_id(det.split(',').next().unwrap_or("").trim());
                let base = self.t.base_of(&species);
                let m = self.mons.entry(key.clone()).or_insert_with(|| Mon {
                    species: species.clone(),
                    item: None,
                    ability: None,
                    hp: 1.0,
                    max_hp: 1.0,
                    status: String::new(),
                    boosts: [0; 7],
                    tera: NO_TERA,
                });
                m.species = species;
                m.tera = det.split(',').find_map(|x| x.trim().strip_prefix("tera:")).map_or(NO_TERA, |x| type_of(&x.to_uppercase()));
                m.boosts = [0; 7];
                if let Some((h, mh)) = at(4).and_then(parse_hp) {
                    m.hp = h;
                    m.max_hp = mh;
                }
                let sb = (key.0, base);
                self.last_move.remove(&sb);
                self.toxic_turns.remove(&sb);
                self.active.insert(id.split(':').next().unwrap_or("").to_string(), key);
                self.block = None;
            }
            "detailschange" | "-formechange" => {
                let (Some(id), Some(det)) = (at(2), at(3)) else { return };
                if let Some(m) = self.mon_mut(id) {
                    m.species = to_id(det.split(',').next().unwrap_or("").trim());
                }
            }
            "-terastallize" => {
                let (Some(id), Some(ty)) = (at(2), at(3)) else { return };
                if let Some(m) = self.mon_mut(id) {
                    m.tera = type_of(&ty.trim().to_uppercase());
                }
            }
            "turn" => {
                self.order.clear();
                self.skip_turn = false;
                self.block = None;
                self.helped.clear();
            }
            "" | "upkeep" => self.block = None,
            "move" => self.on_move(&p, line),
            "-crit" => {
                if let (Some(id), Some(b)) = (at(2), self.block.as_mut()) {
                    b.crits.insert(key_of(id));
                }
            }
            "-damage" => self.on_damage(&p),
            "-heal" | "-sethp" => {
                let (Some(id), Some(h)) = (at(2), at(3)) else { return };
                if let Some(m) = self.mon_mut(id)
                    && let Some((hp, _)) = parse_hp(h)
                {
                    m.hp = hp;
                }
            }
            "faint" => {
                if let Some(m) = at(2).and_then(|id| self.mon_mut(id)) {
                    m.hp = 0.0;
                }
            }
            "-boost" | "-unboost" => {
                let (Some(id), Some(k), Some(n)) = (at(2), at(3), at(4)) else { return };
                let Ok(n) = n.trim().parse::<i64>() else { return };
                let n = if t == "-boost" { n } else { -n };
                if let Some(m) = self.mon_mut(id)
                    && let Some(i) = boost_index(k)
                {
                    m.boosts[i] = (m.boosts[i] + n).clamp(-6, 6);
                }
            }
            "-setboost" => {
                let (Some(id), Some(k), Some(n)) = (at(2), at(3), at(4)) else { return };
                let Ok(n) = n.trim().parse::<i64>() else { return };
                if let Some(m) = self.mon_mut(id)
                    && let Some(i) = boost_index(k)
                {
                    m.boosts[i] = n;
                }
            }
            "-clearboost" => {
                if let Some(m) = at(2).and_then(|id| self.mon_mut(id)) {
                    m.boosts = [0; 7];
                }
            }
            "-clearallboost" => {
                for m in self.mons.values_mut() {
                    m.boosts = [0; 7];
                }
            }
            "-clearnegativeboost" => {
                if let Some(m) = at(2).and_then(|id| self.mon_mut(id)) {
                    for b in m.boosts.iter_mut() {
                        *b = (*b).max(0);
                    }
                }
            }
            "-status" => {
                let Some(id) = at(2) else { return };
                if !self.has_mon(id) {
                    return;
                }
                let Some(st) = at(3) else { return };
                if let Some(m) = self.mon_mut(id) {
                    m.status = st.to_string();
                }
                let sb = self.sb(id).unwrap();
                if st == "slp" {
                    self.sleep_turns.insert(sb, 0);
                } else if st == "tox" {
                    self.toxic_turns.insert(sb, 0);
                }
            }
            "-curestatus" => {
                let Some(id) = at(2) else { return };
                if let Some(m) = self.mon_mut(id) {
                    m.status.clear();
                    let sb = self.sb(id).unwrap();
                    self.sleep_turns.remove(&sb);
                    self.toxic_turns.remove(&sb);
                }
            }
            "-weather" => {
                let Some(w) = at(2) else { return };
                let w = to_id(w);
                self.weather = match w.as_str() {
                    "none" => String::new(),
                    "snow" => "snowscape".to_string(),
                    _ => w,
                };
            }
            "-fieldstart" => {
                let Some(f) = at(2) else { return };
                let f = to_id(&f.replace("move: ", ""));
                if f == "trickroom" {
                    self.trick_room = true;
                } else if f.ends_with("terrain") {
                    self.terrain = f;
                }
            }
            "-fieldend" => {
                let Some(f) = at(2) else { return };
                let f = to_id(&f.replace("move: ", ""));
                if f == "trickroom" {
                    self.trick_room = false;
                } else if f == self.terrain {
                    self.terrain.clear();
                }
            }
            "-sidestart" | "-sideend" => {
                let (Some(s), Some(c)) = (at(2), at(3)) else { return };
                let side = side_num(s) as usize;
                let c = to_id(&c.replace("move: ", ""));
                if t == "-sidestart" {
                    self.side_cond[side].insert(c);
                } else {
                    self.side_cond[side].remove(&c);
                }
            }
            "-enditem" => {
                let Some(id) = at(2) else { return };
                if self.has_mon(id) {
                    if line.contains("[weaken]") {
                        let Some(it) = at(3) else { return };
                        self.weaken.insert(key_of(id), to_id(it));
                    }
                    let white = line.contains("White Herb");
                    let m = self.mon_mut(id).unwrap();
                    m.item = Some(String::new());
                    if white {
                        for b in m.boosts.iter_mut() {
                            *b = (*b).max(0);
                        }
                    }
                }
                if line.contains("Focus Sash") || line.contains("Air Balloon") {
                    self.block = None;
                }
            }
            "-item" => {
                let (Some(id), Some(it)) = (at(2), at(3)) else { return };
                if let Some(m) = self.mon_mut(id) {
                    m.item = Some(to_id(it));
                }
            }
            "-singleturn" => {
                if p.len() > 3 && p[3].contains("Helping Hand") {
                    self.helped.insert(key_of(p[2]));
                }
            }
            "-activate" => {
                if ["Quick Claw", "Quick Draw", "After You", "Quash", "Custap"].iter().any(|x| line.contains(x)) {
                    self.skip_turn = true;
                }
                if ["Substitute", "Sturdy", "Endure", "Disguise", "Ice Face", "Focus Band"]
                    .iter()
                    .any(|x| line.contains(x))
                {
                    self.block = None;
                }
            }
            "-ability" => {
                let (Some(id), Some(a)) = (at(2), at(3)) else { return };
                if let Some(m) = self.mon_mut(id) {
                    m.ability = Some(to_id(a));
                }
            }
            "cant" => {
                if p.len() > 3 && p[3] == "slp" && self.has_mon(p[2]) {
                    let sb = self.sb(p[2]).unwrap();
                    *self.sleep_turns.entry(sb).or_insert(0) += 1;
                }
            }
            _ => {}
        }
    }

    /// The Pokémon at `key` as the calculator sees it now, and its base species.
    fn fighter(&self, key: &Key) -> Option<(Fighter, String)> {
        let m = self.mons.get(key)?;
        let b = self.t.base_of(&m.species);
        let info = self.info.get(&b);
        let item = m.item.clone().unwrap_or_else(|| info.and_then(|i| i.item0.clone()).unwrap_or_default());
        let ability = m.ability.clone().unwrap_or_else(|| info.and_then(|i| i.ability.clone()).unwrap_or_default());
        let types = if m.tera == NO_TERA || m.tera == type_of("STELLAR") { self.t.types_of(&m.species) } else { vec![m.tera] };
        let stats = if key.0 == self.me {
            let mut st = info.and_then(|i| i.stats)?;
            let was = info.and_then(|i| i.species.clone()).unwrap_or_else(|| m.species.clone());
            if was != m.species {
                st = self.reform(st, &was, &m.species);
            }
            vec![st]
        } else {
            let v = self.t.option_stats(&m.species, 50);
            (0..N_OPT).map(|o| std::array::from_fn(|c| v[c][o])).collect()
        };
        let frac = if m.max_hp != 0.0 { m.hp / m.max_hp } else { 1.0 };
        Some((
            Fighter {
                species: m.species.clone(),
                types,
                stats,
                level: 50.0,
                item,
                ability,
                boosts: m.boosts,
                status: m.status.clone(),
                hp_frac: frac,
                tera: m.tera,
            },
            b,
        ))
    }

    fn reform(&self, st: Stats, old: &str, new: &str) -> Stats {
        let ob = self.t.sp(old).and_then(|s| s.base).unwrap_or([0; 6]);
        let nb = self.t.sp(new).and_then(|s| s.base).unwrap_or([0; 6]);
        let mut out = st;
        for i in 1..6 {
            out[i] = (st[i] + (nb[i] - ob[i]) as f64).max(1.0);
        }
        out
    }

    fn on_move(&mut self, p: &[&str], line: &str) {
        self.block = None;
        let from = line.contains("[from]");
        if !from && p.len() >= 4 && self.has_mon(p[2]) {
            let sb = self.sb(p[2]).unwrap();
            self.last_move.insert(sb, to_id(p[3]));
        }
        if from || line.contains("[still]") || p.len() < 4 {
            return;
        }
        let src = key_of(p[2]);
        let mv = to_id(p[3]);
        self.block = Some(Block { src: src.clone(), mv: mv.clone(), spread: line.contains("[spread]"), crits: HashSet::new() });
        self.hit.clear();
        self.on_speed(&src, &mv);
    }

    fn ability_of(&self, key: &Key) -> String {
        let Some(m) = self.mons.get(key) else { return String::new() };
        if let Some(a) = &m.ability {
            return a.clone();
        }
        self.info.get(&self.t.base_of(&m.species)).and_then(|i| i.ability.clone()).unwrap_or_default()
    }

    fn relevant(&self, unknown: &Fighter, known: &Fighter, mv: &str, fld: &Field, crit: bool, att_role: bool) -> Vec<usize> {
        let vals = self.t.option_stats(&unknown.species, 50);
        let mut cols = Vec::new();
        for c in 1..6 {
            let mut r0: Stats = std::array::from_fn(|i| vals[i][MID]);
            let mut r1 = r0;
            r0[c] = vals[c][0];
            r1[c] = vals[c][N_PTS - 1];
            let mut f = unknown.clone();
            f.stats = vec![r0, r1];
            let out = if att_role { damage(&self.t, &f, known, mv, fld, crit) } else { damage(&self.t, known, &f, mv, fld, crit) };
            let Some(out) = out else { return Vec::new() };
            let differs = (0..known.stats.len()).any(|k| {
                if att_role { out.at(0, k) != out.at(1, k) } else { out.at(k, 0) != out.at(k, 1) }
            });
            if differs {
                cols.push(c);
            }
        }
        cols
    }

    fn on_damage(&mut self, p: &[&str]) {
        if p.len() < 4 {
            return;
        }
        let tgt = key_of(p[2]);
        let Some(m) = self.mons.get_mut(&tgt) else { return };
        let Some((hp, _)) = parse_hp(p[3]) else { return };
        let before = m.hp;
        m.hp = hp;
        let max_hp = m.max_hp;
        if p.len() > 4 && p[4].starts_with("[from]") {
            if p[4].contains("psn") && m.status == "tox" {
                let sb = (tgt.0, self.t.base_of(&m.species));
                *self.toxic_turns.entry(sb).or_insert(0) += 1;
            }
            return;
        }
        let Some(block) = self.block.clone() else { return };
        let src = block.src;
        if src.0 == tgt.0 || (src.0 != self.me && tgt.0 != self.me) {
            return;
        }
        let (Some((att, ab)), Some((mut dfn, db))) = (self.fighter(&src), self.fighter(&tgt)) else { return };
        let mv = block.mv.as_str();
        if att.tera == type_of("STELLAR") || dfn.tera == type_of("STELLAR") {
            return;
        }
        if UNMODELED_MOVES.contains(&mv)
            || self.helped.contains(&src)
            || SELF_UNMODELED.contains(&att.ability.as_str())
            || SELF_UNMODELED.contains(&dfn.ability.as_str())
        {
            return;
        }
        if !self.hit.insert((src.clone(), tgt.clone())) {
            return;
        }
        if self.active.values().any(|k| FIELD_UNMODELED.contains(&self.ability_of(k).as_str())) {
            return;
        }
        if let Some(item) = self.weaken.remove(&tgt) {
            dfn.item = item;
        }
        dfn.hp_frac = if max_hp != 0.0 { before / max_hp } else { 1.0 };
        let sc = &self.side_cond[tgt.0 as usize];
        let fld = Field {
            weather: self.weather.clone(),
            terrain: self.terrain.clone(),
            reflect: sc.contains("reflect"),
            lightscreen: sc.contains("lightscreen"),
            auroraveil: sc.contains("auroraveil"),
            spread: block.spread,
        };
        let crit = block.crits.contains(&tgt);
        let dealt = before - hp;
        let fainted = hp <= 0.0;
        if tgt.0 == self.me {
            let cols = self.relevant(&att, &dfn, mv, &fld, crit, true);
            if cols.len() != 1 {
                return;
            }
            let c = cols[0];
            let Some(out) = damage(&self.t, &att, &dfn, mv, &fld, crit) else { return };
            let tol = 1.0 + 0.02 * max_hp;
            let mut ok = [false; N_OPT];
            for (o, v) in ok.iter_mut().enumerate().take(out.ha) {
                let r = out.at(o, 0);
                let lo = r.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                *v = if fainted { hi >= dealt - tol } else { lo - tol <= dealt && dealt <= hi + tol };
            }
            self.evidence(DAMAGE, &ab, &[(c, ok)]);
        } else {
            let cols = self.relevant(&dfn, &att, mv, &fld, crit, false);
            if cols.len() > 1 {
                return;
            }
            let a = self.possible(&db);
            let vals = self.t.option_stats(&dfn.species, 50);
            let hp_i: Vec<usize> = (0..N_OPT).filter(|&o| a[0][o]).collect();
            let c_i: Vec<usize> = match cols.first() {
                Some(&c) => (0..N_OPT).filter(|&o| a[c][o]).collect(),
                None => vec![MID],
            };
            let mid_row: Stats = std::array::from_fn(|i| vals[i][MID]);
            // the damage does not depend on their HP, but for the moves that take a share of it
            let share = matches!(mv, "superfang" | "ruination" | "naturesmadness");
            let mut rows = Vec::with_capacity(c_i.len());
            for &h in if share { &hp_i[..] } else { &hp_i[..1] } {
                for &ci in &c_i {
                    let mut r = mid_row;
                    r[0] = vals[0][h];
                    if let Some(&c) = cols.first() {
                        r[c] = vals[c][ci];
                    }
                    rows.push(r);
                }
            }
            dfn.stats = rows;
            let Some(out) = damage(&self.t, &att, &dfn, mv, &fld, crit) else { return };
            let mut hp_ok = [false; N_OPT];
            let mut c_ok = [false; N_OPT];
            let range: Vec<(f64, f64)> = (0..out.hd)
                .map(|j| {
                    let r = out.at(0, j);
                    (r.iter().copied().fold(f64::INFINITY, f64::min), r.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                })
                .collect();
            for (x, &h) in hp_i.iter().enumerate() {
                for (y, &ci) in c_i.iter().enumerate() {
                    let mh = vals[0][h];
                    let (lo, hi) = range[if share { x * c_i.len() + y } else { y }];
                    let (lo, hi) = (lo / mh * 100.0, hi / mh * 100.0);
                    let ok = if fainted { hi >= dealt - 1.5 } else { lo - 1.5 <= dealt && dealt <= hi + 1.5 };
                    if ok {
                        hp_ok[h] = true;
                        c_ok[ci] = true;
                    }
                }
            }
            let mut masks = vec![(0usize, hp_ok)];
            if let Some(&c) = cols.first() {
                masks.push((c, c_ok));
            }
            self.evidence(DAMAGE, &db, &masks);
        }
    }

    /// vgcbot.belief.Tracker._evidence.
    fn evidence(&mut self, kind: usize, base: &str, masks: &[(usize, [bool; N_OPT])]) {
        let alive = self.possible(base);
        let mut a = alive;
        for (c, ok) in masks {
            for o in 0..N_OPT {
                a[*c][o] &= ok[o];
            }
        }
        if propagate(&a, &self.nat).is_none() {
            self.void += 1;
            self.kinds[kind][1] += 1;
            return;
        }
        let st = self.strikes.entry(base.to_string()).or_insert([[0; N_OPT]; 6]);
        for (c, ok) in masks {
            for o in 0..N_OPT {
                if alive[*c][o] && !ok[o] {
                    st[*c][o] = st[*c][o].wrapping_add(1);
                }
            }
        }
        let mut b = alive;
        for c in 0..6 {
            for o in 0..N_OPT {
                b[c][o] &= st[c][o] < STRIKES;
            }
        }
        if let Some(a) = propagate(&b, &self.nat) {
            self.alive.insert(base.to_string(), a);
        }
        self.evidence += 1;
        self.kinds[kind][0] += 1;
    }

    fn on_speed(&mut self, src: &Key, mv: &str) {
        let Some(e) = self.t.moves.get(mv).cloned() else { return };
        let Some((att, base)) = self.fighter(src) else { return };
        let ab = att.ability.as_str();
        if SPEED_UNMODELED.contains(&ab) || matches!(att.item.as_str(), "laggingtail" | "fullincense" | "ironball" | "quickclaw") {
            self.order.push(Order { side: src.0, base, pr: None, spe: Vec::new() });
            return;
        }
        let mut pr = e.priority;
        if ab == "prankster" && e.cat == STATUS {
            pr += 1;
        }
        if ab == "galewings" && e.ty == FLYING && att.hp_frac >= 1.0 {
            pr += 1;
        }
        if ab == "triage" && e.bits & B_HEAL != 0 {
            pr += 3;
        }
        if mv == "grassyglide" && self.terrain == "grassyterrain" {
            pr += 1;
        }
        let unburden = ab == "unburden" && self.mons.get(src).is_some_and(|m| m.item.as_deref() == Some(""));
        let tailwind = self.side_cond[src.0 as usize].contains("tailwind");
        let weather_x2 = matches!(
            (ab, self.weather.as_str()),
            ("swiftswim", "raindance") | ("chlorophyll", "sunnyday") | ("sandrush", "sandstorm") | ("slushrush", "snowscape")
        );
        let spe: Vec<f64> = att
            .stats
            .iter()
            .map(|s| {
                let mut v = boost(s[5], att.boosts[4]);
                if att.item == "choicescarf" {
                    v *= 1.5;
                }
                if unburden {
                    v *= 2.0;
                }
                if att.status == "par" && ab != "quickfeet" {
                    v *= 0.5;
                }
                if tailwind {
                    v *= 2.0;
                }
                if weather_x2 {
                    v *= 2.0;
                }
                v
            })
            .collect();
        if !self.skip_turn {
            let order = self.order.clone();
            for o in &order {
                if o.side == src.0 || o.pr != Some(pr) {
                    continue;
                }
                let mut ok = [false; N_OPT];
                let b = if src.0 == self.me {
                    for (i, &x) in o.spe.iter().enumerate().take(N_OPT) {
                        ok[i] = if self.trick_room { x <= spe[0] } else { x >= spe[0] };
                    }
                    o.base.clone()
                } else {
                    for (i, &x) in spe.iter().enumerate().take(N_OPT) {
                        ok[i] = if self.trick_room { x >= o.spe[0] } else { x <= o.spe[0] };
                    }
                    base.clone()
                };
                self.evidence(SPEED, &b, &[(5, ok)]);
            }
        }
        self.order.push(Order { side: src.0, base, pr: Some(pr), spe });
    }
}

// ------------------------------------------------------------ the observation
pub(crate) struct ObsView<'a> {
    present: &'a [bool],
    species: &'a [i64],
    items: &'a [i64],
    abilities: &'a [i64],
    moves: &'a [i64],
    mon_x: &'a [f32],
    mon_f: usize,
    field_x: &'a [f32],
    own_act: &'a [i64],
    target_idx: &'a [i64],
    tera: Option<&'a [i64]>, // encoder._tera, in formats that have it
}

impl ObsView<'_> {
    fn tera(&self, k: usize) -> i64 {
        self.tera.and_then(|t| t.get(k).copied()).unwrap_or(0)
    }
}

/// The weather, the terrain and each side's (Reflect, Light Screen, Aurora Veil), ours then
/// theirs, in an observation (vgcbot.belief.field_of).
fn field_of(t: &Tables, o: &ObsView<'_>) -> (String, String, [(bool, bool, bool); 2]) {
    let n_w = t.weather_names.len();
    let mut wi = 0;
    for i in 0..n_w {
        if o.field_x[i] > o.field_x[wi] {
            wi = i;
        }
    }
    let weather = t.weather_names[wi].clone();
    let terrain = (0..t.field_terrain.len())
        .filter(|&i| o.field_x[t.f_off + i] > 0.5)
        .map(|i| t.field_terrain[i].as_str())
        .find(|s| !s.is_empty())
        .unwrap_or("")
        .to_string();
    let screens = |off: usize| {
        let on = |name: &str| {
            (0..t.side_screen.len()).any(|i| t.side_screen[i] == name && o.field_x[off + i] > 0.0)
        };
        (on("reflect"), on("lightscreen"), on("auroraveil"))
    };
    (weather, terrain, [screens(t.own_side), screens(t.opp_side)])
}

fn vocab(v: &[String], i: i64) -> &str {
    usize::try_from(i).ok().and_then(|i| v.get(i)).map_or("", String::as_str)
}

impl Tracker {
    fn note_obs(&mut self, o: &ObsView<'_>) {
        let t = self.t.clone();
        for k in 0..N_TOKENS {
            if !o.present[k] {
                continue;
            }
            let name = vocab(&t.vocab_species, o.species[k]);
            if name.is_empty() {
                continue;
            }
            let b = t.base_of(name);
            let d = self.info.entry(b).or_default();
            if d.item0.is_none() {
                d.item0 = Some(vocab(&t.vocab_items, o.items[k]).to_string());
                d.ability = Some(vocab(&t.vocab_abilities, o.abilities[k]).to_string());
            }
            let x = &o.mon_x[k * o.mon_f..(k + 1) * o.mon_f];
            if k < 6 && x[t.stats_known] > 0.5 {
                d.stats = Some(std::array::from_fn(|i| (x[t.stats_off + i] * 250.0f32).round_ties_even() as f64));
                d.species = Some(name.to_string());
            }
        }
    }

    fn obs_fighter(&self, o: &ObsView<'_>, k: usize) -> Option<Fighter> {
        if !o.present[k] {
            return None;
        }
        let t = &self.t;
        let x = &o.mon_x[k * o.mon_f..(k + 1) * o.mon_f];
        let name = vocab(&t.vocab_species, o.species[k]);
        if name.is_empty() {
            return None;
        }
        let types = (0..N_TYPES).filter(|&i| x[t.types_off + i] > 0.5).map(|i| i as u8).collect();
        let first = (0..=t.statuses.len()).find(|&i| x[t.status_off + i] > 0.5);
        let status = match first {
            Some(i) if i > 0 => t.statuses.get(i - 1).cloned().unwrap_or_default(),
            _ => String::new(),
        };
        let mut boosts = [0i64; 7];
        for (i, &bk) in t.boost_keys.iter().enumerate() {
            if bk < 7 {
                boosts[bk] = (x[t.boost_off + i] as f64 * 6.0).round_ties_even() as i64;
            }
        }
        let level = match (x[9] as f64 * 100.0).round_ties_even() as i64 {
            0 => 50,
            l => l,
        };
        let stats = if x[t.stats_known] > 0.5 {
            vec![std::array::from_fn(|i| (x[t.stats_off + i] * 250.0f32).round_ties_even() as f64)]
        } else {
            let a = self.possible(&t.base_of(name));
            quantile_rows(&t.option_stats(name, level), &a)
        };
        Some(Fighter {
            species: name.to_string(),
            types,
            stats,
            level: level as f64,
            item: vocab(&t.vocab_items, o.items[k]).to_string(),
            ability: vocab(&t.vocab_abilities, o.abilities[k]).to_string(),
            boosts,
            status,
            hp_frac: x[6] as f64,
            tera: if o.tera(k) < 0 { (-o.tera(k) - 1) as u8 } else { NO_TERA },
        })
    }

    /// The Pokémon in the Mega form its stone gives it (vgcbot.belief._mega_fighter).
    fn mega_fighter(&self, f: &Fighter, known: bool) -> Option<Fighter> {
        let t = &self.t;
        let (name, ability) = t.megas.get(&(f.species.clone(), f.item.clone()))?;
        let stats = if known {
            vec![self.reform(f.stats[0], &f.species, name)]
        } else {
            quantile_rows(&t.option_stats(name, f.level as i64), &self.possible(&t.base_of(&f.species)))
        };
        Some(Fighter { species: name.clone(), types: t.types_of(name), stats, ability: ability.clone(), ..f.clone() })
    }

    pub(crate) fn derive(&mut self, o: &ObsView<'_>) -> (Vec<[f32; EST_F]>, Vec<[[f32; DMG_F]; N_MOVES]>) {
        self.note_obs(o);
        let t = self.t.clone();
        let mut est = vec![[0f32; EST_F]; N_TOKENS];
        let mut dmg = vec![[[0f32; DMG_F]; N_MOVES]; N_TOKENS];
        let mut fighters: Vec<Option<Fighter>> = Vec::with_capacity(N_TOKENS);
        for k in 0..N_TOKENS {
            let f = self.obs_fighter(o, k);
            if let Some(f) = &f {
                let n = f.stats.len();
                let (lo, mid, hi) = (f.stats[0], f.stats[n / 2], f.stats[n - 1]);
                for c in 0..6 {
                    est[k][3 * c] = (lo[c] / 250.0) as f32;
                    est[k][3 * c + 1] = (mid[c] / 250.0) as f32;
                    est[k][3 * c + 2] = (hi[c] / 250.0) as f32;
                }
                let sb = (if k < 6 { self.me } else { self.foe }, t.base_of(&f.species));
                est[k][18] = (self.sleep_turns.get(&sb).copied().unwrap_or(0).min(SLEEP_CAP) as f64 / SLEEP_CAP as f64) as f32;
                est[k][19] = (self.toxic_turns.get(&sb).copied().unwrap_or(0).min(TOXIC_CAP) as f64 / TOXIC_CAP as f64) as f32;
                if let Some(last) = self.last_move.get(&sb)
                    && !last.is_empty()
                {
                    for slot in 0..N_MOVES {
                        if vocab(&t.vocab_moves, o.moves[k * N_MOVES + slot]) == last {
                            dmg[k][slot][6] = 1.0;
                        }
                    }
                }
            }
            fighters.push(f);
        }
        let (weather, terrain, sides) = field_of(&t, o);
        let get = |j: i64| usize::try_from(j).ok().filter(|&j| j < N_TOKENS).and_then(|j| fighters[j].as_ref());
        let own: Vec<i64> = o.own_act.to_vec();
        let opp: Vec<i64> = vec![o.target_idx[3], o.target_idx[4]];
        let mut mega: Vec<Option<Fighter>> = vec![None; N_TOKENS];
        for &k in own.iter().chain(opp.iter()) {
            let Some(f) = get(k) else { continue };
            let k = k as usize;
            if o.field_x[t.mega_used + usize::from(k >= 6)] <= 0.5 {
                mega[k] = self.mega_fighter(f, o.mon_x[k * o.mon_f + t.stats_known] > 0.5);
            }
            let ty = o.tera(k);
            if mega[k].is_none() && ty > 0 && (ty - 1) as u8 != type_of("STELLAR") {
                let ty = (ty - 1) as u8;
                mega[k] = Some(Fighter { types: vec![ty], tera: ty, ..f.clone() });
            }
        }
        for (actives, foes, scr) in [(&own, &opp, sides[1]), (&opp, &own, sides[0])] {
            let n_foes = foes.iter().filter(|&&j| get(j).is_some_and(|f| f.hp_frac > 0.0)).count();
            let fld = Field {
                weather: weather.clone(),
                terrain: terrain.clone(),
                reflect: scr.0,
                lightscreen: scr.1,
                auroraveil: scr.2,
                spread: n_foes > 1,
            };
            for &k in actives.iter() {
                let Some(att) = get(k) else { continue };
                let k = k as usize;
                for slot in 0..N_MOVES {
                    let mv = vocab(&t.vocab_moves, o.moves[k * N_MOVES + slot]);
                    if mv.is_empty() {
                        continue;
                    }
                    for (ti, &j) in foes.iter().enumerate() {
                        let Some(dfn) = get(j).filter(|f| f.hp_frac > 0.0) else { continue };
                        let (lo, hi, ko) = matchup(&t, att, dfn, mv, &fld);
                        dmg[k][slot][3 * ti] = lo as f32;
                        dmg[k][slot][3 * ti + 1] = hi as f32;
                        dmg[k][slot][3 * ti + 2] = ko as f32;
                        let (am, dm) = (mega[k].as_ref(), mega[j as usize].as_ref());
                        for (at, m, a, d) in [(DMG_MEGA, am, am, Some(dfn)), (DMG_VS_MEGA, dm, Some(att), dm)] {
                            let (Some(m), Some(a), Some(d)) = (m, a, d) else { continue };
                            let mut f2 = fld.clone();
                            if m.tera == NO_TERA
                                && let Some(w) = ability_weather(&m.ability)
                            {
                                f2.weather = w.to_string();
                            }
                            let (lo, hi, ko) = matchup(&t, a, d, mv, &f2);
                            dmg[k][slot][at + 3 * ti] = lo as f32;
                            dmg[k][slot][at + 3 * ti + 1] = hi as f32;
                            dmg[k][slot][at + 3 * ti + 2] = ko as f32;
                        }
                    }
                }
            }
        }
        (est, dmg)
    }
}

/// The weather a Mega form's ability brings (vgcbot.damage.ABILITY_WEATHER).
fn ability_weather(ability: &str) -> Option<&'static str> {
    Some(match ability {
        "drought" => "sunnyday",
        "drizzle" => "raindance",
        "sandstream" => "sandstorm",
        "snowwarning" => "snowscape",
        _ => return None,
    })
}

/// vgcbot.belief._matchup, every line equally weighted.
fn matchup(t: &Tables, att: &Fighter, dfn: &Fighter, mv: &str, fld: &Field) -> (f64, f64, f64) {
    let Some(out) = damage(t, att, dfn, mv, fld, false) else { return (0.0, 0.0, 0.0) };
    let hits = t.moves.get(mv).map_or(1.0, |m| m.hits);
    let (wa, wd) = (1.0 / out.ha as f64, 1.0 / out.hd as f64);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut num, mut den) = (0.0, 0.0);
    for i in 0..out.ha {
        for j in 0..out.hd {
            let mh = out.dhp[j];
            let mut k = 0usize;
            for &d in out.at(i, j) {
                let s = d * hits / mh;
                lo = lo.min(s);
                hi = hi.max(s);
                if s >= dfn.hp_frac - 1e-9 {
                    k += 1;
                }
            }
            let w = wa * wd;
            num += (k as f64 / 16.0) * w;
            den += w;
        }
    }
    (lo.min(2.0), hi.min(2.0), num / den)
}

// ------------------------------------------------------------ what the search counts
impl<'a> ObsView<'a> {
    /// The engine's own observation (vgcbot_obs) as `derive` reads it.
    pub(crate) fn of(o: &'a Obs, tera: bool) -> ObsView<'a> {
        ObsView {
            present: &o.present,
            species: &o.species,
            items: &o.items,
            abilities: &o.abilities,
            moves: o.moves.as_flattened(),
            mon_x: o.mon_x.as_flattened(),
            mon_f: o.mon_x[0].len(),
            field_x: &o.field_x,
            own_act: &o.own_active_idx,
            target_idx: &o.target_idx,
            tera: tera.then_some(&o.tera[..]),
        }
    }
}

/// A damaging move that landed: attacker, move, target, whether it hit several.
type Hit = (Key, String, Key, bool);

/// vgcbot.counted._hits: the damaging moves that landed in `lines` (each attacker and
/// target once: later hits of a multi-hit move are counted with the first).
fn hits_in(lines: &[String]) -> Vec<Hit> {
    let mut out: Vec<Hit> = Vec::new();
    let mut cur: Option<(Key, String, bool)> = None;
    for line in lines {
        let p: Vec<&str> = line.split('|').collect();
        if p.len() < 3 {
            continue;
        }
        match p[1] {
            "move" => {
                cur = (!line.contains("[from]") && p.len() >= 4)
                    .then(|| (key_of(p[2]), to_id(p[3]), line.contains("[spread]")));
            }
            "-damage" => {
                if let Some((src, mv, spread)) = &cur
                    && !(p.len() > 4 && p[4].starts_with("[from]"))
                {
                    let tgt = key_of(p[2]);
                    if !out.iter().any(|h| h.0 == *src && h.2 == tgt) {
                        out.push((src.clone(), mv.clone(), tgt, *spread));
                    }
                }
            }
            "turn" | "upkeep" => cur = None,
            _ => {}
        }
    }
    out
}

/// numpy's quantile(v, linspace(0, 1, n)), v sorted in place.
fn quantiles(mut v: Vec<f64>, n: usize) -> Vec<f64> {
    v.sort_unstable_by(f64::total_cmp);
    let last = v.len() - 1;
    (0..n)
        .map(|i| {
            let x = i as f64 / (n - 1) as f64 * last as f64;
            let lo = (x.floor() as usize).min(last);
            let hi = (lo + 1).min(last);
            v[lo] + (v[hi] - v[lo]) * (x - lo as f64)
        })
        .collect()
}

impl Tracker {
    pub(crate) fn tera(&self) -> bool {
        self.t.ivs
    }

    /// The base species shown last for every Pokémon seen in the log, `lines` after it too.
    pub(crate) fn names(&self, lines: &[String]) -> Names {
        let mut out: Names = self.mons.iter().map(|(k, m)| (k.clone(), self.t.base_of(&m.species))).collect();
        for line in lines {
            let mut p = line.split('|').skip(1);
            if let Some("switch" | "drag" | "replace" | "detailschange") = p.next()
                && let (Some(id), Some(details)) = (p.next(), p.next())
            {
                out.insert(key_of(id), self.base_id(details.split(',').next().unwrap_or("")));
            }
        }
        out
    }


    pub(crate) fn base_id(&self, name: &str) -> String {
        self.t.base_of(&to_id(name))
    }

    /// vgcbot.counted.faint_chances for the moves that landed in `lines`: for each Pokémon
    /// hit, the chance that it is knocked out, over the damage rolls and the stat lines
    /// still possible. `names`: who is who; `o`: the position before them. None: no move landed.
    pub(crate) fn faint_chances(&self, o: &ObsView<'_>, lines: &[String], names: &Names) -> Option<Vec<(Key, f64)>> {
        let hits = hits_in(lines);
        if hits.is_empty() {
            return None;
        }
        let t = &self.t;
        let (weather, terrain, sides) = field_of(t, o);
        let mut tokens: HashMap<Key, usize> = HashMap::new();
        for k in (0..N_TOKENS).filter(|&k| o.present[k]) {
            let name = vocab(&t.vocab_species, o.species[k]);
            if !name.is_empty() {
                tokens.insert((if k < 6 { self.me } else { self.foe }, t.base_of(name)), k);
            }
        }
        let mut cache: HashMap<usize, Option<Fighter>> = HashMap::new();
        let mut fighter = |key: &Key| -> Option<Fighter> {
            let k = *tokens.get(&(key.0, names.get(key)?.clone()))?;
            cache.entry(k).or_insert_with(|| self.obs_fighter(o, k)).clone()
        };
        let mut targets: Vec<&Key> = Vec::new();
        for h in &hits {
            if !targets.contains(&&h.2) {
                targets.push(&h.2);
            }
        }
        let mut out = Vec::new();
        for tgt in targets {
            let Some(dfn) = fighter(tgt).filter(|d| d.hp_frac > 0.0) else { continue };
            let scr = sides[usize::from(tgt.0 != self.me)];
            let hd = dfn.stats.len();
            let mut first = None;
            let mut acc = 1.0;
            let mut shares: Vec<Vec<Vec<f64>>> = Vec::new(); // per hit, per defender line
            for (src, mv, _, spread) in hits.iter().filter(|h| h.2 == *tgt) {
                first.get_or_insert(mv);
                let Some(att) = fighter(src) else { continue };
                let fld = Field {
                    weather: weather.clone(),
                    terrain: terrain.clone(),
                    reflect: scr.0,
                    lightscreen: scr.1,
                    auroraveil: scr.2,
                    spread: *spread,
                };
                let Some(d) = damage(t, &att, &dfn, mv, &fld, false) else { continue };
                let n = t.moves.get(mv).map_or(1.0, |m| m.hits);
                shares.push(
                    (0..hd)
                        .map(|j| (0..d.ha).flat_map(|i| d.at(i, j)).map(|x| x * n / d.dhp[j]).collect())
                        .collect(),
                );
                acc *= t.accuracy.get(mv).copied().unwrap_or(1.0);
            }
            if shares.is_empty() {
                continue;
            }
            let hp = dfn.hp_frac;
            let once = first.is_some_and(|m| t.moves.get(m).map_or(1.0, |m| m.hits) <= 1.0);
            if hp >= 0.999 && shares.len() == 1 && once && (dfn.item == "focussash" || dfn.ability == "sturdy") {
                out.push((tgt.clone(), 0.0));
                continue;
            }
            let mut sum = 0.0;
            for j in 0..hd {
                let rest: f64 = shares.iter().skip(3).map(|s| s[j].iter().sum::<f64>() / s[j].len() as f64).sum();
                let need = hp - 1e-9 - rest;
                let (last, first) = shares[..shares.len().min(3)].split_last().unwrap();
                let mut total = vec![0.0];
                for s in first {
                    total = total.iter().flat_map(|a| s[j].iter().map(move |b| a + b)).collect();
                    if total.len() > 4096 {
                        total = quantiles(total, 1024);
                    }
                }
                let mut last = last[j].clone();
                last.sort_unstable_by(f64::total_cmp);
                let faints: usize = total.iter().map(|a| last.len() - last.partition_point(|b| a + b < need)).sum();
                sum += faints as f64 / (total.len() * last.len()) as f64;
            }
            out.push((tgt.clone(), sum / hd as f64 * acc));
        }
        Some(out)
    }
}

// ------------------------------------------------------------ Python
/// One player's belief over its opponent's hidden stats (vgcbot.belief.Tracker).
#[cfg(feature = "python")]
#[pyclass(module = "pikapro._pikapro", name = "VgcBelief", skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct VgcBelief {
    pub(crate) tr: Tracker,
}

#[cfg(feature = "python")]
fn arr<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("observation: no {k}")))
}

#[cfg(feature = "python")]
fn nc(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("observation arrays must be contiguous: {e}"))
}

#[cfg(feature = "python")]
impl VgcBelief {
    /// vgcbot.belief.N_OPT.
    fn n_opt(&self) -> usize {
        if self.tr.t.ivs { N_OPT } else { N_PTS }
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl VgcBelief {
    #[new]
    fn new(tables: &Bound<'_, VgcBeliefTables>, me: &str) -> Self {
        VgcBelief { tr: Tracker::new(tables.get().inner.clone(), if me == "p2" { 2 } else { 1 }) }
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    /// Reads `lines` (the whole log so far) from the first one not read yet.
    fn update(&mut self, lines: Vec<String>) {
        self.tr.update(&lines);
    }

    /// Reads this player's log of `battle` from the first line not read yet.
    fn update_battle(&mut self, battle: PyRef<'_, PyBattle>) {
        let side = if self.tr.me == 2 { SideId::P2 } else { SideId::P1 };
        let lines = battle.game.log(Perspective::Player(side), 0);
        self.tr.update(&lines);
    }

    /// [6, vgcbot.belief.N_OPT] the options of each stat still possible for this opponent Pokémon.
    fn possible<'py>(&self, py: Python<'py>, base: &str) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let a = self.tr.possible(base);
        Ok(PyArray2::from_vec2(py, &a.iter().map(|r| r[..self.n_opt()].to_vec()).collect::<Vec<_>>())?)
    }

    fn set_possible(&mut self, base: &str, a: PyReadonlyArray2<'_, bool>) -> PyResult<()> {
        let v = a.as_array();
        if v.shape() != [6, self.n_opt()] {
            return Err(PyValueError::new_err("possible: one row per stat, one column per option"));
        }
        self.tr.alive.insert(base.to_string(), std::array::from_fn(|c| std::array::from_fn(|o| o < v.shape()[1] && v[[c, o]])));
        Ok(())
    }

    /// The opponent base species with evidence.
    fn bases(&self) -> Vec<String> {
        self.tr.alive.keys().cloned().collect()
    }

    #[getter]
    fn me(&self) -> String {
        format!("p{}", self.tr.me)
    }

    #[getter]
    fn foe(&self) -> String {
        format!("p{}", self.tr.foe)
    }

    #[getter]
    fn n(&self) -> usize {
        self.tr.n
    }

    #[getter]
    fn evidence(&self) -> u32 {
        self.tr.evidence
    }

    #[getter]
    fn void(&self) -> u32 {
        self.tr.void
    }

    /// ((damage used, void), (speed used, void)).
    #[getter]
    fn kinds(&self) -> ((u32, u32), (u32, u32)) {
        let k = self.tr.kinds;
        ((k[0][0], k[0][1]), (k[1][0], k[1][1]))
    }

    /// {(side, base species): move id}
    #[getter]
    fn last_move(&self) -> HashMap<(String, String), String> {
        self.tr.last_move.iter().map(|((s, b), m)| ((format!("p{s}"), b.clone()), m.clone())).collect()
    }

    #[getter]
    fn sleep_turns(&self) -> HashMap<(String, String), i64> {
        self.tr.sleep_turns.iter().map(|((s, b), m)| ((format!("p{s}"), b.clone()), *m)).collect()
    }

    #[getter]
    fn toxic_turns(&self) -> HashMap<(String, String), i64> {
        self.tr.toxic_turns.iter().map(|((s, b), m)| ((format!("p{s}"), b.clone()), *m)).collect()
    }

    /// (est_x [12, 20], dmg_x [12, 4, 19]) for an observation (vgcbot.belief.derive).
    fn derive<'py>(
        &mut self,
        py: Python<'py>,
        obs: &Bound<'py, PyDict>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray3<f32>>)> {
        let present: PyReadonlyArray1<'_, bool> = arr(obs, "present")?.extract()?;
        let species: PyReadonlyArray1<'_, i64> = arr(obs, "species")?.extract()?;
        let items: PyReadonlyArray1<'_, i64> = arr(obs, "items")?.extract()?;
        let abilities: PyReadonlyArray1<'_, i64> = arr(obs, "abilities")?.extract()?;
        let moves: PyReadonlyArray2<'_, i64> = arr(obs, "moves")?.extract()?;
        let mon_x: PyReadonlyArray2<'_, f32> = arr(obs, "mon_x")?.extract()?;
        let field_x: PyReadonlyArray1<'_, f32> = arr(obs, "field_x")?.extract()?;
        let own: PyReadonlyArray1<'_, i64> = arr(obs, "own_active_idx")?.extract()?;
        let tgt: PyReadonlyArray1<'_, i64> = arr(obs, "target_idx")?.extract()?;
        if present.len() != N_TOKENS || moves.shape() != [N_TOKENS, N_MOVES] || mon_x.shape()[0] != N_TOKENS || tgt.len() < 5 {
            return Err(PyValueError::new_err("observation: unexpected shapes"));
        }
        let tera: Option<PyReadonlyArray1<'_, i64>> = match obs.get_item("tera")? {
            Some(a) => Some(a.extract()?),
            None => None,
        };
        let v = ObsView {
            tera: tera.as_ref().map(|a| a.as_slice()).transpose().map_err(nc)?,
            present: present.as_slice().map_err(nc)?,
            species: species.as_slice().map_err(nc)?,
            items: items.as_slice().map_err(nc)?,
            abilities: abilities.as_slice().map_err(nc)?,
            moves: moves.as_slice().map_err(nc)?,
            mon_x: mon_x.as_slice().map_err(nc)?,
            mon_f: mon_x.shape()[1],
            field_x: field_x.as_slice().map_err(nc)?,
            own_act: own.as_slice().map_err(nc)?,
            target_idx: tgt.as_slice().map_err(nc)?,
        };
        let (est, dmg) = self.tr.derive(&v);
        let est = PyArray2::from_vec2(py, &est.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?;
        let dmg = PyArray3::from_vec3(
            py,
            &dmg.iter().map(|m| m.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        )?;
        Ok((est, dmg))
    }
}

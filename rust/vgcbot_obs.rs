//! vgcbot's observation, written in Rust from a player's view.
//!
//! The same arrays as `vgcbot.encoder.encode_battle` (a poke-env
//! `DoubleBattle` turned into entity tokens), built from pikapro's
//! `PlayerView` instead: no poke-env battle to keep in sync and no Python
//! per Pokémon. Everything that never changes in a battle (move data, base
//! stats, the type chart, the vocabulary ids) comes from Python once, as
//! tables indexed by pikapro's ids (`VgcTables`), computed there with
//! poke-env's data so the two encoders agree. `vgcbot.fast` builds the
//! tables, and `tests/test_fast.py` holds this encoder against the Python
//! one.
//!
//! Built into pikapro's Python module by `scripts/build_pikapro.sh` (this
//! file goes in `crates/pikapro-py/src/`).

#[cfg(feature = "python")]
use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pikapro::{MAX_ACTIVE, SideId};
use pikapro_data::{MoveId, MoveTarget, Type};
use pikapro_rl::encode::ViewCtx;
use pikapro_rl::tables::Tables;
use pikapro_view::{
    AbilityState, ItemState, OpenSheet, OwnMoves, OwnOverlay, OwnRequest, PlayerView, PublicTracker, PublicVolatiles,
    StatusKind, ViewConfig,
};
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;

use crate::game::Game;
use crate::vgcbot_net::File;
#[cfg(feature = "python")]
use crate::python::PyBattle;

pub const N_TOKENS: usize = 12;
pub const N_MOVES: usize = 4;
pub const MOVE_F: usize = 67 + EXTRA_F;
pub const MON_F: usize = 129;
pub const FIELD_F: usize = 94;
pub const N_ACTIONS: usize = 107;
const HEAD_F: usize = 27; // present, power, accuracy, priority, category (3), type (20)
const TAIL_F: usize = 34; // target (15), effect flags (19)
/// vgcbot.encoder.MOVE_EXTRA_F: what a move does, spelled out.
const EXTRA_F: usize = 86;
const N_TYPES: usize = 20;
const N_SIDE_CONDITIONS: usize = 24;
const PAD: i64 = 0;
const UNK: i64 = 1;

/// Python's tables, by pikapro id.
#[derive(Debug)]
#[cfg_attr(feature = "python", pyclass(module = "pikapro._pikapro", name = "VgcTables", frozen))]
pub struct VgcTables {
    species_vocab: Vec<i64>,
    species_base: Vec<[f32; 6]>,
    species_key: Vec<i64>,
    species_mega: Vec<bool>,
    item_vocab: Vec<i64>,
    item_stone: Vec<bool>,
    ability_vocab: Vec<i64>,
    move_vocab: Vec<i64>,
    move_head: Vec<[f32; HEAD_F]>,
    move_tail: Vec<[f32; TAIL_F]>,
    move_type: Vec<i64>,
    move_status: Vec<bool>,
    /// poke-env's maximum PP (the base PP's 8/5).
    move_maxpp: Vec<f32>,
    /// poke-env's target of the move, from its data (vgcbot.encoder.SHOWDOWN_TARGETS; -1 unknown).
    move_target: Vec<i64>,
    /// pikapro's `Type` discriminant -> poke-env's `PokemonType` position.
    type_map: Vec<i64>,
    /// [attack][type 1][type 2 or 20 for none]: poke-env's log2 effectiveness / 2.
    eff: Vec<f32>,
    /// pikapro ids of Rage Powder (Follow Me's twin) and Quark Drive
    /// (Protosynthesis' twin), which pikapro's view folds together.
    /// poke-env's effect index (see fx) of each move's `-singleturn`, -1 for none.
    single_turn: Vec<i64>,
    /// The effects poke-env ends at the next `|turn|` (Effect.ends_on_turn).
    fx_turn: Vec<bool>,
    /// poke-env's protect-counter moves (Move.is_protect_counter).
    move_stall: Vec<bool>,
    curse: usize,
    pollen_puff: usize,
    quark_drive: usize,
    infestation: usize,
    /// vgcbot.encoder.move_extra of each move.
    move_extra: Vec<[f32; EXTRA_F]>,
}

#[cfg(feature = "python")]
fn rows<const N: usize>(a: &PyReadonlyArray2<'_, f32>, what: &str) -> PyResult<Vec<[f32; N]>> {
    let a = a.as_array();
    if a.ncols() != N {
        return Err(PyValueError::new_err(format!("{what}: {} columns, expected {N}", a.ncols())));
    }
    Ok(a.rows().into_iter().map(|r| std::array::from_fn(|i| r[i])).collect())
}

#[cfg(feature = "python")]
#[pymethods]
impl VgcTables {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        species_vocab: PyReadonlyArray1<'_, i64>,
        species_base: PyReadonlyArray2<'_, f32>,
        species_key: PyReadonlyArray1<'_, i64>,
        species_mega: PyReadonlyArray1<'_, bool>,
        item_vocab: PyReadonlyArray1<'_, i64>,
        item_stone: PyReadonlyArray1<'_, bool>,
        ability_vocab: PyReadonlyArray1<'_, i64>,
        move_vocab: PyReadonlyArray1<'_, i64>,
        move_head: PyReadonlyArray2<'_, f32>,
        move_tail: PyReadonlyArray2<'_, f32>,
        move_type: PyReadonlyArray1<'_, i64>,
        move_status: PyReadonlyArray1<'_, bool>,
        move_maxpp: PyReadonlyArray1<'_, f32>,
        move_target: PyReadonlyArray1<'_, i64>,
        type_map: PyReadonlyArray1<'_, i64>,
        eff: PyReadonlyArray3<'_, f32>,
        single_turn: PyReadonlyArray1<'_, i64>,
        fx_turn: PyReadonlyArray1<'_, bool>,
        move_stall: PyReadonlyArray1<'_, bool>,
        curse: usize,
        pollen_puff: usize,
        quark_drive: usize,
        infestation: usize,
        move_extra: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<VgcTables> {
        let e = eff.as_array();
        if e.shape() != [N_TYPES, N_TYPES + 1, N_TYPES + 1] {
            return Err(PyValueError::new_err(format!("eff: shape {:?}", e.shape())));
        }
        Ok(VgcTables {
            species_vocab: species_vocab.as_array().to_vec(),
            species_base: rows::<6>(&species_base, "species_base")?,
            species_key: species_key.as_array().to_vec(),
            species_mega: species_mega.as_array().to_vec(),
            item_vocab: item_vocab.as_array().to_vec(),
            item_stone: item_stone.as_array().to_vec(),
            ability_vocab: ability_vocab.as_array().to_vec(),
            move_vocab: move_vocab.as_array().to_vec(),
            move_head: rows::<HEAD_F>(&move_head, "move_head")?,
            move_tail: rows::<TAIL_F>(&move_tail, "move_tail")?,
            move_type: move_type.as_array().to_vec(),
            move_status: move_status.as_array().to_vec(),
            move_maxpp: move_maxpp.as_array().to_vec(),
            move_target: move_target.as_array().to_vec(),
            type_map: type_map.as_array().to_vec(),
            eff: e.iter().copied().collect(),
            single_turn: single_turn.as_array().to_vec(),
            fx_turn: fx_turn.as_array().to_vec(),
            move_stall: move_stall.as_array().to_vec(),
            curse,
            pollen_puff,
            quark_drive,
            infestation,
            move_extra: rows::<EXTRA_F>(&move_extra, "move_extra")?,
        })
    }
}

impl VgcTables {
    /// The same tables from a file (vgcbot_net), named as the Python constructor's arguments.
    pub(crate) fn from_file(f: &File<'_>) -> Result<VgcTables, String> {
        fn rows<const N: usize>(v: Vec<f32>) -> Vec<[f32; N]> {
            v.chunks_exact(N).map(|r| std::array::from_fn(|i| r[i])).collect()
        }
        let one = |k: &str| f.ints(k).map(|v| v[0] as usize);
        Ok(VgcTables {
            species_vocab: f.ints("species_vocab")?,
            species_base: rows(f.floats("species_base")?),
            species_key: f.ints("species_key")?,
            species_mega: f.flags("species_mega")?,
            item_vocab: f.ints("item_vocab")?,
            item_stone: f.flags("item_stone")?,
            ability_vocab: f.ints("ability_vocab")?,
            move_vocab: f.ints("move_vocab")?,
            move_head: rows(f.floats("move_head")?),
            move_tail: rows(f.floats("move_tail")?),
            move_type: f.ints("move_type")?,
            move_status: f.flags("move_status")?,
            move_maxpp: f.floats("move_maxpp")?,
            move_target: f.ints("move_target")?,
            type_map: f.ints("type_map")?,
            eff: f.floats("eff")?,
            single_turn: f.ints("single_turn")?,
            fx_turn: f.flags("fx_turn")?,
            move_stall: f.flags("move_stall")?,
            curse: one("curse")?,
            pollen_puff: one("pollen_puff")?,
            quark_drive: one("quark_drive")?,
            infestation: one("infestation")?,
            move_extra: rows(f.floats("move_extra")?),
        })
    }

    fn our_type(&self, t: Type) -> Option<usize> {
        self.type_map.get(t as usize).and_then(|&i| usize::try_from(i).ok()).filter(|&i| i < N_TYPES)
    }

    fn eff(&self, attack: usize, t1: usize, t2: Option<usize>) -> f32 {
        let t2 = t2.unwrap_or(N_TYPES);
        self.eff[attack * (N_TYPES + 1) * (N_TYPES + 1) + t1 * (N_TYPES + 1) + t2]
    }
}

/// One player's observation, as `encode_battle` lays it out.
pub struct Obs {
    pub species: [i64; N_TOKENS],
    pub items: [i64; N_TOKENS],
    pub abilities: [i64; N_TOKENS],
    pub moves: [[i64; N_MOVES]; N_TOKENS],
    pub mon_x: [[f32; MON_F]; N_TOKENS],
    pub move_x: [[[f32; MOVE_F]; N_MOVES]; N_TOKENS],
    pub field_x: [f32; FIELD_F],
    pub present: [bool; N_TOKENS],
    pub own_active_idx: [i64; 2],
    pub target_idx: [i64; 5],
    pub mask: [[bool; N_ACTIONS]; 2],
    pub preview_mask: [bool; 6],
    /// Not for the model: what a choice needs. Per own token, its position
    /// in the request (`switch N`, 1-based; 0 none); per active slot and
    /// known move, its slot in the request (`move N`, 1-based; 0 none).
    pub switch_pos: [i64; 6],
    pub move_slot: [[i64; N_MOVES]; 2],
    /// The target to send when the network's action has none but the request's
    /// move needs one (poke-env's data can lag Champions': Milk Drink there
    /// takes the user or its ally): the user, its ally, or the first foe. 0: none needed.
    pub default_target: [[i64; N_MOVES]; 2],
    /// The slot's request offers no move choice (locked in, Struggle, recharge): `move 1`, no target.
    pub locked: [bool; 2],
    /// 1 + the type it could still Terastallize to, the same negative once it has, 0 for
    /// neither (encoder._tera). For the model only where the format has it (vgcbot.game).
    pub tera: [i64; N_TOKENS],
}

impl Default for Obs {
    fn default() -> Obs {
        Obs {
            species: [0; N_TOKENS],
            items: [0; N_TOKENS],
            abilities: [0; N_TOKENS],
            moves: [[0; N_MOVES]; N_TOKENS],
            mon_x: [[0.0; MON_F]; N_TOKENS],
            move_x: [[[0.0; MOVE_F]; N_MOVES]; N_TOKENS],
            field_x: [0.0; FIELD_F],
            present: [false; N_TOKENS],
            own_active_idx: [-1; 2],
            target_idx: [-1; 5],
            mask: [[false; N_ACTIONS]; 2],
            preview_mask: [false; 6],
            switch_pos: [0; 6],
            move_slot: [[0; N_MOVES]; 2],
            default_target: [[0; N_MOVES]; 2],
            locked: [false; 2],
            tera: [0; N_TOKENS],
        }
    }
}

fn flag(b: bool) -> f32 {
    if b { 1.0 } else { 0.0 }
}

/// Our EFFECTS list (vgcbot.encoder.EFFECTS) by position.
/// poke-env effects encoded (mon_x 58..119), as encoder.EFFECTS.
const N_EFFECTS: usize = 61;

mod fx {
    pub const PROTECT: usize = 0;
    pub const QUICK_GUARD: usize = 25;
    pub const WIDE_GUARD: usize = 26;
    pub const ENDURE: usize = 29;
    pub const SUBSTITUTE: usize = 1;
    pub const TAUNT: usize = 2;
    pub const ENCORE: usize = 3;
    pub const CONFUSION: usize = 4;
    pub const LEECH_SEED: usize = 5;
    pub const YAWN: usize = 6;
    pub const PERISH0: usize = 7;
    pub const DESTINY_BOND: usize = 14;
    pub const SALT_CURE: usize = 15;
    pub const HEAL_BLOCK: usize = 16;
    pub const DISABLE: usize = 17;
    pub const TORMENT: usize = 18;
    pub const FOCUS_ENERGY: usize = 19;
    pub const CHARGE: usize = 20;
    pub const TRAPPED: usize = 22;
    pub const INFESTATION: usize = 24;
    pub const LOCKED_MOVE: usize = 31;
    pub const TAR_SHOT: usize = 33;
    pub const GLAIVE_RUSH: usize = 34;
    pub const DRAGON_CHEER: usize = 35;
    pub const NO_RETREAT: usize = 36;
    pub const THROAT_CHOP: usize = 37;
    pub const IMPRISON: usize = 38;
    pub const INGRAIN: usize = 39;
    pub const AQUA_RING: usize = 40;
    pub const MAGNET_RISE: usize = 41;
    pub const SMACK_DOWN: usize = 42;
    pub const MINIMIZE: usize = 44;
    pub const FLASH_FIRE: usize = 45;
    pub const SLOW_START: usize = 46;
    pub const QUARK_DRIVE: usize = 47;
    pub const PROTOSYNTHESIS: usize = 48;
    pub const ATTRACT: usize = 49;
    pub const CURSE: usize = 50;
    pub const SYRUP_BOMB: usize = 51;
    pub const COMMANDER: usize = 52;
}

/// pikapro's volatiles that map one to one onto ours.
const VOLATILE_EFFECTS: &[(u64, usize)] = &[
    (PublicVolatiles::SUBSTITUTE, fx::SUBSTITUTE),
    (PublicVolatiles::TAUNT, fx::TAUNT),
    (PublicVolatiles::ENCORE, fx::ENCORE),
    (PublicVolatiles::CONFUSION, fx::CONFUSION),
    (PublicVolatiles::LEECH_SEED, fx::LEECH_SEED),
    (PublicVolatiles::YAWN, fx::YAWN),
    (PublicVolatiles::DESTINY_BOND, fx::DESTINY_BOND),
    (PublicVolatiles::SALT_CURE, fx::SALT_CURE),
    (PublicVolatiles::HEAL_BLOCK, fx::HEAL_BLOCK),
    (PublicVolatiles::DISABLE, fx::DISABLE),
    (PublicVolatiles::TORMENT, fx::TORMENT),
    (PublicVolatiles::FOCUS_ENERGY, fx::FOCUS_ENERGY),
    (PublicVolatiles::CHARGE, fx::CHARGE),
    (PublicVolatiles::TRAPPED, fx::TRAPPED),
    (PublicVolatiles::LOCKED_MOVE, fx::LOCKED_MOVE),
    (PublicVolatiles::TAR_SHOT, fx::TAR_SHOT),
    (PublicVolatiles::GLAIVE_RUSH, fx::GLAIVE_RUSH),
    (PublicVolatiles::DRAGON_CHEER, fx::DRAGON_CHEER),
    (PublicVolatiles::NO_RETREAT, fx::NO_RETREAT),
    (PublicVolatiles::THROAT_CHOP, fx::THROAT_CHOP),
    (PublicVolatiles::IMPRISON, fx::IMPRISON),
    (PublicVolatiles::INGRAIN, fx::INGRAIN),
    (PublicVolatiles::AQUA_RING, fx::AQUA_RING),
    (PublicVolatiles::MAGNET_RISE, fx::MAGNET_RISE),
    (PublicVolatiles::SMACK_DOWN, fx::SMACK_DOWN),
    (PublicVolatiles::MINIMIZE, fx::MINIMIZE),
    (PublicVolatiles::FLASH_FIRE, fx::FLASH_FIRE),
    (PublicVolatiles::SLOW_START, fx::SLOW_START),
    (PublicVolatiles::ATTRACT, fx::ATTRACT),
    (PublicVolatiles::CURSE, fx::CURSE),
    (PublicVolatiles::SYRUP_BOMB, fx::SYRUP_BOMB),
    (PublicVolatiles::COMMANDING, fx::COMMANDER),
];

/// poke-env's Status position + 1 (0: none): BRN, FNT, FRZ, PAR, PSN, SLP, TOX.
fn status_index(s: StatusKind, fainted: bool) -> usize {
    if fainted {
        return 2;
    }
    match s {
        StatusKind::None => 0,
        StatusKind::Burn => 1,
        StatusKind::Freeze => 3,
        StatusKind::Paralysis => 4,
        StatusKind::Poison => 5,
        StatusKind::Sleep => 6,
        StatusKind::Toxic => 7,
    }
}

/// [`target_slots`] of a SHOWDOWN_TARGETS position (poke-env's data).
fn data_target_slots(i: i64) -> &'static [u8] {
    match i {
        0 | 1 => &[1, 3, 4],
        2 => &[1],
        3 => &[1, 2],
        4 => &[3, 4],
        _ => &[0],
    }
}

/// Showdown target slots of poke-env's `_SHOWDOWN_TARGET_SLOTS`, as
/// positions: 1 ally, 2 self, 3 foe a, 4 foe b, 0 none.
fn target_slots(t: MoveTarget) -> &'static [u8] {
    match t {
        MoveTarget::AdjacentAlly => &[1],
        MoveTarget::AdjacentAllyOrSelf => &[1, 2],
        MoveTarget::AdjacentFoe => &[3, 4],
        MoveTarget::Any | MoveTarget::Normal => &[1, 3, 4],
        _ => &[0],
    }
}

/// What the view doesn't keep but poke-env does, read off the events as they
/// are applied: when the weather started (poke-env counts its turns from
/// the turn number then), and each slot's last record, for a Pokémon that
/// fainted there (poke-env keeps its boosts and counters until it is
/// replaced; the view clears the slot).
#[derive(Clone, Default)]
pub struct History {
    /// The turn of the last `-weather` line (poke-env restarts its count at
    /// every one, `[upkeep]` too).
    weather_start: u16,
    /// The turn of the last Trick Room `-fieldstart` (poke-env counts from it).
    trick_room_start: u16,
    /// poke-env's `preparing` and `must_recharge`, by side and Pokémon id:
    /// set by `-prepare` and `-mustrecharge`, cleared by its next `|move|`
    /// or when it leaves the field (not by a `cant`, nor at the end of the
    /// turn, as the view does).
    preparing: [[bool; 6]; 2],
    recharge: [[bool; 6]; 2],
    occupant: [[Option<u8>; MAX_ACTIVE]; 2],
    /// The turn each side condition last started (poke-env's count).
    side_start: [[u16; 16]; 2],
    /// The forme of the last `-formechange` or `detailschange` shown, by side
    /// and Pokémon id: poke-env takes its base stats from it until the next
    /// one, through a switch-out or a faint (Aegislash stays in Blade Forme).
    forme: [[Option<pikapro_data::SpeciesId>; 6]; 2],
    /// The species a Pokémon's first switch-in showed, by side and id: poke-env
    /// names a foe by it for good (its `switch` handler passes the details only
    /// when it creates the Pokémon; `detailschange`, as Mega Evolution, changes
    /// its base stats, not its species).
    shown: [[Option<pikapro_data::SpeciesId>; 6]; 2],
    /// poke-env's single-turn effects (bits of fx), by side and Pokémon id: set by
    /// `-singleturn`; those it ends at the end of the turn go at the next `|turn|`
    /// (still on at a switch after the turn's end), the rest (Helping Hand, Endure)
    /// stay until the Pokémon leaves the field or faints.
    single: [[u64; 6]; 2],
    /// poke-env zeroes a Pokémon's protect counter at any other move (`moved`),
    /// where the view keeps the chain until the end of the turn.
    stall_reset: [[bool; 6]; 2],
    slots: [[Option<(u8, pikapro_view::ActiveView)>; MAX_ACTIVE]; 2],
}

impl History {
    fn observe(&mut self, e: &pikapro::BattleEvent, t: &PublicTracker, vt: &VgcTables) {
        use pikapro::BattleEvent as E;
        if matches!(e, E::Weather { weather: Some(_), .. } | E::WeatherFrom { .. }) {
            self.weather_start = t.turn;
        }
        let at = |a: &pikapro::event::Actor| (a.pos.side.index(), usize::from(a.id).min(5));
        match e {
            E::Prepare { user, .. } => {
                let (s, i) = at(user);
                self.preparing[s][i] = true;
            }
            E::MustRecharge { actor } => {
                let (s, i) = at(actor);
                self.recharge[s][i] = true;
            }
            E::Move { user, move_id, .. } => {
                let (s, i) = at(user);
                self.stall_reset[s][i] = !vt.move_stall.get(move_id.index()).copied().unwrap_or(false);
                self.preparing[s][i] = false;
                self.recharge[s][i] = false;
            }
            // poke-env's `cant_move`, at every `|cant|` line: also for the holder of an
            // ability that blocks another's move (Queenly Majesty, Dazzling)
            E::Cant { actor, .. }
            | E::StatusCant { actor, .. }
            | E::EffectCant { actor, .. }
            | E::LostFocus { actor, .. }
            | E::GravityCant { actor, .. }
            | E::CantNoPp { actor, .. }
            | E::CantFrom { actor, .. } => {
                let (s, i) = at(actor);
                self.stall_reset[s][i] = true;
            }
            E::Switch { actor, .. } | E::Drag { actor, .. } => {
                let (s, i) = at(actor);
                let slot = usize::from(actor.pos.slot).min(MAX_ACTIVE - 1);
                if let Some(old) = self.occupant[s][slot] {
                    self.single[s][usize::from(old).min(5)] = 0;
                    self.stall_reset[s][usize::from(old).min(5)] = false;
                    self.preparing[s][usize::from(old).min(5)] = false;
                    self.recharge[s][usize::from(old).min(5)] = false;
                }
                self.occupant[s][slot] = Some(i as u8);
                let side = &t.sides[s];
                if self.shown[s][i].is_none() {
                    self.shown[s][i] = side.slots[slot].row.and_then(|r| side.mon(r)).map(|m| m.details_species);
                }
            }
            E::FormeChange { actor, species, .. }
            | E::FormeChangeSilent { actor, species, .. }
            | E::DetailsChange { actor, species, .. } => {
                let (s, i) = at(actor);
                self.forme[s][i] = Some(*species);
            }
            E::SingleTurn { actor, move_id } | E::MoveSingleTurn { target: actor, move_id, .. } => {
                let (s, i) = at(actor);
                if let Some(&x) = vt.single_turn.get(move_id.index())
                    && (0..64).contains(&x)
                {
                    self.single[s][i] |= 1 << x;
                }
            }
            // the other `-singleturn` lines: every protection names itself Protect
            // (Detect, Spiky Shield, ...); Endure; Wide and Quick Guard
            E::FieldStart { effect: pikapro::event::FieldEffect::TrickRoom, .. } => self.trick_room_start = t.turn,
            E::ProtectStart { actor, .. } => {
                let (s, i) = at(actor);
                self.single[s][i] |= 1 << fx::PROTECT;
            }
            E::EffectStart { actor, effect: pikapro::event::VolatileEffect::Endure, .. } => {
                let (s, i) = at(actor);
                self.single[s][i] |= 1 << fx::ENDURE;
            }
            E::GuardStart { actor, condition } => {
                let (s, i) = at(actor);
                match condition {
                    pikapro::state::SideCondition::WideGuard => self.single[s][i] |= 1 << fx::WIDE_GUARD,
                    pikapro::state::SideCondition::QuickGuard => self.single[s][i] |= 1 << fx::QUICK_GUARD,
                    _ => {}
                }
            }
            E::Turn { .. } => {
                let ends: u64 = (0..vt.fx_turn.len().min(64)).filter(|&k| vt.fx_turn[k]).map(|k| 1u64 << k).sum();
                for side in self.single.iter_mut() {
                    for m in side.iter_mut() {
                        *m &= !ends;
                    }
                }
            }
            E::Faint { actor } => {
                let (s, i) = at(actor);
                self.single[s][i] = 0;
            }
            E::SideStart { side, condition } => {
                let c = *condition as usize;
                if c < 16 {
                    self.side_start[side.index()][c] = t.turn;
                }
            }
            _ => {}
        }
        for side in 0..2 {
            for s in 0..MAX_ACTIVE {
                let a = &t.sides[side].slots[s];
                // Not once its Pokémon fainted: the view resets the slot then.
                if let Some(row) = a.row
                    && !t.sides[side].mon(row).is_some_and(|m| m.flags.has(pikapro_view::MonFlags::FAINTED))
                {
                    self.slots[side][s] = Some((row, *a));
                }
            }
        }
    }

    /// The last record of the slot a fainted Pokémon (public row `row`) still holds.
    fn fainted(&self, side: SideId, row: u8, now: &PublicTracker) -> Option<&pikapro_view::ActiveView> {
        (0..MAX_ACTIVE).find_map(|s| match &self.slots[side.index()][s] {
            Some((r, a)) if *r == row && now.sides[side.index()].slots[s].row.is_none_or(|x| x == row) => Some(a),
            _ => None,
        })
    }
}

/// What both players' views share: everything shown so far, kept up to date as the battle goes.
#[derive(Clone)]
pub(crate) struct Shown {
    tracker: PublicTracker,
    hist: History,
    read: usize, // events
}

impl Shown {
    /// `sheets`: both players accepted open team sheets.
    pub(crate) fn new(game: &Game, sheets: bool) -> Shown {
        let mut tracker = PublicTracker::new(ViewConfig::new(game.battle.format()));
        if sheets {
            for s in SideId::BOTH {
                tracker.set_open_sheet(s, OpenSheet::from_battle(&game.sheets[s.index()].team, &game.battle, s));
            }
        }
        Shown { tracker, hist: History::default(), read: 0 }
    }

    /// Reads the battle's events not read yet.
    pub(crate) fn sync(&mut self, game: &Game, t: &VgcTables) {
        let events = game.battle.events();
        for e in &events[self.read.min(events.len())..] {
            self.tracker.apply(e);
            self.hist.observe(e, &self.tracker, t);
        }
        self.read = events.len();
    }

    /// `side`'s observation (after `sync`).
    pub(crate) fn observe(&self, game: &Game, side: SideId, t: &VgcTables) -> Obs {
        let own = OwnOverlay::from_request(&game.request_data(side));
        let mut team = game.team[side.index()];
        team.observe(&own);
        let view = PlayerView::new(side, &self.tracker, &own).with_team(&team);
        encode(&view, &Tables::for_format(game.battle.format()), t, &self.hist)
    }
}

#[cfg(feature = "python")]
impl PyBattle {
    /// `side`'s observation. `sheets`: both players accepted open team sheets.
    pub(crate) fn vgc_observe(&self, side: SideId, t: &VgcTables, sheets: bool) -> Result<Obs, String> {
        let mut shown = Shown::new(&self.game, sheets);
        shown.sync(&self.game, t);
        Ok(shown.observe(&self.game, side, t))
    }
}

/// The active slot of a Pokémon as poke-env's `active_pokemon` has it: none once fainted.
fn live_slot(m: &pikapro_rl::encode::MonRef<'_>) -> Option<u8> {
    m.slot.filter(|_| !m.is_fainted())
}

/// The order of the tokens of a side: own rows in team order; foe rows as
/// `opponent_team` sorts them (team preview's species names).
fn foe_order(ctx: &ViewCtx<'_>, t: &VgcTables) -> [Option<usize>; 6] {
    let mut rows: Vec<(i64, usize)> = (0..6)
        .filter(|&r| ctx.mon(1, r).present())
        .map(|r| {
            let key = ctx.mon(1, r).details_species().map_or(i64::MAX, |s| t.species_key.get(s.index()).copied().unwrap_or(i64::MAX));
            (key, r)
        })
        .collect();
    rows.sort();
    let mut out = [None; 6];
    for (i, (_, r)) in rows.into_iter().enumerate() {
        out[i] = Some(r);
    }
    out
}

pub fn encode(view: &PlayerView<'_>, tables: &Tables, t: &VgcTables, hist: &History) -> Obs {
    let ctx = ViewCtx::new(view, tables);
    let mut o = Obs::default();
    let turn = view.turn();
    let preview = matches!(view.own.request, OwnRequest::TeamPreview { .. });
    let own_order: [Option<usize>; 6] = std::array::from_fn(|r| ctx.mon(0, r).present().then_some(r));
    let foe_order = foe_order(&ctx, t);
    let orders = [own_order, foe_order];

    // Token of each active slot, per side.
    let mut token_of_slot = [[-1i64; MAX_ACTIVE]; 2];
    for side in 0..2 {
        for (k, row) in orders[side].iter().enumerate() {
            if let Some(r) = row
                && let Some(s) = live_slot(ctx.mon(side, *r))
            {
                token_of_slot[side][s as usize] = (side * 6 + k) as i64;
            }
        }
    }

    for side in 0..2 {
        let foe = 1 - side;
        // The foes in front: their types (ours) and alive flags.
        let mut foes: [(Option<(usize, Option<usize>)>, bool, bool); 2] = [(None, false, false); 2];
        for s in 0..2 {
            if let Some(m) = ctx.active_in(foe, s).filter(|m| !m.is_fainted()) {
                let ty = m.types(tables).and_then(|ty| {
                    let a = t.our_type(ty.set.primary)?;
                    Some((a, ty.set.secondary.and_then(|b| t.our_type(b))))
                });
                foes[s] = (ty, true, !m.is_fainted());
            }
        }
        for (k, row) in orders[side].iter().enumerate() {
            let Some(r) = *row else { continue };
            let m = ctx.mon(side, r);
            let tok = side * 6 + k;
            let is_own = side == 0;
            // poke-env: the species its details show (a temporary forme, as Aegislash's
            // Blade Forme, changes the base stats only)
            let species = m.species();
            // a foe: the species of its first switch-in, see History::shown
            // (with Open Team Sheets poke-env made it from the sheet: the sheet's species,
            // which can differ from the details, as Greninja-Bond's)
            let shown = if is_own {
                None
            } else {
                m.sheet.map(|e| e.species).or(hist.shown[view.me.foe().index()][usize::from(m.row).min(5)])
            };
            let details = shown.or(m.details_species()).or(species);
            o.species[tok] = details.map_or(UNK, |s| t.species_vocab.get(s.index()).copied().unwrap_or(UNK));
            let item = m.item();
            // poke-env: an own Pokémon's item is the request's ("" for none); a foe's is
            // unknown unless known, also once lost (end_item sets None).
            let (item_known, no_item, item_id) = match item {
                ItemState::Known(i) => (true, false, t.item_vocab.get(i.index()).copied().unwrap_or(UNK)),
                ItemState::NoItem | ItemState::Gone { .. } if is_own => (true, true, PAD),
                _ => (false, false, UNK),
            };
            o.items[tok] = item_id;
            let ability = m.ability();
            let ability_known = matches!(ability, AbilityState::Known(_));
            o.abilities[tok] = match ability {
                AbilityState::Known(a) => t.ability_vocab.get(a.index()).copied().unwrap_or(UNK),
                _ => UNK,
            };
            if let Some(i) = m.tera_type(tables).and_then(|ty| t.our_type(ty)) {
                o.tera[tok] = if m.terastallized() {
                    -(i as i64 + 1)
                } else if ctx.sides[side].tera_used {
                    0
                } else {
                    i as i64 + 1
                };
            }
            let seen = is_own || m.is_revealed();
            let revealed = m.is_revealed();
            let brought = if is_own { m.brought } else { seen };
            let f = &mut o.mon_x[tok];
            f[0] = flag(is_own);
            f[1] = 1.0;
            let fainted = m.is_fainted();
            let slot = live_slot(m);
            f[2] = flag(slot.is_some());
            f[3] = flag(slot == Some(0));
            f[4] = flag(slot == Some(1));
            f[5] = flag(fainted);
            f[6] = if seen { m.hp_frac() } else { 1.0 };
            f[7] = flag(revealed);
            f[8] = flag(brought);
            f[9] = f32::from(m.level()) / 100.0;
            f[10 + status_index(m.status(), fainted)] = 1.0;
            let abs = if is_own { view.me } else { view.me.foe() };
            let public_row = if is_own { view.own_row(m.row) } else { Some(m.row) };
            let av = if fainted { public_row.and_then(|r| hist.fainted(abs, r, view.public)) } else { m.active };
            let boosts = av.map_or([0; 7], |a| a.boosts);
            for i in 0..7 {
                f[18 + i] = f32::from(boosts[i]) / 6.0;
            }
            // poke-env keeps a fainted Pokémon's Transform (a Ditto's types are its
            // target's), not a type change (Double Shock): from the slot's last record
            let types = if fainted && av.is_some_and(|a| a.transformed.is_some()) {
                let mut last = m.clone();
                last.active = av;
                last.types(tables)
            } else {
                m.types(tables)
            };
            let mut user_types = [None, None];
            if let Some(ty) = types {
                user_types[0] = t.our_type(ty.set.primary);
                user_types[1] = ty.set.secondary.and_then(|b| t.our_type(b));
                for x in user_types.into_iter().flatten() {
                    f[25 + x] = 1.0;
                }
                if let Some(x) = ty.added.and_then(|b| t.our_type(b)) {
                    f[25 + x] = 1.0;
                }
            }
            // poke-env: a transformed Pokémon's target's, else the last forme shown
            let transformed = m.active.is_some_and(|a| a.transformed.is_some());
            let base_species = if transformed {
                species
            } else {
                hist.forme[abs.index()][usize::from(m.row).min(5)].or(species)
            };
            if let Some(s) = base_species
                && let Some(b) = t.species_base.get(s.index())
            {
                f[45..51].copy_from_slice(b);
            }
            if is_own && let Some(mut st) = m.exact_stats() {
                if m.hp().1 > 0 {
                    st[0] = m.hp().1; // Terapagos's Stellar Form gains HP
                }
                for i in 0..6 {
                    f[51 + i] = f32::from(st[i]) / 250.0;
                }
                f[57] = 1.0;
            }
            if let Some(a) = av {
                let reset = hist.stall_reset[abs.index()][usize::from(m.row).min(5)];
                f[119] = if reset { 0.0 } else { f32::from(a.counters.protect_chain.min(3)) / 3.0 };
                f[120] = flag(a.turns_active == 1);
            }
            {
                let id = usize::from(m.row).min(5);
                f[121] = flag(hist.recharge[abs.index()][id]);
                f[122] = flag(hist.preparing[abs.index()][id]);
            }
            if let Some(a) = m.active.filter(|_| !fainted) {
                for &(bit, e) in VOLATILE_EFFECTS {
                    if a.volatiles.has(bit) {
                        f[58 + e] = 1.0;
                    }
                }
                if a.volatiles.has(PublicVolatiles::PERISH_SONG) {
                    // poke-env adds each count it is shown and drops none until the mon
                    // leaves: perish2 also keeps perish3. The count is 0 from the silent
                    // start until the first upkeep, which poke-env reads as perish3 (a
                    // living mon never shows perish0: it faints at once).
                    let c = match a.counters.perish { 0 => 3, n => usize::from(n.min(3)) };
                    for k in c..=3 {
                        f[58 + fx::PERISH0 + k] = 1.0;
                    }
                }
                // poke-env names a partial trap by its move: of ours only Infestation
                if a.partial_trap.is_some_and(|(_, _, mv)| mv.index() == t.infestation) {
                    f[58 + fx::INFESTATION] = 1.0;
                }
                // the single-turn effects as poke-env keeps them (History::single)
                let single = hist.single[abs.index()][usize::from(m.row).min(5)];
                for k in 0..64 {
                    if single >> k & 1 == 1 && 58 + k < 58 + N_EFFECTS {
                        f[58 + k] = 1.0;
                    }
                }
                if a.volatiles.has(PublicVolatiles::PARADOX_BOOST) {
                    let quark = matches!(ability, AbilityState::Known(x) if x.index() == t.quark_drive);
                    f[58 + if quark { fx::QUARK_DRIVE } else { fx::PROTOSYNTHESIS }] = 1.0;
                }
            }
            f[123] = flag(details.is_some_and(|s| t.species_mega.get(s.index()).copied().unwrap_or(false)));
            f[124] = flag(matches!(item, ItemState::Known(i) if t.item_stone.get(i.index()).copied().unwrap_or(false)));
            f[125] = flag(item_known);
            f[126] = flag(no_item);
            f[127] = flag(ability_known);
            let moves = m.moves();
            let known: Vec<MoveId> = moves.iter().filter_map(|mi| mi.slot.id()).collect();
            f[128] = known.len().min(4) as f32 / 4.0;
            for (j, mi) in moves.iter().enumerate() {
                let Some(id) = mi.slot.id() else { continue };
                let i = id.index();
                o.moves[tok][j] = t.move_vocab.get(i).copied().unwrap_or(UNK);
                let x = &mut o.move_x[tok][j];
                if let (Some(h), Some(tl)) = (t.move_head.get(i), t.move_tail.get(i)) {
                    x[..HEAD_F].copy_from_slice(h);
                    // poke-env: PP left counted down from 8/5 of the base PP, a use at a time (two under Pressure)
                    let max = t.move_maxpp.get(i).copied().unwrap_or(0.0);
                    x[HEAD_F] = if max > 0.0 { (max - f32::from(mi.pp_spent)).max(0.0) / max } else { 1.0 };
                    x[HEAD_F + 1..HEAD_F + 1 + TAIL_F].copy_from_slice(tl);
                }
                let mt = t.move_type.get(i).copied().unwrap_or(-1);
                let status = t.move_status.get(i).copied().unwrap_or(true);
                let base = HEAD_F + 1 + TAIL_F;
                x[base] = flag(mt >= 0 && user_types.contains(&Some(mt as usize)));
                for s in 0..2 {
                    let (ty, here, alive) = foes[s];
                    x[base + 1 + s] = match ty {
                        Some((a, b)) if here && !status && mt >= 0 => t.eff(mt as usize, a, b),
                        _ => 0.0,
                    };
                    x[base + 3 + s] = flag(alive);
                }
                if let Some(ex) = t.move_extra.get(i) {
                    x[base + 5..base + 5 + EXTRA_F].copy_from_slice(ex);
                }
            }
            o.present[tok] = true;
        }
    }

    o.own_active_idx = [token_of_slot[0][0], token_of_slot[0][1]];
    o.target_idx = [token_of_slot[0][1], token_of_slot[0][0], -1, token_of_slot[1][0], token_of_slot[1][1]];

    field(&ctx, view, &mut o.field_x, turn, preview, hist);
    if !preview {
        for pos in 0..2 {
            o.mask[pos] = mask(&ctx, view, pos, t);
        }
    }
    for (k, row) in own_order.iter().enumerate() {
        if let Some(r) = row {
            o.switch_pos[k] = ctx.mon(0, *r).team_pos.map_or(0, |p| i64::from(p) + 1);
        }
    }
    for pos in 0..2 {
        let (Some(me), Some(req)) = (ctx.active_in(0, pos), view.own.active[pos].as_ref()) else { continue };
        o.locked[pos] = !matches!(req.moves, OwnMoves::Moves(_));
        if let OwnMoves::Moves(list) = &req.moves {
            for (j, k) in me.moves().iter().enumerate().take(N_MOVES) {
                if let Some(id) = k.slot.id() {
                    let slot = list.iter().position(|om| om.id == id);
                    o.move_slot[pos][j] = slot.map_or(0, |x| x as i64 + 1);
                    let me_t: i64 = if pos == 0 { -1 } else { -2 };
                    o.default_target[pos][j] = match slot.map(|x| list[x].target) {
                        Some(MoveTarget::AdjacentAllyOrSelf) => me_t,
                        Some(MoveTarget::AdjacentAlly) => -3 - me_t,
                        Some(MoveTarget::Normal | MoveTarget::Any | MoveTarget::AdjacentFoe) => 1,
                        _ => 0,
                    };
                }
            }
        }
    }
    let n_own = own_order.iter().filter(|r| r.is_some()).count();
    for i in 0..n_own.min(6) {
        o.preview_mask[i] = true;
    }
    o
}

fn field(ctx: &ViewCtx<'_>, view: &PlayerView<'_>, fx: &mut [f32; FIELD_F], turn: u16, preview: bool, hist: &History) {
    let f = view.field();
    use pikapro::state::Weather as W;
    // poke-env's Weather order: UNKNOWN, DESOLATELAND, DELTASTREAM, HAIL, PRIMORDIALSEA, RAINDANCE, SANDSTORM, SNOWSCAPE, SUNNYDAY
    let w = f.weather.map_or(0, |w| match w {
        W::HarshSun => 2,
        W::StrongWinds => 3,
        W::HeavyRain => 5,
        W::Rain => 6,
        W::Sand => 7,
        W::Snow => 8,
        W::Sun => 9,
    });
    fx[w] = 1.0;
    if f.weather.is_some() {
        fx[10] = f32::from(turn.saturating_sub(hist.weather_start).min(8)) / 8.0;
    }
    // FIELDS: UNKNOWN, ELECTRIC_TERRAIN, FAIRY_LOCK, GRASSY_TERRAIN, GRAVITY, HEAL_BLOCK, MAGIC_ROOM,
    // MISTY_TERRAIN, MUD_SPORT, MUD_SPOT, NEUTRALIZING_GAS, PSYCHIC_TERRAIN, TRICK_ROOM, WATER_SPORT, WONDER_ROOM
    use pikapro::state::Terrain as T;
    if let Some(tr) = f.terrain {
        fx[11 + match tr {
            T::Electric => 1,
            T::Grassy => 3,
            T::Misty => 7,
            T::Psychic => 11,
        }] = 1.0;
    }
    fx[11 + 2] = flag(f.fairy_lock);
    fx[11 + 4] = flag(f.gravity.is_some());
    fx[11 + 6] = flag(f.magic_room.is_some());
    fx[11 + 12] = flag(f.trick_room.is_some());
    fx[11 + 14] = flag(f.wonder_room.is_some());
    if f.trick_room.is_some() {
        fx[26] = f32::from(turn.saturating_sub(hist.trick_room_start).min(5)) / 5.0;
    }
    side_features(ctx.sides[0], &mut fx[27..55], turn, &hist.side_start[view.me.index()]);
    side_features(ctx.sides[1], &mut fx[55..83], turn, &hist.side_start[view.me.foe().index()]);
    let own = &view.own;
    let can_mega = [0, 1].map(|s| {
        own.active[s].as_ref().is_some_and(|a| a.can_mega_evo) && ctx.active_in(0, s).is_some_and(|m| !m.is_fainted())
    });
    let force = match own.request {
        OwnRequest::ForceSwitch { slots } => [slots[0], slots[1]],
        _ => [false, false],
    };
    let own_alive = (0..6)
        .filter(|&r| {
            let m = ctx.mon(0, r);
            m.present() && m.brought && !m.is_fainted()
        })
        .count();
    let seen: Vec<usize> = (0..6).filter(|&r| ctx.mon(1, r).present() && ctx.mon(1, r).is_revealed()).collect();
    let opp_alive = seen.iter().filter(|&&r| !ctx.mon(1, r).is_fainted()).count() + 4usize.saturating_sub(seen.len());
    let tail = [
        f32::from(turn.min(20)) / 20.0,
        flag(preview),
        flag(can_mega[0]),
        flag(can_mega[1]),
        flag(ctx.sides[0].mega_used),
        flag(ctx.sides[1].mega_used),
        flag(force[0]),
        flag(force[1]),
        own_alive.min(4) as f32 / 4.0,
        opp_alive.min(4) as f32 / 4.0,
        flag((0..6).any(|r| ctx.mon(1, r).is_previewed())),
    ];
    fx[83..94].copy_from_slice(&tail);
}

/// One side's conditions: SIDE_CONDITIONS (24, poke-env's order) then the
/// elapsed turns of TAILWIND, REFLECT, LIGHT_SCREEN, AURORA_VEIL.
fn side_features(side: &pikapro_view::PublicSide, out: &mut [f32], turn: u16, start: &[u16; 16]) {
    use pikapro::state::SideCondition as S;
    // poke-env SideCondition positions.
    let pos = |c: S| -> usize {
        match c {
            S::AuroraVeil => 1,
            S::FirePledge => 3,
            S::GrassPledge => 9,
            S::LightScreen => 10,
            S::Mist => 13,
            S::QuickGuard => 14,
            S::Reflect => 15,
            S::Safeguard => 16,
            S::Spikes => 17,
            S::StealthRock => 18,
            S::StickyWeb => 19,
            S::Tailwind => 20,
            S::ToxicSpikes => 21,
            S::WaterPledge => 22,
            S::WideGuard => 23,
        }
    };
    for c in S::ALL {
        let v = side.condition(c);
        if v.layers == 0 && v.turns == 0 && !matches!(c, S::Spikes | S::ToxicSpikes) {
            // absent
            continue;
        }
        if matches!(c, S::Spikes | S::ToxicSpikes) {
            if v.layers > 0 {
                out[pos(c)] = f32::from(v.layers.min(3)) / 3.0;
            }
        } else {
            out[pos(c)] = 1.0;
        }
    }
    for (i, c) in [S::Tailwind, S::Reflect, S::LightScreen, S::AuroraVeil].into_iter().enumerate() {
        let v = side.condition(c);
        if v.layers > 0 || v.turns > 0 {
            out[N_SIDE_CONDITIONS + i] = f32::from(turn.saturating_sub(start[c as usize]).min(8)) / 8.0;
        }
    }
}

/// poke-env's `DoublesEnv.get_action_mask_individual` for slot `pos`.
fn mask(ctx: &ViewCtx<'_>, view: &PlayerView<'_>, pos: usize, ctx_t: &VgcTables) -> [bool; N_ACTIONS] {
    let m = [false; N_ACTIONS];
    let own = &view.own;
    let trapped = own.active[pos].as_ref().is_some_and(|a| a.trapped);
    // Switches: own tokens (team order) that are benched, alive and in the battle.
    let switchable = |r: usize| {
        let x = ctx.mon(0, r);
        x.own_mon.is_some() && x.slot.is_none() && !x.is_fainted()
    };
    let switch_space: Vec<usize> = if trapped { vec![] } else { (0..6).filter(|&r| switchable(r)).map(|r| r + 1).collect() };
    let mut actions: Vec<usize> = Vec::new();
    match own.request {
        OwnRequest::Wait | OwnRequest::TeamPreview { .. } => actions.push(0),
        OwnRequest::ForceSwitch { slots } => {
            if !slots[pos] {
                actions.push(0);
            } else if slots[0] && slots[1] && switch_space.len() == 1 {
                actions.extend(&switch_space);
                actions.push(0);
            } else {
                actions.extend(&switch_space);
            }
        }
        OwnRequest::Move => {
            let Some(me) = ctx.active_in(0, pos).filter(|m| !m.is_fainted()) else {
                actions.extend(&switch_space);
                return finish(m, actions);
            };
            if me.own_mon.is_some_and(|o| o.commanding) {
                // poke-env: a commanding Tatsugiri has no moves (and can't switch)
                return finish(m, actions);
            }
            actions.extend(&switch_space);
            let present = [
                true,
                ctx.active_in(0, 1 - pos).is_some(),
                true,
                ctx.active_in(1, 0).is_some(),
                ctx.active_in(1, 1).is_some(),
            ];
            // Showdown target number + 2 of a position: 0 none, 1 ally, 2 self, 3 foe a, 4 foe b.
            let self_t: i64 = if pos == 0 { -1 } else { -2 };
            let ally_t: i64 = -3 - self_t;
            let to_index = |p: u8| -> i64 {
                match p {
                    0 => 0,
                    1 => ally_t,
                    2 => self_t,
                    3 => 1,
                    _ => 2,
                }
            };
            let mut move_space: Vec<usize> = Vec::new();
            let ghost = me.types(ctx.tables).is_some_and(|ty| ty.set.primary == Type::Ghost || ty.set.secondary == Some(Type::Ghost));
            let heal_blocked = me.active.is_some_and(|a| a.volatiles.has(PublicVolatiles::HEAL_BLOCK));
            let req = own.active[pos].as_ref();
            match req.map(|a| &a.moves) {
                Some(OwnMoves::Moves(list)) => {
                    let known = me.moves();
                    for (i, k) in known.iter().enumerate().take(4) {
                        let Some(id) = k.slot.id() else { continue };
                        if !list.iter().any(|om| om.id == id && !om.disabled) {
                            continue;
                        }
                        // poke-env reads the target of its own move object: its data's, not the request's
                        // and its special cases (get_possible_showdown_targets): Curse by a
                        // non-Ghost takes no target; Pollen Puff under Heal Block only foes
                        let slots = if id.index() == ctx_t.curse && !ghost {
                            &[0u8][..]
                        } else if id.index() == ctx_t.pollen_puff && heal_blocked {
                            &[3u8, 4][..]
                        } else if id == pikapro_data::gen9::moves::TERA_STARSTORM
                            && me.species() == Some(pikapro_data::gen9::species::TERAPAGOS_STELLAR)
                        {
                            &[0u8][..]
                        } else {
                            data_target_slots(ctx_t.move_target.get(id.index()).copied().unwrap_or(-1))
                        };
                        for &p in slots {
                            if present[p as usize] {
                                move_space.push((7 + 5 * i as i64 + to_index(p) + 2) as usize);
                            }
                        }
                    }
                }
                Some(OwnMoves::Locked(id)) => {
                    // poke-env: the one available move, at index 0 when it isn't among the known moves
                    let known = me.moves();
                    let i = known.iter().take(4).position(|k| k.slot.id() == Some(*id)).unwrap_or(0);
                    for &p in target_slots(ctx.tables.dex.move_(*id).target) {
                        if present[p as usize] {
                            move_space.push((7 + 5 * i as i64 + to_index(p) + 2) as usize);
                        }
                    }
                }
                _ => move_space.push(9),
            }
            let can_mega = req.is_some_and(|a| a.can_mega_evo);
            let mega: Vec<usize> = if can_mega { move_space.iter().map(|a| a + 20).collect() } else { vec![] };
            if req.is_some_and(|a| a.can_terastallize.is_some()) {
                actions.extend(move_space.iter().map(|a| a + 80));
            }
            actions.extend(move_space);
            actions.extend(mega);
        }
    }
    finish(m, actions)
}

fn finish(mut m: [bool; N_ACTIONS], actions: Vec<usize>) -> [bool; N_ACTIONS] {
    if actions.is_empty() {
        m[0] = true;
    }
    for a in actions {
        if a < N_ACTIONS {
            m[a] = true;
        }
    }
    m
}

#[cfg(feature = "python")]
/// The observation as numpy arrays, keyed as `encode_battle`'s dict.
pub(crate) fn obs_dict<'py>(py: Python<'py>, o: &Obs) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("species", PyArray1::from_slice(py, &o.species))?;
    d.set_item("items", PyArray1::from_slice(py, &o.items))?;
    d.set_item("abilities", PyArray1::from_slice(py, &o.abilities))?;
    d.set_item("moves", PyArray2::from_vec2(py, &o.moves.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?)?;
    d.set_item("mon_x", PyArray2::from_vec2(py, &o.mon_x.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?)?;
    d.set_item(
        "move_x",
        PyArray3::from_vec3(
            py,
            &o.move_x.iter().map(|t| t.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        )?,
    )?;
    d.set_item("field_x", PyArray1::from_slice(py, &o.field_x))?;
    d.set_item("present", PyArray1::from_slice(py, &o.present))?;
    d.set_item("own_active_idx", PyArray1::from_slice(py, &o.own_active_idx))?;
    d.set_item("target_idx", PyArray1::from_slice(py, &o.target_idx))?;
    d.set_item("mask", PyArray2::from_vec2(py, &o.mask.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?)?;
    d.set_item("preview_mask", PyArray1::from_slice(py, &o.preview_mask))?;
    d.set_item("_switch_pos", PyArray1::from_slice(py, &o.switch_pos))?;
    d.set_item("_tera", PyArray1::from_slice(py, &o.tera))?;
    d.set_item("_locked", PyArray1::from_slice(py, &o.locked))?;
    d.set_item("_default_target", PyArray2::from_vec2(py, &o.default_target.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?)?;
    d.set_item("_move_slot", PyArray2::from_vec2(py, &o.move_slot.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?)?;
    Ok(d)
}

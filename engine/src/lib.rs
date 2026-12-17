//! vgcsim: the start of a Rust battle engine for Pokémon Champions VGC (Reg M-D).
//!
//! Status: on hold. Only the data layer exists (`dex`): it loads the species,
//! moves, items, abilities, natures and type chart that
//! `scripts/gen_engine_data.js` exports from Showdown's Champions dex, and maps
//! the effects Showdown implements in code to enums the battle code would
//! implement. The plan is to use pikapro (MIT, Showdown-exact) instead, if it
//! can be built here; this crate is kept in case it cannot.

pub mod dex;

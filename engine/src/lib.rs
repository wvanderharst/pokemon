//! vgcsim: the start of a Rust battle engine for Pokémon Champions VGC (Reg M-D).
//!
//! Status: on hold. Only the data layer exists (`dex`): it loads the species,
//! moves, items, abilities, natures and type chart that
//! `scripts/gen_engine_data.js` exports from Showdown's Champions dex, and maps
//! the effects Showdown implements in code to enums the battle code would
//! implement. The bot trains on pikapro (MIT, Showdown-exact) instead; this
//! crate is a starting point for an engine of our own (one on the GPU, say).

pub mod dex;

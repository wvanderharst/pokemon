# vgcsim (on hold)

The start of a Rust battle engine for Pokémon Champions VGC Reg M-D: so far the data
layer only (`src/dex.rs`), loading what `scripts/gen_engine_data.js` exports from
Showdown's Champions dex.

The plan is to train on [pikapro](https://github.com/spedr/pikapro-engine) instead
(MIT, ported from Showdown and checked against it, about 20,000 Champions VGC battles a
second per thread, with a Python `VecEnv`). This crate is kept in case pikapro cannot be
used.

```bash
node ../scripts/gen_engine_data.js $SHOWDOWN_DIR gen9championsvgc2026regmd ../data/teams_regmd.packed data
cargo test --release
```

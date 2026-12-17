# vgcsim (on hold)

The start of a Rust battle engine for Pokémon Champions VGC Reg M-D: so far the data
layer only (`src/dex.rs`), loading what `scripts/gen_engine_data.js` exports from
Showdown's Champions dex.

The bot trains on [pikapro](https://github.com/spedr/pikapro-engine) instead (MIT,
ported from Showdown and checked against it, about 20,000 Champions VGC battles a second
per thread; see `vgcbot/sim.py`). This crate is kept as a starting point for an engine
of our own, for instance one that runs on the GPU.

```bash
node ../scripts/gen_engine_data.js $SHOWDOWN_DIR gen9championsvgc2026regmd ../data/teams_regmd.packed data
cargo test --release
```

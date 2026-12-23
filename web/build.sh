#!/bin/sh
# Builds the web board's engine: web/board/engine.wasm.txt (base64, for the page to load as text).
set -e
cd "$(dirname "$0")/engine"
rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}" cargo build --release --target wasm32-unknown-unknown
base64 -w0 "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/board_engine.wasm" > ../board/engine.wasm.txt

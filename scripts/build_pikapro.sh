#!/usr/bin/env bash
# Builds pikapro with vgcbot's observation in Rust (rust/vgcbot_obs.rs) and installs
# it into the virtual environment, over the pikapro from PyPI.
#
# The bot then reads its observation straight from the engine (vgcbot/fast.py):
# no poke-env battle to keep in sync and no Python per Pokémon, about 20x less
# work per decision outside the network. Without it everything still works, on
# the Python encoder (vgcbot/encoder.py); the two agree (tests/test_fast.py).
#
# Needs Rust (https://rustup.rs: curl https://sh.rustup.rs -sSf | sh) and a C
# compiler; takes a few minutes the first time.
#
#   bash scripts/build_pikapro.sh            # into .venv
#   PYTHON=/path/to/python bash scripts/build_pikapro.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

PIKAPRO_COMMIT=bd86e07  # pikapro 0.3.0 + Showdown's Champions changes up to 7aa073f
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
SRC=${PIKAPRO_SRC:-$ROOT/.pikapro-src}

command -v cargo >/dev/null || { echo "Rust is needed: https://rustup.rs (then open a new shell)"; exit 1; }
[ -x "$PYTHON" ] || { echo "no Python at $PYTHON (run setup.sh first, or set PYTHON)"; exit 1; }

if [ ! -d "$SRC/.git" ]; then
  git clone https://github.com/spedr/pikapro-engine.git "$SRC"
fi
(
  cd "$SRC"
  git fetch -q origin 2>/dev/null || true
  git checkout -q -f "$PIKAPRO_COMMIT"
  git apply "$ROOT/rust/pikapro-py.patch"
  cp "$ROOT/rust/vgcbot_obs.rs" "$ROOT/rust/vgcbot_belief.rs" crates/pikapro-py/src/
)
"$PYTHON" -m pip install -q "maturin>=1.9.4,<2"
rm -rf "$SRC/wheels"
(cd "$SRC/crates/pikapro-py" && "$PYTHON" -m maturin build --release -q -i "$PYTHON" -o "$SRC/wheels")
"$PYTHON" -m pip install -q --force-reinstall --no-deps "$SRC"/wheels/pikapro-*.whl
"$PYTHON" -c "from vgcbot import fast; assert fast.available(), 'build has no vgc_obs'; fast.tables(); print('pikapro with vgcbot observation: ok')"

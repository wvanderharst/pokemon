#!/usr/bin/env bash
# Sets up the VGC bot on a fresh Linux machine (a GPU box or a laptop):
#   - a Python virtual environment in vgc_bot/.venv with torch, poke-env and
#     pikapro (the Rust battle engine training runs on)
#   - Pokémon Showdown at a pinned commit, built, in vgc_bot/pokemon-showdown:
#     only needed to play on a server, to check results on Showdown itself and
#     to regenerate the team pool (SKIP_SHOWDOWN=1 bash setup.sh leaves it out)
# Needs: git, Python 3.10+, and for Showdown Node.js 18+ (with npm).
#
#   bash setup.sh
#   source .venv/bin/activate
#   python -m pytest            # unit tests, pikapro battles (and Showdown battles if a server runs)
set -euo pipefail
cd "$(dirname "$0")"

SHOWDOWN_COMMIT=71f3f3178ae50583272f9686a29c6c3a877f3e6f  # 2026-12-16, Champions Reg M-D

command -v python3 >/dev/null || { echo "Python 3.10+ is needed"; exit 1; }

if [ "${SKIP_SHOWDOWN:-0}" != "1" ]; then
  command -v node >/dev/null || { echo "Node.js 18+ is needed for Showdown (https://nodejs.org), or run with SKIP_SHOWDOWN=1"; exit 1; }
  if [ ! -d pokemon-showdown ]; then
    git clone https://github.com/smogon/pokemon-showdown.git pokemon-showdown
  fi
  (
    cd pokemon-showdown
    git fetch --depth 1 origin "$SHOWDOWN_COMMIT" 2>/dev/null || git fetch origin
    git checkout -q "$SHOWDOWN_COMMIT"
    npm install --no-audit --no-fund
    node build
  )
fi

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# Team pool and vocabularies are committed; regenerate them for another format:
#   node scripts/gen_teams.js pokemon-showdown gen9championsvgc2026regmd \
#        gen9championsrandomdoublesbattle 300 1 packed > data/teams_regmd.packed
#   node scripts/gen_vocab.js pokemon-showdown > data/vocab.json

.venv/bin/python - <<'EOF'
import pikapro, torch
print("pikapro", pikapro.__version__, "| torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
EOF
echo "Ready. Activate with: source .venv/bin/activate"

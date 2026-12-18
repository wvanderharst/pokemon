#!/usr/bin/env bash
# Sets up the VGC bot on a fresh Linux machine (a GPU box or a laptop):
#   - a Python virtual environment in .venv (in this folder) with torch, poke-env and
#     pikapro (the Rust battle engine training runs on)
#   - Pokémon Showdown at a pinned commit, built, in pokemon-showdown/ (in this folder):
#     only needed to play on a server, to check results on Showdown itself and
#     to regenerate the team pool (SKIP_SHOWDOWN=1 bash setup.sh leaves it out)
# Needs: git, Python 3.10+, and for Showdown Node.js 22.18+ (with npm).
#
#   bash setup.sh
#   source .venv/bin/activate
#   python -m pytest            # unit tests, pikapro battles (and Showdown battles if a server runs)
set -euo pipefail
cd "$(dirname "$0")"

SHOWDOWN_COMMIT=71f3f3178ae50583272f9686a29c6c3a877f3e6f  # 2026-12-16, Champions Reg M-D

command -v python3 >/dev/null || { echo "Python 3.10+ is needed"; exit 1; }

if [ "${SKIP_SHOWDOWN:-0}" != "1" ]; then
  command -v node >/dev/null || { echo "Node.js 22.18+ is needed for Showdown (https://nodejs.org), or run with SKIP_SHOWDOWN=1"; exit 1; }
  node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 22 || (a === 22 && b >= 18) ? 0 : 1)' \
    || { echo "Showdown needs Node.js 22.18+, this is $(node --version) (https://nodejs.org)"; exit 1; }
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
# Older NVIDIA GPUs: current torch builds (CUDA 13) start at the RTX 20-series and T4.
# For a GTX 10-series (Pascal) or older card, TORCH_CUDA=cu126 bash setup.sh installs
# torch 2.14 from the CUDA 12.6 index, the last prebuilt torch with kernels for it.
# Only playing, no NVIDIA GPU: TORCH_CUDA=cpu bash setup.sh gets the CPU-only torch
# (a few hundred MB instead of about 3 GB of CUDA libraries).
if [ "${TORCH_CUDA:-}" = "cpu" ]; then
  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
elif [ -n "${TORCH_CUDA:-}" ]; then
  .venv/bin/pip install "torch==${TORCH_VERSION:-2.14.*}" --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
fi
.venv/bin/pip install -r requirements.txt

# pikapro with the bot's observation in Rust (much less CPU per decision), when Rust is
# installed; without it the Python encoder does the same job, slower. NO_FAST=1 skips it.
if [ "${NO_FAST:-0}" != "1" ]; then
  if command -v cargo >/dev/null; then
    bash scripts/build_pikapro.sh || echo "pikapro build failed: using the Python encoder"
  else
    echo "No Rust (https://rustup.rs): using the Python encoder. Later: bash scripts/build_pikapro.sh"
  fi
fi

# Team pool and vocabularies are committed; regenerate them for another format:
#   node scripts/gen_teams.js pokemon-showdown gen9championsvgc2026regmd \
#        gen9championsrandomdoublesbattle 300 1 packed > data/teams_regmd.packed
#   node scripts/gen_vocab.js pokemon-showdown > data/vocab.json

.venv/bin/python - <<'EOF'
import pikapro, torch
from vgcbot.amp import cuda_bf16
from vgcbot.arena import cuda_unsupported
from vgcbot import fast
print("pikapro", pikapro.__version__, "(Rust observation)" if fast.available() else "(Python encoder)", "| torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
if torch.cuda.is_available():
    why = cuda_unsupported()
    print("GPU: " + (why if why else "usable" + (", bf16" if cuda_bf16() else ", fp32 (no native bf16)")))
EOF
echo "Ready. Activate with: source .venv/bin/activate"

#!/usr/bin/env bash
# One-shot setup: Python venv + inference stack + vendored llama.cpp.
# Safe to re-run; it will reuse an existing .venv and an existing llama.cpp build.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO_ROOT/.venv"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_FLAVOR="auto"       # auto | cuda | cpu — selects the torch wheel index
EXTRAS="dev"              # always-installed extras (comma-separated)
SKIP_LLAMA=0
SKIP_PYTHON=0
SKIP_UI=0
LLAMA_ARGS=()

usage() {
  cat <<'EOF'
Usage: scripts/install.sh [options]

  --cpu               CPU-only: install CPU torch wheels and build llama.cpp without CUDA
  --with-audio        Also install audio deps (soundfile, librosa) for speech-in models
  --with-video        Also install video deps (av) for video-in models
  --with-quant        Also install bitsandbytes for on-the-fly quantization
  --all-extras        Shorthand for --with-audio --with-video --with-quant
  --skip-llama        Don't build llama.cpp (transformers backend only)
  --skip-python       Don't touch the venv (rebuild llama.cpp only)
  --skip-ui           Don't build the web UI
  --python BIN        Interpreter to build the venv from (default: python3)
  --jobs N            Parallel jobs for the llama.cpp build
  --clean-llama       Wipe the llama.cpp build directory first
  -h, --help          Show this help
EOF
}

add_extra() { EXTRAS="$EXTRAS,$1"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu)         TORCH_FLAVOR="cpu"; LLAMA_ARGS+=(--cpu); shift ;;
    --with-audio)  add_extra audio; shift ;;
    --with-video)  add_extra video; shift ;;
    --with-quant)  add_extra quant; shift ;;
    --all-extras)  add_extra audio; add_extra video; add_extra quant; shift ;;
    --skip-llama)  SKIP_LLAMA=1; shift ;;
    --skip-python) SKIP_PYTHON=1; shift ;;
    --skip-ui)     SKIP_UI=1; shift ;;
    --python)      PYTHON_BIN="$2"; shift 2 ;;
    --jobs)        LLAMA_ARGS+=(--jobs "$2"); shift 2 ;;
    --clean-llama) LLAMA_ARGS+=(--clean); shift ;;
    -h|--help)     usage; exit 0 ;;
    *) echo "install.sh: unknown option '$1'" >&2; usage >&2; exit 1 ;;
  esac
done

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# --- python ------------------------------------------------------------------

if [[ "$SKIP_PYTHON" == "0" ]]; then
  command -v "$PYTHON_BIN" >/dev/null || die "'$PYTHON_BIN' not found; pass --python /path/to/python3"

  "$PYTHON_BIN" - <<'PY' || die "Python 3.10+ is required"
import sys
sys.exit(0 if sys.version_info >= (3, 10) else 1)
PY

  if [[ ! -x "$VENV/bin/python" ]]; then
    log "Creating venv at $VENV ($("$PYTHON_BIN" --version))"
    "$PYTHON_BIN" -m venv "$VENV"
  else
    log "Reusing existing venv at $VENV"
  fi

  PIP=("$VENV/bin/python" -m pip)

  log "Upgrading pip toolchain"
  "${PIP[@]}" install --quiet --upgrade pip setuptools wheel

  # torch first, from the right wheel index. The default PyPI Linux wheel is
  # already CUDA-enabled and ships its own CUDA runtime, so it does not care
  # what the system nvcc version is — only the driver matters.
  if [[ "$TORCH_FLAVOR" == "cpu" ]]; then
    log "Installing torch (CPU wheels)"
    "${PIP[@]}" install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  else
    log "Installing torch (default CUDA wheels)"
    "${PIP[@]}" install torch torchvision
  fi

  log "Installing llm-workshop (extras: $EXTRAS)"
  "${PIP[@]}" install -e "$REPO_ROOT[$EXTRAS]"
fi

# --- llama.cpp ---------------------------------------------------------------

if [[ "$SKIP_LLAMA" == "0" ]]; then
  "$REPO_ROOT/scripts/build-llama.sh" ${LLAMA_ARGS[@]+"${LLAMA_ARGS[@]}"}
fi

# --- web ui ------------------------------------------------------------------

if [[ "$SKIP_UI" == "0" ]]; then
  if command -v npm >/dev/null; then
    "$REPO_ROOT/scripts/build-ui.sh"
  else
    # Not fatal: the API and the CLI are fully usable without it.
    log "npm not found — skipping the web UI (install Node 20+, then scripts/build-ui.sh)"
  fi
fi

# --- done --------------------------------------------------------------------

cat <<EOF

$(log "Setup complete")

    source .venv/bin/activate
    llm-workshop doctor        # verify torch, GPUs, transformers, llama.cpp
    llm-workshop serve         # http://127.0.0.1:8000

EOF

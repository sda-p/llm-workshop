#!/usr/bin/env bash
# Build the vendored llama.cpp and install its binaries into .llama/.
#
# We drive llama.cpp through its own `llama-server` binary over HTTP rather than
# through Python bindings: the bindings lag upstream badly, and the server is
# where multimodal (--mmproj) and the /tokenize, /detokenize, /completions
# endpoints we need for raw-context and token-ID inspection actually live.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SRC="$REPO_ROOT/vendor/llama.cpp"
BUILD_DIR="$LLAMA_SRC/build"
PREFIX="$REPO_ROOT/.llama"

BACKEND="auto"   # auto | cuda | cpu
JOBS="$(nproc 2>/dev/null || echo 4)"
CLEAN=0

usage() {
  cat <<'EOF'
Usage: scripts/build-llama.sh [options]

  --cuda          Force a CUDA build (fail if the toolchain is unusable)
  --cpu           Force a CPU-only build
  --jobs N        Parallel build jobs (default: nproc)
  --clean         Wipe the build directory first
  -h, --help      Show this help

Extra cmake flags can be passed via LLAMA_CMAKE_ARGS, e.g.
  LLAMA_CMAKE_ARGS="-DGGML_VULKAN=ON" scripts/build-llama.sh --cpu
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda)  BACKEND="cuda"; shift ;;
    --cpu)   BACKEND="cpu";  shift ;;
    --jobs)  JOBS="$2";      shift 2 ;;
    --clean) CLEAN=1;        shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "build-llama.sh: unknown option '$1'" >&2; usage >&2; exit 1 ;;
  esac
done

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# --- source ------------------------------------------------------------------

if [[ ! -f "$LLAMA_SRC/CMakeLists.txt" ]]; then
  log "Fetching the llama.cpp submodule"
  git -C "$REPO_ROOT" submodule update --init --recursive vendor/llama.cpp
fi
[[ -f "$LLAMA_SRC/CMakeLists.txt" ]] || die "vendor/llama.cpp is empty; run: git submodule update --init"

command -v cmake >/dev/null || die "cmake not found (apt install cmake)"
command -v c++   >/dev/null || die "a C++ compiler not found (apt install build-essential)"

# --- CUDA host-compiler probe ------------------------------------------------
# Each CUDA release only accepts host compilers up to a given GCC major, and the
# system default is usually newer than nvcc allows (e.g. CUDA 12.0 caps out at
# GCC 12, but Ubuntu 24.04 defaults to GCC 13). Probe instead of hardcoding.
find_cuda_host_compiler() {
  local probe_dir tmp_cu candidate
  probe_dir="$(mktemp -d)"
  trap 'rm -rf "$probe_dir"' RETURN
  tmp_cu="$probe_dir/probe.cu"
  echo '__global__ void probe_kernel() {}' >"$tmp_cu"

  # "" means nvcc's default host compiler; prefer it, then walk GCC back.
  for candidate in "" g++-14 g++-13 g++-12 g++-11 g++-10; do
    if [[ -n "$candidate" ]] && ! command -v "$candidate" >/dev/null; then
      continue
    fi
    if [[ -z "$candidate" ]]; then
      nvcc -c "$tmp_cu" -o "$probe_dir/probe.o" >/dev/null 2>&1 && { echo ""; return 0; }
    else
      nvcc -ccbin "$(command -v "$candidate")" -c "$tmp_cu" -o "$probe_dir/probe.o" >/dev/null 2>&1 \
        && { command -v "$candidate"; return 0; }
    fi
  done
  return 1
}

# Ampere and friends: ask the driver what's actually installed rather than
# building every architecture under the sun (or trusting "native", which breaks
# in cross-compile and multi-GPU-generation setups).
detect_cuda_arch() {
  local caps
  caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
          | tr -d ' .' | sort -u | paste -sd';' -)"
  [[ -n "$caps" ]] && echo "$caps" || echo "native"
}

CMAKE_ARGS=(
  -S "$LLAMA_SRC"
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_TOOLS=ON
  -DLLAMA_BUILD_SERVER=ON
  # The tools link against split-out impl libs (libllama-server-impl.so &c.), and
  # cmake drops the build-tree RPATH on install, leaving binaries that cannot
  # find their own libraries. Bake the final RPATH in at link time instead:
  # cmake cannot *add* an RPATH entry to an ELF file that was linked without one,
  # so patching it during install fails outright. $ORIGIN/../lib resolves bin/ ->
  # lib/ in the install prefix, and $ORIGIN keeps the build tree runnable too
  # (there, the libs sit next to the binaries).
  -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib:$ORIGIN'
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
)

use_cuda=0
if [[ "$BACKEND" != "cpu" ]]; then
  if ! command -v nvcc >/dev/null; then
    if [[ "$BACKEND" == "cuda" ]]; then die "--cuda requested but nvcc is not on PATH"; fi
    warn "nvcc not found — building CPU-only (install the CUDA toolkit for GPU offload)"
  elif ! host_cc="$(find_cuda_host_compiler)"; then
    if [[ "$BACKEND" == "cuda" ]]; then
      die "--cuda requested but nvcc accepts none of the installed GCC versions"
    fi
    warn "no host compiler accepted by nvcc — building CPU-only"
  else
    use_cuda=1
    arch="$(detect_cuda_arch)"
    CMAKE_ARGS+=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch")
    if [[ -n "$host_cc" ]]; then
      CMAKE_ARGS+=(-DCMAKE_CUDA_HOST_COMPILER="$host_cc")
      log "CUDA: arch=$arch host compiler=$host_cc"
    else
      log "CUDA: arch=$arch host compiler=nvcc default"
    fi
  fi
fi

if command -v ninja >/dev/null; then
  CMAKE_ARGS+=(-G Ninja)
fi

if [[ -n "${LLAMA_CMAKE_ARGS:-}" ]]; then
  # shellcheck disable=SC2206  # intentional word-splitting of user-supplied flags
  CMAKE_ARGS+=(${LLAMA_CMAKE_ARGS})
fi

# --- build -------------------------------------------------------------------

if [[ "$CLEAN" == "1" ]]; then
  log "Removing $BUILD_DIR"
  rm -rf "$BUILD_DIR"
fi

log "Configuring llama.cpp ($([[ $use_cuda == 1 ]] && echo CUDA || echo CPU))"
cmake "${CMAKE_ARGS[@]}"

log "Building with $JOBS jobs (this takes a few minutes on a cold cache)"
cmake --build "$BUILD_DIR" --config Release -j "$JOBS"

log "Installing to $PREFIX"
rm -rf "$PREFIX"
cmake --install "$BUILD_DIR" --config Release --prefix "$PREFIX"

# --- verify ------------------------------------------------------------------

missing=()
for bin in llama-server llama-cli llama-mtmd-cli llama-tokenize llama-quantize; do
  if [[ ! -x "$PREFIX/bin/$bin" ]]; then missing+=("$bin"); fi
done
if [[ ${#missing[@]} -gt 0 ]]; then
  die "build finished but these binaries are missing: ${missing[*]}"
fi

# Presence on disk is not enough: the tools link against split-out impl libs, so
# a bad install RPATH yields binaries that exist but die on startup. Check that
# every one resolves its libraries...
for bin in llama-server llama-cli llama-mtmd-cli llama-tokenize llama-quantize; do
  if ldd "$PREFIX/bin/$bin" 2>/dev/null | grep -q 'not found'; then
    ldd "$PREFIX/bin/$bin" | grep 'not found' >&2
    die "$bin cannot resolve its shared libraries (install RPATH is wrong)"
  fi
done

# ...and that the server, which pulls in the most, actually executes. No pipe
# here: a pipe swallows the exit status and reports a broken build as good.
if ! banner="$("$PREFIX/bin/llama-server" --version 2>&1)"; then
  printf '%s\n' "$banner" >&2
  die "llama-server was installed but will not run (see above)"
fi

log "Installed:"
printf '%s\n' "$banner" | sed 's/^/    /'
printf '    binaries: %s\n' "$PREFIX/bin"

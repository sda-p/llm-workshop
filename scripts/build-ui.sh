#!/usr/bin/env bash
# Build the web UI into frontend/dist, which the backend then serves at /.
#
# Only needed for the "just run it" path. For UI work, `npm run dev` in frontend/
# is better: it hot-reloads and proxies /api to the backend on :8000.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UI_DIR="$REPO_ROOT/frontend"

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

command -v npm >/dev/null || die "npm not found — install Node 20+ (https://nodejs.org)"

log "Installing UI dependencies"
npm --prefix "$UI_DIR" install --no-fund --no-audit

log "Building the UI"
npm --prefix "$UI_DIR" run build

[[ -f "$UI_DIR/dist/index.html" ]] || die "the build produced no dist/index.html"
log "UI built into $UI_DIR/dist"

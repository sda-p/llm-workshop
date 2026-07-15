"""Filesystem layout for the workshop.

Everything the install scripts produce lands in a predictable place under the
repo root, so both the CLI and the web backend resolve it the same way.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/llm_workshop/paths.py -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

VENDOR_DIR = REPO_ROOT / "vendor"
LLAMA_SRC = VENDOR_DIR / "llama.cpp"

#: Built web UI. Absent until `scripts/build-ui.sh` has run; in dev the UI is
#: served by Vite instead and proxies /api here.
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

#: Install prefix written by scripts/build-llama.sh
LLAMA_PREFIX = Path(os.environ.get("LLM_WORKSHOP_LLAMA_PREFIX", REPO_ROOT / ".llama"))
LLAMA_BIN = LLAMA_PREFIX / "bin"

#: Default location for local models (GGUF files or HF checkpoints).
MODELS_DIR = REPO_ROOT / "models"

#: Default location for LoRA/PEFT adapters trained against those models.
LORAS_DIR = REPO_ROOT / "loras"


def model_roots() -> list[Path]:
    """Directories to scan for models.

    ``LLM_WORKSHOP_MODELS_DIR`` overrides the default and takes a PATH-style
    list, so an existing model library can be pointed at without moving
    anything:

        LLM_WORKSHOP_MODELS_DIR=~/models:/mnt/big/gguf
    """
    raw = os.environ.get("LLM_WORKSHOP_MODELS_DIR")
    if not raw:
        return [MODELS_DIR]
    return [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()]


def adapter_roots() -> list[Path]:
    """Directories to scan for LoRA adapters.

    ``LLM_WORKSHOP_LORAS_DIR`` overrides the default the same PATH-style way as
    the model roots, so a shared adapter collection can be pointed at in place.
    """
    raw = os.environ.get("LLM_WORKSHOP_LORAS_DIR")
    if not raw:
        return [LORAS_DIR]
    return [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()]


LLAMA_BINARIES = (
    "llama-server",
    "llama-cli",
    "llama-mtmd-cli",
    "llama-tokenize",
    "llama-quantize",
)


def llama_binary(name: str) -> Path:
    """Path to a built llama.cpp binary, e.g. ``llama_binary("llama-server")``."""
    if name not in LLAMA_BINARIES:
        raise ValueError(f"unknown llama.cpp binary {name!r}; expected one of {LLAMA_BINARIES}")
    return LLAMA_BIN / name


def llama_is_built() -> bool:
    return all(llama_binary(name).is_file() for name in LLAMA_BINARIES)

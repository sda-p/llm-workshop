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

#: Install prefix written by scripts/build-llama.sh
LLAMA_PREFIX = Path(os.environ.get("LLM_WORKSHOP_LLAMA_PREFIX", REPO_ROOT / ".llama"))
LLAMA_BIN = LLAMA_PREFIX / "bin"

#: Where we look for local model directories (GGUF files or HF checkpoints).
#: Override with LLM_WORKSHOP_MODELS_DIR to point at an existing model library.
MODELS_DIR = Path(os.environ.get("LLM_WORKSHOP_MODELS_DIR", REPO_ROOT / "models"))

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

"""Metadata for Hugging Face checkpoint directories, read without loading them.

Mirrors what :mod:`llm_workshop.gguf_header` does for GGUF: pull architecture,
size, context length and the chat template straight off disk. Nothing here
imports torch or transformers, so scanning a directory of 70B checkpoints stays
cheap.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_FILE = "config.json"
TOKENIZER_CONFIG = "tokenizer_config.json"

#: transformers >= 4.43 writes the chat template to its own file, and as of v5
#: that is the only place it lives for many models -- tokenizer_config.json no
#: longer carries a copy. Check the file first, then fall back.
CHAT_TEMPLATE_FILE = "chat_template.jinja"

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")

#: Presence of any of these means the model consumes more than text.
PROCESSOR_FILES = (
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)

# Keys that carry the trained context window, in the order we trust them.
_CONTEXT_KEYS = (
    "max_position_embeddings",
    "model_max_length",
    "max_sequence_length",
    "n_positions",
)


@dataclass(slots=True)
class HFCheckpoint:
    path: Path
    name: str
    config: dict[str, Any] = field(default_factory=dict)
    architecture: str | None = None
    model_type: str | None = None
    dtype: str | None = None
    context_length: int | None = None
    parameter_count: int | None = None
    size_bytes: int = 0
    multimodal: bool = False
    modalities: list[str] = field(default_factory=list)
    chat_template: str | None = None
    chat_template_source: str | None = None
    weight_files: list[Path] = field(default_factory=list)


def is_checkpoint_dir(path: Path) -> bool:
    """A directory is a checkpoint if it has a config.json *and* actual weights.

    The weights check matters: plenty of directories carry a config.json without
    being a model (tokenizer-only repos, dataset dirs, our own tooling).

    A directory we cannot read is not a checkpoint — it is not anything. Model
    roots are real mount points, and real mount points have a root-owned
    ``lost+found`` sitting in them; letting that raise would take down the scan of
    every model on the drive.
    """
    try:
        if not (path / CONFIG_FILE).is_file():
            return False
        return any(_iter_weight_files(path))
    except OSError:
        return False


def _iter_weight_files(path: Path):
    try:
        entries = sorted(path.iterdir())
    except OSError:
        return

    for entry in entries:
        try:
            if entry.is_file() and entry.suffix in WEIGHT_SUFFIXES:
                yield entry
        except OSError:
            continue


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def safetensors_parameter_count(path: Path) -> int | None:
    """Sum tensor shapes from a safetensors header, without reading the weights.

    The format opens with a u64 little-endian header length followed by that many
    bytes of JSON describing every tensor. That is all we need.
    """
    try:
        with open(path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) < 8:
                return None
            header_len = struct.unpack("<Q", raw)[0]
            # Guard against a corrupt length turning into a huge allocation.
            if header_len <= 0 or header_len > 200_000_000:
                return None
            header = json.loads(fh.read(header_len))
    except (OSError, json.JSONDecodeError, struct.error):
        return None

    total = 0
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        shape = info.get("shape") or []
        count = 1
        for dim in shape:
            count *= dim
        total += count
    return total


def _parameter_count(path: Path, weight_files: list[Path]) -> int | None:
    shards = [f for f in weight_files if f.suffix == ".safetensors"]
    if not shards:
        return None  # .bin checkpoints would need a torch load; not worth it

    total = 0
    for shard in shards:
        count = safetensors_parameter_count(shard)
        if count is None:
            return None
        total += count
    return total


def _detect_modalities(path: Path, config: dict[str, Any]) -> list[str]:
    modalities: list[str] = []

    # Nested sub-configs are the most reliable signal on modern VLM configs.
    if any(
        k in config
        for k in ("vision_config", "vision_tower", "image_token_id", "image_token_index")
    ):
        modalities.append("image")
    if any(
        k in config for k in ("audio_config", "audio_tower", "audio_token_id", "audio_token_index")
    ):
        modalities.append("audio")
    if any(k in config for k in ("video_config", "video_token_id", "video_token_index")):
        modalities.append("video")

    if not modalities:
        # Fall back to the processor files a multimodal repo ships.
        if (path / "video_preprocessor_config.json").is_file():
            modalities.append("video")
        elif any((path / f).is_file() for f in PROCESSOR_FILES):
            proc = _read_json(path / "preprocessor_config.json")
            kind = str(proc.get("image_processor_type") or proc.get("processor_class") or "")
            if "Image" in kind or "image_size" in proc or "crop_size" in proc:
                modalities.append("image")
    return modalities


def _read_chat_template(path: Path) -> tuple[str | None, str | None]:
    """Returns (template, where it came from)."""
    standalone = path / CHAT_TEMPLATE_FILE
    if standalone.is_file():
        try:
            return standalone.read_text(encoding="utf-8"), CHAT_TEMPLATE_FILE
        except OSError:
            pass

    tok = _read_json(path / TOKENIZER_CONFIG)
    template = tok.get("chat_template")
    if isinstance(template, str):
        return template, TOKENIZER_CONFIG
    # Some older repos ship a list of named templates.
    if isinstance(template, list):
        for item in template:
            if isinstance(item, dict) and item.get("name") == "default":
                return item.get("template"), TOKENIZER_CONFIG
        if template and isinstance(template[0], dict):
            return template[0].get("template"), TOKENIZER_CONFIG
    return None, None


def _context_length(config: dict[str, Any], tokenizer_config: dict[str, Any]) -> int | None:
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    for source in (config, text_config):
        for key in _CONTEXT_KEYS:
            value = source.get(key)
            # model_max_length is often a sentinel like 1e30 in tokenizer configs.
            if isinstance(value, int) and 0 < value < 100_000_000:
                return value

    value = tokenizer_config.get("model_max_length")
    if isinstance(value, int) and 0 < value < 100_000_000:
        return value
    return None


def read_checkpoint(path: Path) -> HFCheckpoint:
    """Read metadata for a checkpoint directory. Assumes is_checkpoint_dir(path)."""
    config = _read_json(path / CONFIG_FILE)
    tokenizer_config = _read_json(path / TOKENIZER_CONFIG)

    # Multimodal configs nest the language model under text_config.
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}

    architectures = config.get("architectures")
    architecture = architectures[0] if isinstance(architectures, list) and architectures else None

    weight_files = sorted(_iter_weight_files(path))
    size_bytes = 0
    for weight_file in weight_files:
        try:
            size_bytes += weight_file.stat().st_size
        except OSError:
            continue

    modalities = _detect_modalities(path, config)
    template, template_source = _read_chat_template(path)

    return HFCheckpoint(
        path=path,
        name=path.name,
        config=config,
        architecture=architecture,
        model_type=config.get("model_type"),
        dtype=config.get("dtype") or config.get("torch_dtype") or text_config.get("dtype"),
        context_length=_context_length(config, tokenizer_config),
        parameter_count=_parameter_count(path, weight_files),
        size_bytes=size_bytes,
        multimodal=bool(modalities),
        modalities=modalities,
        chat_template=template,
        chat_template_source=template_source,
        weight_files=weight_files,
    )

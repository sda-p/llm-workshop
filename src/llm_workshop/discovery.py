"""Find and classify models under the configured roots.

Two things make this less trivial than a glob:

* **Sharded GGUFs.** ``model-00001-of-00003.gguf`` and friends are one model, and
  only the first shard carries the metadata block. They collapse into one entry.
* **Projectors.** An ``mmproj-*.gguf`` is not a model you can chat with; it is the
  vision or audio encoder that a GGUF model needs in order to see or hear. We
  identify them by architecture (``general.architecture == "clip"``), not by
  filename, and attach them to the model they belong to.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import paths
from .gguf_header import GGUFError, GGUFHeader, quantization_label, read_gguf_header
from .hf_meta import HFCheckpoint, is_checkpoint_dir, read_checkpoint

log = logging.getLogger(__name__)

#: model-00001-of-00003.gguf -> ("model", 1, 3)
SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)

#: How deep to recurse below each root. Deep enough for the usual
#: <root>/<org>/<repo>/ layouts, shallow enough not to crawl a whole home dir.
MAX_DEPTH = 4

#: Directories that never contain models worth listing. ``lost+found`` sits at the
#: root of every real mount point and is root-owned, so it is both useless and
#: unreadable.
SKIP_DIRS = {
    ".git",
    ".cache",
    "__pycache__",
    "node_modules",
    ".ipynb_checkpoints",
    ".eval_results",
    "lost+found",
}

Format = Literal["gguf", "hf"]
Backend = Literal["llama.cpp", "transformers"]


@dataclass(slots=True)
class Projector:
    """An mmproj file: the encoder half of a multimodal GGUF."""

    path: Path
    modalities: list[str]
    size_bytes: int
    projector_type: str | None = None


@dataclass(slots=True)
class Model:
    id: str
    name: str
    path: Path
    format: Format
    backend: Backend
    size_bytes: int
    architecture: str | None = None
    parameters: int | None = None
    quantization: str | None = None
    context_length: int | None = None
    modalities: list[str] = field(default_factory=list)
    projector: Projector | None = None
    chat_template: str | None = None
    chat_template_source: str | None = None
    #: Every file backing this model (all shards, in order).
    files: list[Path] = field(default_factory=list)
    #: Raw GGUF key/value block or HF config.json, for the metadata inspector.
    raw_metadata: dict = field(default_factory=dict)
    #: Set when the model was found but could not be read.
    error: str | None = None

    @property
    def multimodal(self) -> bool:
        return bool(self.modalities) or self.projector is not None


def model_id(path: Path) -> str:
    """Stable, opaque id for a model path.

    Ids rather than raw paths in the API: the client hands back an id, we look it
    up in the scan, and a path that was never discovered can never be addressed.
    That keeps path traversal off the table by construction.
    """
    return hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]


def _iter_dirs(root: Path):
    """Yield directories under root, pruning junk and stopping at checkpoints."""
    if not root.is_dir():
        return

    stack = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        yield current

        # A checkpoint dir is a leaf: its subdirs are shards and tokenizer bits.
        if depth >= MAX_DEPTH or is_checkpoint_dir(current):
            continue

        try:
            children = sorted(current.iterdir())
        except OSError as exc:
            log.warning("cannot read %s: %s", current, exc)
            continue

        for child in children:
            if child.is_dir() and not child.name.startswith(".") and child.name not in SKIP_DIRS:
                stack.append((child, depth + 1))


def _group_shards(gguf_files: list[Path]) -> list[list[Path]]:
    """Collapse ``*-00001-of-000NN.gguf`` runs into single, ordered groups."""
    groups: dict[str, list[Path]] = {}
    singles: list[list[Path]] = []

    for path in gguf_files:
        match = SHARD_RE.match(path.name)
        if match:
            groups.setdefault(f"{path.parent}/{match['stem']}", []).append(path)
        else:
            singles.append([path])

    sharded = [
        sorted(shards, key=lambda p: SHARD_RE.match(p.name)["index"]) for shards in groups.values()
    ]
    return sharded + singles


def _projector_modalities(header: GGUFHeader) -> list[str]:
    modalities = []
    if header.get("clip.has_vision_encoder"):
        modalities.append("image")
    if header.get("clip.has_audio_encoder"):
        modalities.append("audio")
    return modalities or ["image"]  # a clip-arch file with neither flag is a vision encoder


def _name_tokens(name: str) -> set[str]:
    """Tokens of a filename, minus the noise that never helps a match."""
    stem = re.sub(r"\.gguf$", "", name, flags=re.IGNORECASE)
    stem = re.sub(r"^mmproj[-_.]?", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
    tokens = {t for t in re.split(r"[-_.\s]+", stem.lower()) if t}
    # Quant labels and dtypes describe the file, not the model it belongs to:
    # the model may be Q4_K_M while its projector is F16.
    noise = {"f16", "f32", "bf16", "gguf", "mmproj", "model", "00001", "of"}
    return {t for t in tokens - noise if not re.fullmatch(r"q\d.*|iq\d.*|bpw\d*", t)}


def _pair_projector(
    projectors: list[tuple[Path, GGUFHeader]], model_path: Path
) -> Projector | None:
    """Pick the projector belonging to a model, among those in the same directory."""
    if not projectors:
        return None

    if len(projectors) == 1:
        path, header = projectors[0]
    else:
        # Several projectors (e.g. one per quant): score by shared name tokens.
        wanted = _name_tokens(model_path.name)
        path, header = max(projectors, key=lambda p: len(_name_tokens(p[0].name) & wanted))
        if not (_name_tokens(path.name) & wanted):
            return None

    return Projector(
        path=path,
        modalities=_projector_modalities(header),
        size_bytes=path.stat().st_size,
        projector_type=header.get("clip.projector_type"),
    )


def _gguf_model(
    shards: list[Path],
    header: GGUFHeader | None,
    error: str | None,
    projectors: list[tuple[Path, GGUFHeader]],
) -> Model:
    primary = shards[0]
    size_bytes = sum(s.stat().st_size for s in shards)
    ident = model_id(primary)

    if header is None:
        return Model(
            id=ident,
            name=primary.stem,
            path=primary,
            format="gguf",
            backend="llama.cpp",
            size_bytes=size_bytes,
            files=shards,
            error=error,
        )

    arch = header.architecture
    template = header.get("tokenizer.chat_template")
    projector = _pair_projector(projectors, primary)

    return Model(
        id=ident,
        name=header.get("general.name") or primary.stem,
        path=primary,
        format="gguf",
        backend="llama.cpp",
        size_bytes=size_bytes,
        architecture=arch,
        parameters=header.parameter_count or None,
        quantization=quantization_label(header),
        context_length=header.get(f"{arch}.context_length") if arch else None,
        # A GGUF model is only ever multimodal by way of its projector, so that
        # is where its modalities come from.
        modalities=projector.modalities if projector else [],
        projector=projector,
        chat_template=template,
        chat_template_source="tokenizer.chat_template" if template else None,
        files=shards,
        raw_metadata=_serializable_metadata(header),
    )


def _serializable_metadata(header: GGUFHeader) -> dict:
    from .gguf_header import ArraySummary

    out: dict = {
        "GGUF.version": header.version,
        "GGUF.tensor_count": header.tensor_count,
        "GGUF.tensor_types": header.tensor_types,
        "GGUF.parameter_count": header.parameter_count,
    }
    for key, value in header.metadata.items():
        out[key] = value.as_dict() if isinstance(value, ArraySummary) else value
    return out


def _hf_model(checkpoint: HFCheckpoint) -> Model:
    return Model(
        id=model_id(checkpoint.path),
        name=checkpoint.name,
        path=checkpoint.path,
        format="hf",
        backend="transformers",
        size_bytes=checkpoint.size_bytes,
        architecture=checkpoint.architecture or checkpoint.model_type,
        parameters=checkpoint.parameter_count,
        quantization=checkpoint.dtype,
        context_length=checkpoint.context_length,
        modalities=checkpoint.modalities,
        chat_template=checkpoint.chat_template,
        chat_template_source=checkpoint.chat_template_source,
        files=checkpoint.weight_files,
        raw_metadata=checkpoint.config,
    )


def scan(roots: list[Path] | None = None) -> list[Model]:
    """Discover every model under the given roots (defaults to the configured ones)."""
    roots = roots if roots is not None else paths.model_roots()
    models: list[Model] = []
    seen: set[Path] = set()

    for root in roots:
        root = root.expanduser()
        if not root.is_dir():
            log.info("model root does not exist, skipping: %s", root)
            continue

        for directory in _iter_dirs(root):
            if is_checkpoint_dir(directory):
                resolved = directory.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    models.append(_hf_model(read_checkpoint(directory)))
                continue

            try:
                gguf_files = sorted(p for p in directory.glob("*.gguf") if p.is_file())
            except OSError as exc:
                log.warning("cannot read %s: %s", directory, exc)
                continue
            if not gguf_files:
                continue

            # Group shards before reading anything: only the first shard of a
            # split model carries the metadata block, so this is also what keeps
            # us from parsing a header per file on a 5-way split.
            groups: list[tuple[list[Path], GGUFHeader | None, str | None]] = []
            for shards in _group_shards(gguf_files):
                try:
                    groups.append((shards, read_gguf_header(shards[0]), None))
                except (GGUFError, OSError) as exc:
                    log.warning("unreadable GGUF %s: %s", shards[0], exc)
                    groups.append((shards, None, str(exc)))

            # Projectors are not chattable models, but the models beside them
            # need to know they exist.
            projectors = [(s[0], h) for s, h, _ in groups if h is not None and h.is_projector]

            for shards, header, error in groups:
                if header is not None and header.is_projector:
                    continue
                resolved = shards[0].resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                models.append(_gguf_model(shards, header, error, projectors))

    models.sort(key=lambda m: m.name.lower())
    return models

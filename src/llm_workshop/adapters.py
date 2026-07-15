"""Find LoRA/PEFT adapters, and say what each one is for.

An adapter is not a model you can chat with on its own: it is a small stack of
low-rank deltas that ride *on top of* a base checkpoint's weights. So discovery
here is deliberately separate from :mod:`llm_workshop.discovery` -- a directory
with an ``adapter_config.json`` is an adapter, and it is offered as something to
apply at load time, never as a model to load by itself.

What we read out of ``adapter_config.json`` is only what the picker needs to make
a sensible choice: which base it was trained against (so the UI can flag the
matching model), and the shape of the LoRA (rank, alpha, which projections it
touches). The weights themselves are peft's problem, at load time.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from . import paths
from .discovery import MAX_DEPTH, SKIP_DIRS, model_id

log = logging.getLogger(__name__)

#: The file that makes a directory an adapter. peft writes it next to the weights.
CONFIG_NAME = "adapter_config.json"

#: The weights, under one of two names depending on how they were saved.
WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")

#: modules_to_save entries that mean the fine-tune replaced whole layers rather
#: than adding a low-rank delta. When they touch the embeddings or the output
#: head, the vocabulary the base assumes may no longer be the whole story -- worth
#: saying out loud, because this tool's tokenizer/template views come from the base.
_VOCAB_MODULES = frozenset({"embed_tokens", "lm_head"})


@dataclass(slots=True)
class Adapter:
    id: str
    name: str
    path: Path
    #: What the config says it was trained on -- a local path or a hub id.
    base_model: str | None = None
    #: The id of that base *if* it is a local path, so a scanned model can be
    #: matched to it. None when the base is a bare hub id we cannot resolve.
    base_model_id: str | None = None
    peft_type: str | None = None
    r: int | None = None
    alpha: int | None = None
    target_modules: list[str] = field(default_factory=list)
    #: Whole modules saved verbatim (not low-rank). Interesting when it includes
    #: the embeddings or lm_head -- see _VOCAB_MODULES.
    modules_to_save: list[str] = field(default_factory=list)
    task_type: str | None = None
    size_bytes: int = 0
    #: This adapter's own chat template, if it ships one. Kept in memory for the
    #: load-time divergence check against the base; not sent to the picker.
    template: str | None = None
    #: Set when the directory looked like an adapter but could not be read.
    error: str | None = None

    @property
    def has_own_template(self) -> bool:
        return self.template is not None

    @property
    def changes_vocabulary(self) -> bool:
        """True when the adapter saved embeddings or the output head outright.

        Then the base checkpoint's tokenizer and vocabulary -- which is what the
        inspector shows -- may not match what the adapter actually expects.
        """
        return any(m in _VOCAB_MODULES for m in self.modules_to_save)

    @property
    def is_lora(self) -> bool:
        return (self.peft_type or "").upper() == "LORA"


def is_adapter_dir(directory: Path) -> bool:
    try:
        return (directory / CONFIG_NAME).is_file()
    except OSError:
        return False


def _weight_size(directory: Path) -> int:
    for name in WEIGHT_NAMES:
        path = directory / name
        try:
            if path.is_file():
                return path.stat().st_size
        except OSError:
            continue
    return 0


def _as_str_list(value: object) -> list[str]:
    """target_modules is usually a list, but can be a set (dumped as list) or the
    bare string "all-linear"."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value]
    return []


def _base_model_id(base: str | None) -> str | None:
    """Resolve the base to a model id, but only when it is a local path.

    A hub id like ``google/gemma-3-12b`` is not a path on this box, and running it
    through ``Path.resolve()`` would silently anchor it to the cwd and mint an id
    that matches nothing. An absolute path (or an existing one) is the only thing
    we can honestly turn into an id the model scan will also produce.
    """
    if not base:
        return None
    candidate = Path(base)
    if candidate.is_absolute() or candidate.exists():
        return model_id(candidate)
    return None


def _read_template(directory: Path) -> str | None:
    """The adapter's own chat template, from chat_template.jinja or the tokenizer
    config -- whichever it shipped. Used only to detect divergence from the base."""
    jinja = directory / "chat_template.jinja"
    try:
        if jinja.is_file():
            return jinja.read_text(encoding="utf-8")
    except OSError:
        pass

    try:
        config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    template = config.get("chat_template") if isinstance(config, dict) else None
    return template if isinstance(template, str) else None


def read_adapter(directory: Path) -> Adapter:
    directory = directory.resolve()
    ident = model_id(directory)
    name = directory.name

    try:
        config = json.loads((directory / CONFIG_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return Adapter(id=ident, name=name, path=directory, error=f"unreadable adapter: {exc}")

    base = config.get("base_model_name_or_path")
    r = config.get("r")
    alpha = config.get("lora_alpha")

    return Adapter(
        id=ident,
        name=name,
        path=directory,
        base_model=base if isinstance(base, str) else None,
        base_model_id=_base_model_id(base if isinstance(base, str) else None),
        peft_type=config.get("peft_type"),
        r=r if isinstance(r, int) else None,
        alpha=alpha if isinstance(alpha, (int, float)) else None,
        target_modules=_as_str_list(config.get("target_modules")),
        modules_to_save=_as_str_list(config.get("modules_to_save")),
        task_type=config.get("task_type"),
        size_bytes=_weight_size(directory),
        template=_read_template(directory),
    )


def _iter_adapter_dirs(root: Path):
    """Yield adapter directories under a root, pruning junk and not descending
    into an adapter (its subdirs are checkpoints and tokenizer bits)."""
    if not root.is_dir():
        return

    stack = [(root, 0)]
    while stack:
        current, depth = stack.pop()

        if is_adapter_dir(current):
            yield current
            continue  # a leaf: do not walk into it
        if depth >= MAX_DEPTH:
            continue

        try:
            children = sorted(current.iterdir())
        except OSError as exc:
            log.warning("cannot read %s: %s", current, exc)
            continue

        for child in children:
            if child.is_dir() and not child.name.startswith(".") and child.name not in SKIP_DIRS:
                stack.append((child, depth + 1))


def scan_adapters(roots: list[Path] | None = None) -> list[Adapter]:
    """Discover every LoRA adapter under the given roots (defaults to configured)."""
    roots = roots if roots is not None else paths.adapter_roots()
    adapters: list[Adapter] = []
    seen: set[Path] = set()

    for root in roots:
        root = root.expanduser()
        if not root.is_dir():
            log.info("adapter root does not exist, skipping: %s", root)
            continue
        for directory in _iter_adapter_dirs(root):
            resolved = directory.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            adapters.append(read_adapter(directory))

    adapters.sort(key=lambda a: a.name.lower())
    return adapters

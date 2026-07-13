"""Special tokens, resolved from disk for either backend.

Chat templates reference ``bos_token``, ``eos_token`` and friends as variables, so
we cannot render anything without them. Getting them differs sharply by format:

* **transformers** checkpoints spell them out as strings in tokenizer_config.json.
* **GGUF** stores only *ids* (``tokenizer.ggml.bos_token_id``), and the strings
  live in the vocabulary array -- the same 131k-entry array we deliberately skip
  when scanning. So we do a targeted second pass that plucks out just the handful
  of indices we need. See :func:`llm_workshop.gguf_header.read_gguf_header`.

The full control-token set is worth having too: it is what lets the context
inspector highlight format tags rather than leaving them as undifferentiated text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gguf_header import read_gguf_header

#: GGUF id key -> the variable name a chat template expects.
GGUF_SPECIAL_IDS = {
    "tokenizer.ggml.bos_token_id": "bos_token",
    "tokenizer.ggml.eos_token_id": "eos_token",
    "tokenizer.ggml.unknown_token_id": "unk_token",
    "tokenizer.ggml.padding_token_id": "pad_token",
    "tokenizer.ggml.separator_token_id": "sep_token",
    "tokenizer.ggml.cls_token_id": "cls_token",
    "tokenizer.ggml.mask_token_id": "mask_token",
    "tokenizer.ggml.eot_token_id": "eot_token",
    "tokenizer.ggml.eom_token_id": "eom_token",
}

HF_SPECIAL_KEYS = (
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "sep_token",
    "cls_token",
    "mask_token",
)

TOKENS_KEY = "tokenizer.ggml.tokens"
TOKEN_TYPE_KEY = "tokenizer.ggml.token_type"

#: gguf.TokenType. CONTROL is where <|im_start|> and friends live; USER_DEFINED
#: is where some converters put them instead.
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4

#: A few models define thousands of reserved special tokens. Highlighting is the
#: only consumer, and no rendered context contains thousands of distinct tags.
MAX_CONTROL_TOKENS = 1024


@dataclass(slots=True)
class TokenizerInfo:
    #: bos_token, eos_token, ... -> the token string. Passed to the template.
    special: dict[str, str] = field(default_factory=dict)
    #: Every control/special token string, for highlighting format tags.
    control_tokens: list[str] = field(default_factory=list)
    #: The same tokens by id, for marking them in a tokenization.
    #:
    #: Not derivable from the tokenizer at inspection time: transformers'
    #: ``all_special_ids`` covers only the registered special-token map, so it
    #: reports <|im_start|> as *not* special even though it is an added token the
    #: template emits on every turn. One source of truth for both consumers.
    control_ids: set[int] = field(default_factory=set)
    source: str | None = None

    def template_vars(self) -> dict[str, Any]:
        """The special-token variables transformers puts in a template's scope."""
        variables: dict[str, Any] = dict(self.special)
        variables.setdefault("additional_special_tokens", self.control_tokens)
        return variables


def _gguf_tokenizer_info(path: Path, metadata: dict[str, Any]) -> TokenizerInfo:
    # The ids are plain scalars, so the scan already has them; only the strings
    # behind them need fetching.
    ids: dict[str, int] = {}
    for key, name in GGUF_SPECIAL_IDS.items():
        value = metadata.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            ids[name] = value

    # Pass 1: token types. Numeric, so reading it in full is nearly free -- and it
    # has to come first, because it is what tells us which indices are control
    # tokens, and the vocabulary array precedes it in the file.
    header = read_gguf_header(path, with_tensors=False, full_arrays=(TOKEN_TYPE_KEY,))
    token_types = header.metadata.get(TOKEN_TYPE_KEY)

    control_indices: list[int] = []
    if isinstance(token_types, list):
        control_indices = [
            i
            for i, t in enumerate(token_types)
            if t in (TOKEN_TYPE_CONTROL, TOKEN_TYPE_USER_DEFINED)
        ][:MAX_CONTROL_TOKENS]

    # Pass 2: the strings for exactly the indices we care about.
    wanted = set(ids.values()) | set(control_indices)
    if not wanted:
        return TokenizerInfo(source="gguf")

    header = read_gguf_header(path, with_tensors=False, capture={TOKENS_KEY: wanted})
    tokens = header.captured.get(TOKENS_KEY, {})

    special = {name: tokens[token_id] for name, token_id in ids.items() if token_id in tokens}
    control = [tokens[i] for i in control_indices if i in tokens]

    return TokenizerInfo(
        special=special,
        control_tokens=control,
        # In GGUF a token's index *is* its id.
        control_ids=set(control_indices) | set(ids.values()),
        source="gguf",
    )


def _token_string(value: Any) -> str | None:
    """tokenizer_config.json writes a special token as a bare string or an
    AddedToken dict."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str):
            return content
    return None


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _hf_tokenizer_info(directory: Path) -> TokenizerInfo:
    config = _load_json(directory / "tokenizer_config.json")

    # The template variables. Deliberately only the standard set: this is exactly
    # what transformers passes (its `special_tokens_map`), and adding to it would
    # change what a template renders.
    special = {}
    for key in HF_SPECIAL_KEYS:
        token = _token_string(config.get(key))
        if token is not None:
            special[key] = token

    control: list[str] = []
    control_ids: set[int] = set()
    seen: set[str] = set()

    def add(token: str | None, token_id: Any = None) -> None:
        if isinstance(token_id, (int, str)):
            try:
                control_ids.add(int(token_id))
            except ValueError:
                pass
        if token and token not in seen:
            seen.add(token)
            control.append(token)

    # Control tokens come from three places, and no single one is sufficient:
    #
    # 1. added_tokens_decoder in tokenizer_config.json -- present on many
    #    checkpoints, absent on plenty of others. Keyed by token id.
    decoder = config.get("added_tokens_decoder")
    if isinstance(decoder, dict):
        for token_id, entry in decoder.items():
            if isinstance(entry, dict) and entry.get("special"):
                add(_token_string(entry), token_id)

    # 2. added_tokens in tokenizer.json. Some checkpoints carry their special
    #    tokens *only* here -- including <|im_start|>, which their template emits
    #    on every single turn. Missing it would gut the whole point of the
    #    inspector. The file is large (20 MB is normal) but this is cached and
    #    off the scan path.
    for entry in _load_json(directory / "tokenizer.json").get("added_tokens") or []:
        if isinstance(entry, dict) and entry.get("special"):
            add(_token_string(entry), entry.get("id"))

    # 3. Loose *_token keys: image_token, vision_bos_token, audio_token, ... These
    #    are the multimodal placeholders, and they show up in a rendered context
    #    the moment an image is attached.
    for key, value in config.items():
        if key.endswith("_token") and key not in HF_SPECIAL_KEYS:
            add(_token_string(value))

    extra = config.get("additional_special_tokens")
    if isinstance(extra, list):
        for item in extra:
            add(_token_string(item))

    for token in special.values():
        add(token)

    return TokenizerInfo(
        special=special,
        control_tokens=control[:MAX_CONTROL_TOKENS],
        control_ids=control_ids,
        source="tokenizer_config.json",
    )


def for_model(model) -> TokenizerInfo:
    """Resolve special tokens for a discovered model (see discovery.Model)."""
    if model.format == "gguf":
        return _gguf_tokenizer_info(model.path, model.raw_metadata)
    return _hf_tokenizer_info(model.path)

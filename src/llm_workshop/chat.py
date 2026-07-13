"""Turning a conversation plus a model into the exact string the model is fed."""

from __future__ import annotations

import threading
from typing import Any

from .discovery import Model
from .templating import Rendered, TemplateError, find_tags, render
from .tokenizer_info import TokenizerInfo, for_model

#: Resolving GGUF special tokens means re-reading the header, so hold on to the
#: result. Keyed by model id and the file's mtime, so editing a model on disk
#: invalidates it.
_cache: dict[str, tuple[float, TokenizerInfo]] = {}
_lock = threading.Lock()


def tokenizer_info(model: Model) -> TokenizerInfo:
    try:
        stamp = model.path.stat().st_mtime
    except OSError:
        stamp = 0.0

    with _lock:
        hit = _cache.get(model.id)
        if hit and hit[0] == stamp:
            return hit[1]

    info = for_model(model)  # outside the lock: this does real I/O

    with _lock:
        _cache[model.id] = (stamp, info)
    return info


def render_for_model(
    model: Model,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    tools: list[dict[str, Any]] | None = None,
    documents: list[dict[str, Any]] | None = None,
    template_override: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Rendered:
    """Render a conversation with the model's template, or one supplied by hand.

    The result is the raw prompt string, tags and all -- not a cleaned-up view of
    it. That string is what we hand to the backend verbatim, so what the inspector
    shows and what the model sees cannot diverge.
    """
    source = template_override if template_override is not None else model.chat_template
    if source is None:
        raise TemplateError(
            f"{model.name} ships no chat template; supply one to render this conversation"
        )

    info = tokenizer_info(model)
    text = render(
        source,
        messages,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        documents=documents,
        special_tokens=info.template_vars(),
        extra=extra,
    )

    return Rendered(
        text=text,
        template_source=(
            "override" if template_override is not None else (model.chat_template_source or "model")
        ),
        tags=find_tags(text, info.control_tokens),
    )

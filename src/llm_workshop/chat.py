"""Turning a conversation plus a model into the exact string the model is fed."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from .discovery import Model
from .media import (
    KIND_OF,
    MEDIA_MARKER,
    MEDIA_TYPES,
    SUPPORTED_KINDS,
    Media,
    MediaError,
    decode_payload,
)
from .template_analysis import TemplateInterface, analyze, compile_with_neutralized
from .templating import Rendered, TemplateError, find_tags, render
from .tokenization import Tokenization, count_tokens_in_span, tokenize
from .tokenizer_info import TokenizerInfo, for_model

#: What a model with no such encoder cannot do.
_CANNOT = {"image": "see", "audio": "hear", "video": "watch"}


def count_media(messages: list[dict[str, Any]]) -> int:
    """How many attachment *slots* a conversation has.

    Not the same as the number of decoded blobs: a part with no file chosen yet
    still occupies a slot in the prompt, and the inspector should say so.
    """
    return sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") in MEDIA_TYPES
    )


def _check_modality(model: Model, kind: str) -> None:
    """Refuse an attachment the model has no encoder for.

    Feeding audio to a model that cannot hear does not fail cleanly further down;
    it produces a prompt with a placeholder nothing will ever fill, and an answer
    invented out of nothing. Say no here, where we can say why.
    """
    if kind not in SUPPORTED_KINDS:
        raise MediaError(f"{kind} attachments are not supported yet")

    if kind not in model.modalities:
        can = ", ".join(model.modalities) if model.modalities else "text only"
        raise MediaError(f"{model.name} cannot {_CANNOT[kind]} — it is {can}")


def prepare_media(
    model: Model, messages: list[dict[str, Any]], *, require_data: bool = True
) -> tuple[list[dict[str, Any]], list[Media]]:
    """Split attachments out of the messages, and leave behind what the template
    should see in their place.

    The two backends genuinely want different things here, so this is not cosmetic:

    * **llama.cpp** wants ``<__media__>`` where the attachment goes, and the bytes
      passed separately as ``multimodal_data``; mtmd works out from the bytes
      whether it is looking at a picture or a sound.
    * **transformers** wants the template's own placeholder (``[IMG]``,
      ``<|audio|>``, …) *and* the payloads split by kind, because ``images=`` and
      ``audio=`` are different arguments to the processor. So the kind has to
      survive the trip.

    Both go through this one function, and both the renderer and the chat endpoint
    call it — so the raw context the inspector shows is, byte for byte, the prompt
    that gets generated from.

    Args:
        require_data: whether an attachment is mandatory. Generating needs the
            bytes, so it is. *Rendering* does not: a part with nothing attached yet
            still shows where the attachment will sit, and the inspector should not
            go blank just because you have not picked a file. The placeholder is
            emitted either way; only the bytes differ.
    """
    media: list[Media] = []
    prepared: list[dict[str, Any]] = []

    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            prepared.append(message)
            continue

        parts: list[Any] = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in MEDIA_TYPES:
                parts.append(part)
                continue

            kind = KIND_OF[part["type"]]
            if require_data:
                _check_modality(model, kind)
                media.append(Media(kind=kind, data=decode_payload(part)))
            elif part.get("url") or part.get("data"):
                media.append(Media(kind=kind, data=decode_payload(part)))

            if model.format == "gguf":
                parts.append({"type": "text", "text": MEDIA_MARKER})
            else:
                # Keep the type so the template emits its placeholder, but drop the
                # payload: a megabyte of base64 has no business inside a prompt.
                parts.append({k: v for k, v in part.items() if k not in ("url", "data")})

        prepared.append({**message, "content": parts})

    return prepared, media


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


@dataclass(slots=True)
class RenderResult:
    rendered: Rendered
    tokens: Tokenization | None
    #: The knobs this template exposes -- see template_analysis.
    interface: TemplateInterface
    #: Macros that were stubbed out for this render.
    neutralized: list[str] = field(default_factory=list)


def effective_template(model: Model, template_override: str | None) -> str:
    source = template_override if template_override is not None else model.chat_template
    if source is None:
        raise TemplateError(
            f"{model.name} ships no chat template; supply one to render this conversation"
        )
    return source


def render_for_model(
    model: Model,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    tools: list[dict[str, Any]] | None = None,
    documents: list[dict[str, Any]] | None = None,
    template_override: str | None = None,
    extra: dict[str, Any] | None = None,
    neutralize: list[str] | None = None,
    with_tokens: bool = False,
) -> RenderResult:
    """Render a conversation with the model's template, or one supplied by hand.

    The result is the raw prompt string, tags and all -- not a cleaned-up view of
    it. That string is what we hand to the backend verbatim, so what the inspector
    shows and what the model sees cannot diverge.

    ``extra`` carries the template's own variables (``enable_thinking`` and the
    like); ``neutralize`` stubs out macros such as Gemma-4's ``strip_thinking``.
    Both are how a reasoning model gets asked for the half of its behaviour that is
    otherwise switched off by default.

    With ``with_tokens``, the text is also run through the model's own tokenizer
    and every tag is annotated with the number of tokens it really costs.
    """
    source = effective_template(model, template_override)
    interface = analyze(source)
    neutralize = neutralize or []

    template = compile_with_neutralized(source, neutralize) if neutralize else source

    info = tokenizer_info(model)
    text = render(
        template,
        messages,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        documents=documents,
        special_tokens=info.template_vars(),
        extra=extra,
    )

    rendered = Rendered(
        text=text,
        template_source=(
            "override" if template_override is not None else (model.chat_template_source or "model")
        ),
        # Only llama.cpp puts a marker in the text. A transformers checkpoint keeps
        # the template's own image token, which really is in the vocabulary -- it
        # just expands into many more tokens once the processor sees the pixels.
        tags=find_tags(
            text,
            info.control_tokens,
            media_marker=MEDIA_MARKER if model.format == "gguf" else None,
        ),
    )

    if not with_tokens:
        return RenderResult(rendered, None, interface, neutralize)

    tokens = tokenize(model, text, info)
    if tokens.aligned:
        for tag in rendered.tags:
            tag.token_count = count_tokens_in_span(tokens.tokens, tag.start, tag.end)
    return RenderResult(rendered, tokens, interface, neutralize)

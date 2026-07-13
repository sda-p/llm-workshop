"""Chat template rendering.

We render Jinja ourselves rather than calling ``tokenizer.apply_chat_template``,
for two reasons:

1. A GGUF model has no transformers tokenizer. Its template lives in the file's
   metadata, and something has to render it.
2. Both backends must go through the *same* renderer, or the context inspector
   would be showing you one thing while the model is fed another.

The environment below is a deliberate replica of the one transformers builds in
``transformers.utils.chat_template_utils._cached_compile_jinja_template``: same
sandbox, same ``trim_blocks``/``lstrip_blocks``, same ``raise_exception``,
``strftime_now`` and ``tojson`` overrides, same loopcontrols extension. Templates
in the wild depend on every one of those, and a mismatch shows up as a subtly
different prompt rather than an error. ``tests/test_templating.py`` pins our
output against transformers' own compiler so the two cannot drift apart quietly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class TemplateError(Exception):
    """A chat template failed to compile or render.

    Carries the line number where possible: the whole point of letting someone
    hand-edit a template is telling them exactly where it broke.
    """

    def __init__(self, message: str, *, line: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.line = line


class _GenerationTracker(Extension):
    """Support for the ``{% generation %}`` tag.

    Some templates wrap assistant turns in it so training code can mask them. We
    do not build masks, but the tag has to parse or the template will not render
    at all -- so this emits the body unchanged.
    """

    tags = {"generation"}

    def parse(self, parser: jinja2.parser.Parser) -> nodes.CallBlock:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_passthrough"), [], [], body).set_lineno(lineno)

    def _passthrough(self, caller: jinja2.runtime.Macro) -> str:
        return caller()


def _raise_exception(message: str) -> None:
    raise jinja2.exceptions.TemplateError(message)


def _tojson(
    value: Any,
    ensure_ascii: bool = False,
    indent: int | None = None,
    separators: tuple[str, str] | None = None,
    sort_keys: bool = False,
) -> str:
    # Jinja's built-in tojson escapes HTML characters, which corrupts tool-call
    # arguments. transformers overrides it for the same reason.
    return json.dumps(
        value,
        ensure_ascii=ensure_ascii,
        indent=indent,
        separators=separators,
        sort_keys=sort_keys,
    )


def _strftime_now(fmt: str) -> str:
    return datetime.now().strftime(fmt)


def build_environment() -> ImmutableSandboxedEnvironment:
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[_GenerationTracker, jinja2.ext.loopcontrols],
    )
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now
    return env


#: Tags of the ``<|...|>`` form. Deliberately narrow: this shape essentially never
#: occurs in ordinary prose, whereas matching ``[SOMETHING]`` too would light up on
#: every markdown link and code sample.
TAG_RE = re.compile(r"<\|[^|<>\n]{1,64}\|>")

TagKind = Literal["special", "unknown", "media"]


@dataclass(slots=True)
class Span:
    """A format tag located in the rendered text.

    ``kind`` is the interesting part:

    * ``special`` -- the text matches a token in the model's vocabulary, so the
      model receives it as the single token the template author intended.
    * ``unknown`` -- it *looks* like a control tag but is not in the vocabulary,
      so it will be split into several ordinary tokens. Sometimes deliberate,
      often a template/vocabulary mismatch, and always worth seeing. Real models
      ship this way: Apriel-1.6's template emits ``<|begin_system|>`` on every
      turn and its vocabulary has no such token.
    * ``media`` -- a placeholder that the *backend* replaces with image (or audio)
      embeddings on its way in. Tokenising it as text is meaningless: the model
      never sees these characters. Marked so the token view does not pretend
      otherwise.
    """

    start: int
    end: int
    text: str
    kind: TagKind = "special"
    #: How many tokens this tag actually costs. Filled in only when the caller
    #: asked for tokenization. A `special` tag should be 1; an `unknown` one is
    #: however many pieces the vocabulary shreds it into.
    token_count: int | None = None


@dataclass(slots=True)
class Rendered:
    text: str
    #: Where the template came from: the model, or a hand-supplied override.
    template_source: str
    tags: list[Span] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.text)

    @property
    def unknown_tags(self) -> list[str]:
        """Distinct tags the vocabulary does not contain."""
        return sorted({s.text for s in self.tags if s.kind == "unknown"})


def compile_template(source: str) -> jinja2.Template:
    try:
        return build_environment().from_string(source)
    except jinja2.TemplateSyntaxError as exc:
        raise TemplateError(f"template syntax error: {exc.message}", line=exc.lineno) from exc


def render(
    template: jinja2.Template | str,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    tools: list[dict[str, Any]] | None = None,
    documents: list[dict[str, Any]] | None = None,
    special_tokens: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Render a conversation to the exact string the model will be fed.

    The argument list mirrors ``render_jinja_template`` in transformers, which
    calls ``template.render(messages=..., tools=..., documents=...,
    add_generation_prompt=..., **special_tokens_map)``.
    """
    if isinstance(template, str):
        template = compile_template(template)

    context: dict[str, Any] = dict(special_tokens or {})
    context.update(extra or {})
    context.update(
        messages=messages,
        tools=tools,
        documents=documents,
        add_generation_prompt=add_generation_prompt,
    )

    try:
        return template.render(**context)
    except jinja2.TemplateError as exc:
        # raise_exception() inside a template is how a template rejects input it
        # cannot handle ("this model does not support system messages"). Those
        # messages are meant for a human, so pass them through intact.
        line = getattr(exc, "lineno", None)
        raise TemplateError(str(exc), line=line) from exc
    except (TypeError, ValueError, AttributeError, LookupError) as exc:
        # A template reaching into a message shape it did not expect.
        raise TemplateError(f"{type(exc).__name__}: {exc}") from exc


def find_tags(text: str, control_tokens: list[str], media_marker: str | None = None) -> list[Span]:
    """Locate the format tags in a rendered context.

    Three passes, in precedence order.

    First the media marker, if this backend uses one: the characters are a
    placeholder the backend swaps for image embeddings, so nothing else may claim
    them and the token view must not count them as text.

    Then the real special tokens, matched longest-first so a token that is a prefix
    of another (``<|im_start|>`` vs ``<|im_start|>assistant``) cannot shadow it.

    Then anything left over that *looks* like a control tag but is not in the
    vocabulary -- those get flagged rather than dropped, because a template
    emitting tags its own model cannot tokenise is precisely the sort of thing you
    open this tool to find.
    """
    spans: list[Span] = []
    claimed = [False] * len(text)

    def claim(match: re.Match[str], kind: TagKind) -> None:
        spans.append(Span(match.start(), match.end(), match.group(), kind))
        for i in range(match.start(), match.end()):
            claimed[i] = True

    def free(match: re.Match[str]) -> bool:
        return not any(claimed[i] for i in range(match.start(), match.end()))

    if media_marker:
        for match in re.finditer(re.escape(media_marker), text):
            claim(match, "media")

    unique = {t for t in control_tokens if t}
    if unique:
        pattern = "|".join(re.escape(t) for t in sorted(unique, key=len, reverse=True))
        for match in re.finditer(pattern, text):
            if free(match):
                claim(match, "special")

    for match in TAG_RE.finditer(text):
        if free(match):
            claim(match, "unknown")

    spans.sort(key=lambda s: s.start)
    return spans

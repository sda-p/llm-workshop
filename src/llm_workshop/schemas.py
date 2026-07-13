"""Wire format for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .discovery import Model


class ProjectorInfo(BaseModel):
    path: str
    filename: str
    modalities: list[str]
    size_bytes: int
    projector_type: str | None = None


class ModelSummary(BaseModel):
    """What the model picker needs. Deliberately excludes the chat template and
    the raw metadata block -- a vocabulary preview per model would dwarf the rest
    of the payload."""

    id: str
    name: str
    path: str
    format: Literal["gguf", "hf"]
    backend: Literal["llama.cpp", "transformers"]
    size_bytes: int
    architecture: str | None = None
    parameters: int | None = None
    quantization: str | None = None
    context_length: int | None = None
    multimodal: bool
    modalities: list[str] = Field(default_factory=list)
    has_chat_template: bool
    shards: int
    error: str | None = None

    @classmethod
    def of(cls, model: Model) -> ModelSummary:
        return cls(
            id=model.id,
            name=model.name,
            path=str(model.path),
            format=model.format,
            backend=model.backend,
            size_bytes=model.size_bytes,
            architecture=model.architecture,
            parameters=model.parameters,
            quantization=model.quantization,
            context_length=model.context_length,
            multimodal=model.multimodal,
            modalities=model.modalities,
            has_chat_template=model.chat_template is not None,
            shards=len(model.files),
            error=model.error,
        )


class ModelDetail(ModelSummary):
    chat_template: str | None = None
    chat_template_source: str | None = None
    projector: ProjectorInfo | None = None
    files: list[str] = Field(default_factory=list)
    #: GGUF key/value block, or config.json for a transformers checkpoint.
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def of(cls, model: Model) -> ModelDetail:
        summary = ModelSummary.of(model).model_dump()
        projector = None
        if model.projector:
            projector = ProjectorInfo(
                path=str(model.projector.path),
                filename=model.projector.path.name,
                modalities=model.projector.modalities,
                size_bytes=model.projector.size_bytes,
                projector_type=model.projector.projector_type,
            )
        return cls(
            **summary,
            chat_template=model.chat_template,
            chat_template_source=model.chat_template_source,
            projector=projector,
            files=[str(f) for f in model.files],
            raw_metadata=model.raw_metadata,
        )


class ModelList(BaseModel):
    models: list[ModelSummary]
    roots: list[str]
    scanned_at: float | None = None


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    llama_built: bool
    llama_bin: str | None = None
    model_roots: list[str]


class ChatMessage(BaseModel):
    """One turn.

    ``extra="allow"`` on purpose: templates reach for whatever keys they like
    (``tool_calls``, ``reasoning_content``, ``thinking``, ...), and this is a tool
    for seeing exactly what a template does with the message you actually sent.
    Anything you put here reaches the template untouched.
    """

    model_config = ConfigDict(extra="allow")

    role: str
    #: A plain string, or the multimodal content-part list
    #: (``[{"type": "image"}, {"type": "text", "text": "..."}]``).
    content: str | list[dict[str, Any]] | None = None


class RenderRequest(BaseModel):
    messages: list[ChatMessage]
    add_generation_prompt: bool = True
    tools: list[dict[str, Any]] | None = None
    documents: list[dict[str, Any]] | None = None
    #: Render with this template instead of the model's own. The point of the
    #: override: edit a template, see what changes, without touching the model.
    template: str | None = None
    #: Extra variables dropped into the template's scope.
    extra: dict[str, Any] | None = None
    #: Also run the rendered text through the model's own tokenizer, and annotate
    #: each tag with the number of tokens it costs.
    tokenize: bool = False


class TagSpan(BaseModel):
    start: int
    end: int
    text: str
    #: "special" -- a real token in this model's vocabulary.
    #: "unknown"  -- looks like a control tag but is not in the vocabulary, so the
    #: model will see it as several ordinary tokens.
    kind: Literal["special", "unknown"]
    #: Tokens this tag actually costs; only set when tokenization was requested.
    #: 1 for a real special token; more means the vocabulary is shredding it.
    token_count: int | None = None


class Token(BaseModel):
    id: int
    piece: str
    #: Offsets into the rendered text, so a token lines up with the tag it came
    #: from. Null if the backend could not establish alignment.
    start: int | None = None
    end: int | None = None
    special: bool = False


class Tokenization(BaseModel):
    backend: str
    count: int
    #: True when every token carries an exact offset into the source text.
    aligned: bool
    tokens: list[Token] = Field(default_factory=list)


class TokenizeRequest(BaseModel):
    text: str


class RenderResponse(BaseModel):
    #: The prompt verbatim -- format tags un-filtered. This is the string the
    #: backend is handed, not a cleaned-up rendering of it.
    text: str
    length: int
    template_source: str
    #: Where each format tag sits in `text`, so the inspector can mark tags
    #: instead of leaving them as prose.
    tags: list[TagSpan] = Field(default_factory=list)
    #: Tags the template emits that the model's vocabulary does not contain.
    #: Non-empty means the template and the vocabulary disagree.
    unknown_tags: list[str] = Field(default_factory=list)
    #: Present when `tokenize` was requested.
    tokenization: Tokenization | None = None


class TemplateErrorResponse(BaseModel):
    detail: str
    line: int | None = None


class TokenizerResponse(BaseModel):
    source: str | None = None
    #: bos_token, eos_token, ... as the template sees them.
    special: dict[str, str] = Field(default_factory=dict)
    control_tokens: list[str] = Field(default_factory=list)

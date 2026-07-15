"""Wire format for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .adapters import Adapter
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


class AdapterSummary(BaseModel):
    """A LoRA adapter, as the load picker needs it.

    ``base_model_id`` is the id a scan would give the base checkpoint, so the UI
    can highlight the one model this adapter was actually trained on. It is null
    when the base is a bare hub id we cannot resolve to a local path."""

    id: str
    name: str
    path: str
    base_model: str | None = None
    base_model_id: str | None = None
    peft_type: str | None = None
    r: int | None = None
    alpha: int | None = None
    target_modules: list[str] = Field(default_factory=list)
    task_type: str | None = None
    size_bytes: int = 0
    #: The adapter ships a chat template of its own (which may or may not match
    #: the base's — the runtime says so at load time if it diverges).
    has_own_template: bool = False
    #: The adapter saved its own embeddings/head, so the base's vocabulary view
    #: may not be the whole story.
    changes_vocabulary: bool = False
    error: str | None = None

    @classmethod
    def of(cls, adapter: Adapter) -> AdapterSummary:
        return cls(
            id=adapter.id,
            name=adapter.name,
            path=str(adapter.path),
            base_model=adapter.base_model,
            base_model_id=adapter.base_model_id,
            peft_type=adapter.peft_type,
            r=adapter.r,
            alpha=adapter.alpha,
            target_modules=adapter.target_modules,
            task_type=adapter.task_type,
            size_bytes=adapter.size_bytes,
            has_own_template=adapter.has_own_template,
            changes_vocabulary=adapter.changes_vocabulary,
            error=adapter.error,
        )


class AdapterList(BaseModel):
    adapters: list[AdapterSummary]
    roots: list[str]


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
    #: The template's own variables — `enable_thinking` and friends. Discovered
    #: from the template rather than hardcoded; see `variables` on the response.
    #: A key that is absent is *undefined* to the template, which is not the same
    #: as false when the template guards with `is defined`.
    extra: dict[str, Any] | None = None
    #: Macros to stub out to a passthrough of their first argument. Gemma-4's
    #: `strip_thinking()` runs unconditionally over assistant history and no
    #: variable gates it, so neutralising it is the only way to ask what the model
    #: does with its own scratchpads left in.
    neutralize: list[str] = Field(default_factory=list)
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
    #: "media"    -- a placeholder the backend swaps for image embeddings; its
    #: text is never tokenized, so its token_count is not meaningful.
    kind: Literal["special", "unknown", "media"]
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


class TemplateVariableInfo(BaseModel):
    name: str
    #: "boolean" when the template only ever tests it — the UI offers a toggle.
    kind: Literal["boolean", "value"]
    #: The template checks `is defined`, so leaving it unset is a third, distinct
    #: state that the UI must be able to express.
    checks_defined: bool = False


class TemplateMacroInfo(BaseModel):
    name: str
    args: list[str] = Field(default_factory=list)
    #: Can be stubbed out to return its first argument unchanged.
    neutralizable: bool = False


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
    #: How many attachments this conversation carries. When non-zero, the token
    #: count below *understates* the real prompt: each image expands into many
    #: embeddings at the placeholder, and only the backend knows how many.
    media: int = 0
    #: The knobs this template exposes, read off its syntax tree. This is how a
    #: reasoning model's `enable_thinking` surfaces without us hardcoding a list of
    #: names that would go stale with the next model.
    variables: list[TemplateVariableInfo] = Field(default_factory=list)
    macros: list[TemplateMacroInfo] = Field(default_factory=list)
    #: Macros that were stubbed out for this render.
    neutralized: list[str] = Field(default_factory=list)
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


class Sampling(BaseModel):
    temperature: float = Field(0.8, ge=0.0, le=5.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)
    top_k: int = Field(40, ge=0)
    repeat_penalty: float = Field(1.05, ge=0.0, le=2.0)
    max_tokens: int = Field(512, ge=1, le=32768)
    seed: int | None = None


class Device(BaseModel):
    index: int
    name: str
    total_bytes: int
    free_bytes: int


class DeviceList(BaseModel):
    devices: list[Device] = Field(default_factory=list)


class LoadRequest(BaseModel):
    #: Which GPUs to use. `null` means decide for me: a model that fits on one card
    #: goes on one card, because splitting it just adds a PCIe hop to every forward
    #: pass. `[]` means CPU. An explicit list is always honoured — including a
    #: deliberately bad one, which is a case worth being able to measure.
    devices: list[int] | None = None
    #: "auto" takes the checkpoint at its word. That word is not always right —
    #: Gemma ships `"dtype": "float16"` but is trained in bfloat16 and overflows to
    #: NaN in float16 (in the vision tower first, so text-only generation looks
    #: fine). transformers only; a GGUF's dtype is baked in.
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    #: Cap how much VRAM each GPU may spend on *weights*, in bytes.
    #:
    #: accelerate balances weights across GPUs and knows nothing about the KV cache,
    #: which then has to live on the same cards — so it happily fills a small GPU to
    #: the brim and leaves you a few hundred tokens of context. Capping the small
    #: card pushes layers onto the big one and keeps the rest for the context.
    #: An unset device gets its free VRAM minus a default headroom.
    memory_limits: dict[int, int] | None = None
    #: llama.cpp: layers to put on the GPU. The default offloads everything it can.
    n_gpu_layers: int = 999
    ctx_size: int = Field(8192, ge=256)
    #: A discovered LoRA adapter (by id) to apply on top of the base at load time.
    #: transformers only — a GGUF run through llama.cpp cannot take a PEFT adapter.
    #: The adapter changes weights, not the prompt: the inspector keeps showing the
    #: base template unless the runtime warns that the two diverge.
    lora: str | None = None


class RuntimeStatusResponse(BaseModel):
    state: Literal["idle", "loading", "ready", "error"]
    model_id: str | None = None
    model_name: str | None = None
    backend: str | None = None
    #: The error, when state is "error".
    detail: str | None = None
    generating: bool = False
    #: Where the weights actually landed, e.g. "cuda:0" — not where we asked.
    placement: str | None = None
    placement_reason: str | None = None
    #: Free VRAM per GPU once the weights are in. This is the number that decides
    #: how much context you get, so it is the one to watch when tuning a cap.
    free_after_load: dict[int, int] = Field(default_factory=dict)
    #: The LoRA adapter applied on top of the base, by name, if any.
    lora: str | None = None


class ChatRequest(RenderRequest):
    """Exactly a render request, plus sampling.

    Inheriting is the point: the prompt that gets generated from is produced by
    the same code path, from the same fields, as the one the inspector shows.
    """

    sampling: Sampling = Field(default_factory=Sampling)

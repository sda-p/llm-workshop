"""Wire format for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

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

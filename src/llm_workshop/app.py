"""FastAPI backend.

Endpoints are plain ``def`` rather than ``async def`` on purpose: a scan does
blocking filesystem I/O, and FastAPI runs sync handlers in a threadpool. Making
them async would park that I/O on the event loop and stall every other request.
"""

from __future__ import annotations

from fastapi import APIRouter, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from . import __version__, paths
from .chat import render_for_model, tokenizer_info
from .registry import registry
from .schemas import (
    Health,
    ModelDetail,
    ModelList,
    ModelSummary,
    RenderRequest,
    RenderResponse,
    TagSpan,
    TokenizerResponse,
)
from .templating import TemplateError

#: The dev frontend runs on its own port, so it needs to be allowed through CORS.
#: Everything is bound to localhost; this is a local tool, not a service.
DEV_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

api = APIRouter(prefix="/api")


@api.get("/health", response_model=Health)
def health() -> Health:
    built = paths.llama_is_built()
    return Health(
        version=__version__,
        llama_built=built,
        llama_bin=str(paths.LLAMA_BIN) if built else None,
        model_roots=[str(r) for r in registry.roots],
    )


@api.get("/models", response_model=ModelList)
def list_models(refresh: bool = False) -> ModelList:
    models = registry.refresh() if refresh else registry.all()
    return ModelList(
        models=[ModelSummary.of(m) for m in models],
        roots=[str(r) for r in registry.roots],
        scanned_at=registry.scanned_at,
    )


@api.post("/models/refresh", response_model=ModelList)
def refresh_models() -> ModelList:
    """Re-scan the roots. Call after dropping a new model on disk."""
    models = registry.refresh()
    return ModelList(
        models=[ModelSummary.of(m) for m in models],
        roots=[str(r) for r in registry.roots],
        scanned_at=registry.scanned_at,
    )


def _lookup(model_id: str):
    model = registry.get(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"no such model: {model_id}")
    return model


@api.get("/models/{model_id}", response_model=ModelDetail)
def get_model(model_id: str) -> ModelDetail:
    return ModelDetail.of(_lookup(model_id))


@api.get("/models/{model_id}/chat-template", response_class=Response)
def get_chat_template(model_id: str) -> Response:
    """The model's chat template, verbatim.

    Served as text/plain rather than wrapped in JSON so it can be dropped
    straight into an editor without an unescaping round-trip.
    """
    model = _lookup(model_id)
    if model.chat_template is None:
        raise HTTPException(status_code=404, detail=f"{model.name} has no chat template")
    return Response(content=model.chat_template, media_type="text/plain; charset=utf-8")


@api.get("/models/{model_id}/tokenizer", response_model=TokenizerResponse)
def get_tokenizer(model_id: str) -> TokenizerResponse:
    """Special tokens as the template sees them, plus the full control-token set."""
    info = tokenizer_info(_lookup(model_id))
    return TokenizerResponse(
        source=info.source,
        special=info.special,
        control_tokens=info.control_tokens,
    )


@api.post("/models/{model_id}/render", response_model=RenderResponse)
def render_chat(model_id: str, request: RenderRequest) -> RenderResponse:
    """Render a conversation to the raw prompt string, tags un-filtered.

    A failing template is a 422 rather than a 500: with a hand-edited template, a
    template that does not compile is the expected case, not a server fault, and
    the editor needs the line number back.
    """
    model = _lookup(model_id)
    # exclude_unset keeps the message dicts exactly as they were sent -- an
    # absent key stays absent, and templates branch on that.
    messages = [m.model_dump(exclude_unset=True) for m in request.messages]

    try:
        rendered = render_for_model(
            model,
            messages,
            add_generation_prompt=request.add_generation_prompt,
            tools=request.tools,
            documents=request.documents,
            template_override=request.template,
            extra=request.extra,
        )
    except TemplateError as exc:
        raise HTTPException(
            status_code=422,
            detail={"detail": exc.message, "line": exc.line},
        ) from exc

    return RenderResponse(
        text=rendered.text,
        length=rendered.length,
        template_source=rendered.template_source,
        tags=[TagSpan(start=s.start, end=s.end, text=s.text, kind=s.kind) for s in rendered.tags],
        unknown_tags=rendered.unknown_tags,
    )


def create_app() -> FastAPI:
    app = FastAPI(
        title="llm-workshop",
        version=__version__,
        description="Load, inspect and validate local LLMs.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=DEV_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api)
    return app


app = create_app()

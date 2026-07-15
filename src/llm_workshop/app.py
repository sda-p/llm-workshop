"""FastAPI backend.

Endpoints are plain ``def`` rather than ``async def`` on purpose: a scan does
blocking filesystem I/O, and FastAPI runs sync handlers in a threadpool. Making
them async would park that I/O on the event loop and stall every other request.
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, paths
from .chat import count_media, prepare_media, render_for_model, tokenizer_info
from .generation import GenerationError, Sampling, cuda_devices, manager
from .media import MediaError
from .registry import registry
from .schemas import (
    AdapterList,
    AdapterSummary,
    ChatRequest,
    Device,
    DeviceList,
    Health,
    LoadRequest,
    ModelDetail,
    ModelList,
    ModelSummary,
    RenderRequest,
    RenderResponse,
    RuntimeStatusResponse,
    TagSpan,
    TemplateMacroInfo,
    TemplateVariableInfo,
    Token,
    Tokenization,
    TokenizeRequest,
    TokenizerResponse,
)
from .templating import TemplateError
from .tokenization import TokenizerUnavailable, tokenize

log = logging.getLogger(__name__)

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


@api.get("/adapters", response_model=AdapterList)
def list_adapters() -> AdapterList:
    """The LoRA adapters found under the adapter roots.

    An adapter is not loadable on its own; it is something to apply on top of a
    base checkpoint at load time. ``base_model_id`` on each one is how the UI
    knows which model it belongs to.
    """
    return AdapterList(
        adapters=[AdapterSummary.of(a) for a in registry.all_adapters()],
        roots=[str(r) for r in registry.adapter_roots],
    )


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

    attachments = count_media(messages)

    try:
        # The same preparation the chat endpoint does, so what is shown here is
        # what would be generated from -- including the media marker on the
        # llama.cpp path. require_data=False: you are still composing, and an
        # image part you have not attached a file to yet should show you where the
        # image will go rather than blanking the inspector.
        messages, _media = prepare_media(model, messages, require_data=False)
        result = render_for_model(
            model,
            messages,
            add_generation_prompt=request.add_generation_prompt,
            tools=request.tools,
            documents=request.documents,
            template_override=request.template,
            extra=request.extra,
            neutralize=request.neutralize,
            with_tokens=request.tokenize,
        )
        rendered, tokens = result.rendered, result.tokens
    except TemplateError as exc:
        raise HTTPException(
            status_code=422,
            detail={"detail": exc.message, "line": exc.line},
        ) from exc
    except MediaError as exc:
        raise HTTPException(status_code=422, detail={"detail": str(exc), "line": None}) from exc
    except TokenizerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return RenderResponse(
        text=rendered.text,
        length=rendered.length,
        template_source=rendered.template_source,
        tags=[
            TagSpan(start=s.start, end=s.end, text=s.text, kind=s.kind, token_count=s.token_count)
            for s in rendered.tags
        ],
        unknown_tags=rendered.unknown_tags,
        media=attachments,
        variables=[
            TemplateVariableInfo(name=v.name, kind=v.kind, checks_defined=v.checks_defined)
            for v in result.interface.variables
        ],
        macros=[
            TemplateMacroInfo(name=m.name, args=m.args, neutralizable=m.neutralizable)
            for m in result.interface.macros
        ],
        neutralized=result.neutralized,
        tokenization=_tokenization(tokens) if tokens else None,
    )


def _tokenization(result) -> Tokenization:
    return Tokenization(
        backend=result.backend,
        count=result.count,
        aligned=result.aligned,
        tokens=[
            Token(id=t.id, piece=t.piece, start=t.start, end=t.end, special=t.special)
            for t in result.tokens
        ],
    )


@api.post("/models/{model_id}/tokenize", response_model=Tokenization)
def tokenize_text(model_id: str, request: TokenizeRequest) -> Tokenization:
    """Tokenise arbitrary text with the model's own tokenizer.

    Feed it a raw context you pasted or hand-edited, and see exactly how the model
    will break it up -- no rendering, no template involved.
    """
    model = _lookup(model_id)
    try:
        result = tokenize(model, request.text, tokenizer_info(model))
    except TokenizerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _tokenization(result)


@api.get("/runtime", response_model=RuntimeStatusResponse)
def runtime_status() -> RuntimeStatusResponse:
    return _status()


def _status() -> RuntimeStatusResponse:
    status = manager.status()
    return RuntimeStatusResponse(
        state=status.state.value,
        model_id=status.model_id,
        model_name=status.model_name,
        backend=status.backend,
        detail=status.detail,
        generating=status.generating,
        placement=status.placement,
        placement_reason=status.placement_reason,
        free_after_load=status.free_after_load,
        lora=status.lora,
    )


@api.get("/devices", response_model=DeviceList)
def list_devices() -> DeviceList:
    """The GPUs, with what is free on them right now.

    Free, not total: what matters when deciding where a model will fit is what is
    left after everything else on the box has taken its share.
    """
    return DeviceList(
        devices=[
            Device(
                index=d.index,
                name=d.name,
                total_bytes=d.total_bytes,
                free_bytes=d.free_bytes,
            )
            for d in cuda_devices()
        ]
    )


@api.post("/models/{model_id}/load", response_model=RuntimeStatusResponse)
def load_model(model_id: str, request: LoadRequest | None = None) -> RuntimeStatusResponse:
    """Make a model resident, evicting whatever was there.

    Blocking: loading a 15B checkpoint is a minutes-long operation and the client
    wants to know when it finished, not that it started.
    """
    model = _lookup(model_id)
    options = request or LoadRequest()

    adapter = None
    if options.lora:
        adapter = registry.get_adapter(options.lora)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f"no such adapter: {options.lora}")

    try:
        manager.load(
            model,
            n_gpu_layers=options.n_gpu_layers,
            ctx_size=options.ctx_size,
            devices=options.devices,
            dtype=options.dtype,
            memory_limits=options.memory_limits,
            lora=adapter,
        )
    except GenerationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _status()


@api.post("/runtime/unload", response_model=RuntimeStatusResponse)
def unload_model() -> RuntimeStatusResponse:
    manager.unload()
    return _status()


@api.post("/runtime/stop", response_model=RuntimeStatusResponse)
def stop_generation() -> RuntimeStatusResponse:
    """Cut a generation short. The stream ends with stop_reason "cancelled"."""
    manager.cancel()
    return _status()


@api.post("/models/{model_id}/chat")
def chat(model_id: str, request: ChatRequest) -> StreamingResponse:
    """Generate, streaming tokens over SSE.

    The prompt is built by the same render path the inspector uses, and is sent
    back as the first event — so what you were shown and what the model was fed
    are the same string, and you can check.
    """
    model = _lookup(model_id)
    messages = [m.model_dump(exclude_unset=True) for m in request.messages]

    try:
        messages, media = prepare_media(model, messages)
        rendered = render_for_model(
            model,
            messages,
            add_generation_prompt=request.add_generation_prompt,
            tools=request.tools,
            documents=request.documents,
            template_override=request.template,
            extra=request.extra,
            neutralize=request.neutralize,
        ).rendered
    except TemplateError as exc:
        raise HTTPException(
            status_code=422, detail={"detail": exc.message, "line": exc.line}
        ) from exc
    except MediaError as exc:
        raise HTTPException(status_code=422, detail={"detail": str(exc), "line": None}) from exc

    sampling = Sampling(**request.sampling.model_dump())

    def events():
        start = {
            "type": "start",
            "prompt": rendered.text,
            "prompt_chars": rendered.length,
            "media": len(media),
            "backend": model.backend,
        }
        yield f"data: {json.dumps(start)}\n\n"
        try:
            for event in manager.generate(model, rendered.text, media, sampling):
                yield f"data: {json.dumps(event)}\n\n"
        except GenerationError as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
        except Exception as exc:  # noqa: BLE001 — the stream is the only channel left
            log.exception("generation failed")
            failure = {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            yield f"data: {json.dumps(failure)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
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

    # Serve the built UI, when there is one. Mounted last so it cannot shadow
    # /api. In dev this directory does not exist and Vite serves the UI instead,
    # proxying /api back here.
    if paths.FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=paths.FRONTEND_DIST, html=True), name="ui")

    return app


app = create_app()

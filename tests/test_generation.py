"""The runtime manager's state machine, with a fake runtime in place of a model.

Loading a real model needs a GPU and a minute; what needs testing here is the
bookkeeping around it — that one model is resident at a time, that a stale one is
evicted, that VRAM is handed back, and that two generations cannot interleave.
"""

from __future__ import annotations

import pytest
from conftest import write_gguf

from llm_workshop.discovery import scan
from llm_workshop.generation import (
    GenerationError,
    RuntimeManager,
    RuntimeState,
    Sampling,
)


class FakeRuntime:
    """Stands in for llama-server / transformers."""

    def __init__(self, model, **kwargs):
        self.model = model
        self.kwargs = kwargs
        self.closed = False
        self.cancelled = False
        self.warning = kwargs.pop("warning", None)

    def generate(self, prompt, media, sampling):
        yield {"type": "token", "text": prompt[:4]}
        yield {"type": "token", "text": f"|media={len(media)}"}
        yield {"type": "done", "text": "", "tokens": 2, "stop_reason": "eos"}

    def cancel(self):
        self.cancelled = True

    def close(self):
        self.closed = True


@pytest.fixture
def models(models_dir):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "a.gguf", name="A")
    write_gguf(models_dir / "b.gguf", name="B")
    found = {m.name: m for m in scan([models_dir])}
    return found["A"], found["B"]


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr("llm_workshop.generation.LlamaServerRuntime", FakeRuntime)
    return RuntimeManager()


def test_starts_idle(manager):
    assert manager.status().state == RuntimeState.IDLE
    assert manager.status().model_id is None


def test_load_makes_a_model_resident(manager, models):
    a, _ = models
    status = manager.load(a)

    assert status.state == RuntimeState.READY
    assert status.model_id == a.id
    assert status.model_name == "A"


def test_loading_a_second_model_evicts_the_first(manager, models):
    """VRAM does not multiplex: the previous model must actually be closed, not
    just forgotten."""
    a, b = models
    manager.load(a)
    first = manager._slot.runtime

    manager.load(b)

    assert first.closed is True
    assert manager.status().model_id == b.id


def test_unload_closes_the_runtime(manager, models):
    a, _ = models
    manager.load(a)
    runtime = manager._slot.runtime

    manager.unload()

    assert runtime.closed is True
    assert manager.status().state == RuntimeState.IDLE


def test_a_failed_load_reports_the_error_and_stays_unloaded(manager, models, monkeypatch):
    def explode(model, **kwargs):
        raise GenerationError("ggml_backend_cuda_buffer_type_alloc_buffer: failed")

    monkeypatch.setattr("llm_workshop.generation.LlamaServerRuntime", explode)
    a, _ = models

    status = manager.load(a)

    assert status.state == RuntimeState.ERROR
    assert "failed" in status.detail
    assert manager._slot.runtime is None


def test_a_ready_model_can_still_carry_a_warning(manager, models, monkeypatch):
    """accelerate spilling layers to CPU loads fine and runs 20x slow. Ready, but
    the user needs telling."""

    def with_warning(model, **kwargs):
        return FakeRuntime(model, warning="4 module groups offloaded to CPU")

    monkeypatch.setattr("llm_workshop.generation.LlamaServerRuntime", with_warning)
    a, _ = models

    status = manager.load(a)

    assert status.state == RuntimeState.READY
    assert "offloaded to CPU" in status.detail


def test_generate_streams_events(manager, models):
    a, _ = models
    manager.load(a)

    events = list(manager.generate(a, "PROMPT", [b"img"], Sampling()))

    assert events[0] == {"type": "token", "text": "PROM"}
    assert events[1] == {"type": "token", "text": "|media=1"}
    assert events[-1]["type"] == "done"


def test_generate_without_loading_is_an_error(manager, models):
    a, _ = models
    with pytest.raises(GenerationError, match="not loaded"):
        list(manager.generate(a, "x", [], Sampling()))


def test_generate_against_the_wrong_model_is_an_error(manager, models):
    """The loaded model and the one you are chatting with must be the same, or the
    reply would come from a different model than the inspector is showing."""
    a, b = models
    manager.load(a)

    with pytest.raises(GenerationError, match="is loaded, not"):
        list(manager.generate(b, "x", [], Sampling()))


def test_two_generations_cannot_interleave(manager, models):
    a, _ = models
    manager.load(a)

    first = manager.generate(a, "one", [], Sampling())
    next(first)  # start it, and hold the lock

    with pytest.raises(GenerationError, match="already running"):
        list(manager.generate(a, "two", [], Sampling()))

    list(first)  # drain, releasing the lock
    assert manager.status().generating is False

    # ...and once it is done, the next one is fine.
    assert list(manager.generate(a, "three", [], Sampling()))


def test_the_lock_is_released_even_if_the_client_walks_away(manager, models):
    """A stream abandoned half-way must not wedge the runtime forever."""
    a, _ = models
    manager.load(a)

    stream = manager.generate(a, "one", [], Sampling())
    next(stream)
    stream.close()  # what a disconnect looks like from here

    assert manager.status().generating is False
    assert list(manager.generate(a, "two", [], Sampling()))


def test_cancel_reaches_the_runtime(manager, models):
    a, _ = models
    manager.load(a)

    manager.cancel()

    assert manager._slot.runtime.cancelled is True


def test_load_options_reach_the_runtime(manager, models):
    a, _ = models
    manager.load(a, n_gpu_layers=12, ctx_size=2048)

    assert manager._slot.runtime.kwargs == {"n_gpu_layers": 12, "ctx_size": 2048}

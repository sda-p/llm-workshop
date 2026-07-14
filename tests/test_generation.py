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
    describe_placement,
)


class FakeRuntime:
    """Stands in for llama-server / transformers."""

    def __init__(self, model, **kwargs):
        self.model = model
        self.kwargs = kwargs
        self.closed = False
        self.cancelled = False
        self.warning = kwargs.pop("warning", None)
        # Both real runtimes report where the weights landed; so must the fake, or
        # the manager's reporting goes untested.
        self.placement = describe_placement(kwargs.get("devices") or [])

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
    manager.load(a, n_gpu_layers=12, ctx_size=2048, devices=[1], memory_limits={1: 8_000_000_000})

    assert manager._slot.runtime.kwargs == {
        "n_gpu_layers": 12,
        "ctx_size": 2048,
        "devices": [1],
        "memory_limits": {1: 8_000_000_000},
    }


class TestWeightBudgets:
    """How much of each GPU the *weights* may have.

    accelerate balances weights and knows nothing about the KV cache, which then has
    to live on the same cards. Left alone it fills the smallest GPU to the brim —
    measured: a 12 GB card left with 0.2 GB free, which is a few hundred tokens of
    context and no more.
    """

    def _devices(self, monkeypatch, *free_gb):
        from llm_workshop.generation import Device

        devices = [
            Device(index=i, name=f"GPU{i}", total_bytes=int(gb * 1e9), free_bytes=int(gb * 1e9))
            for i, gb in enumerate(free_gb)
        ]
        monkeypatch.setattr("llm_workshop.generation.cuda_devices", lambda: devices)

    def test_a_share_of_each_card_is_held_back_by_default(self, monkeypatch):
        """A fraction, not a fixed number of bytes: the KV cache a card needs is
        proportional to the layers it holds, so reserving the same share everywhere
        keeps the leftovers in proportion instead of starving the small card."""
        from llm_workshop.generation import weight_budgets

        self._devices(monkeypatch, 24, 12)
        budgets = weight_budgets([0, 1], None)

        assert budgets[0] == pytest.approx(int(24e9) * 0.75, rel=0.01)
        assert budgets[1] == pytest.approx(int(12e9) * 0.75, rel=0.01)

    def test_an_explicit_cap_is_taken_at_face_value(self, monkeypatch):
        """You set it, you meant it — including a tight one you want to measure."""
        from llm_workshop.generation import weight_budgets

        self._devices(monkeypatch, 24, 12)

        budgets = weight_budgets([0, 1], {1: 8_000_000_000})

        assert budgets[1] == 8_000_000_000
        # the uncapped device keeps its default share
        assert budgets[0] == pytest.approx(int(24e9) * 0.75, rel=0.01)

    def test_a_cap_cannot_exceed_what_is_free(self, monkeypatch):
        from llm_workshop.generation import weight_budgets

        self._devices(monkeypatch, 24, 12)

        assert weight_budgets([1], {1: 99_000_000_000})[1] == int(12e9)

    def test_a_cap_shrinks_the_card_when_planning(self, monkeypatch, models):
        """A capped 24 GB card is not a 24 GB card. If the model no longer fits on
        one, it has to spread."""
        from llm_workshop.generation import plan_devices

        self._devices(monkeypatch, 24, 12)
        a, _ = models
        object.__setattr__(a, "size_bytes", int(10e9))  # would fit on cuda:0 uncapped

        assert plan_devices(a)[0] == [0]
        assert plan_devices(a, limits={0: 4_000_000_000})[0] == [0, 1]


def test_placement_is_reported(manager, models):
    a, _ = models
    status = manager.load(a, devices=[0])

    assert status.placement == "cuda:0"
    assert status.placement_reason == "as requested"


class TestPlanDevices:
    """Which GPUs a model lands on.

    Both backends spread across every GPU they can see by default. For a model that
    fits on one card that is strictly a loss — every forward pass then pays PCIe
    for the privilege — and it is the friction that motivated all of this.
    """

    def _devices(self, monkeypatch, *free_gb):
        from llm_workshop.generation import Device

        devices = [
            Device(index=i, name=f"GPU{i}", total_bytes=int(gb * 1e9), free_bytes=int(gb * 1e9))
            for i, gb in enumerate(free_gb)
        ]
        monkeypatch.setattr("llm_workshop.generation.cuda_devices", lambda: devices)

    def test_a_model_that_fits_on_one_gpu_goes_on_one_gpu(self, monkeypatch, models):
        from llm_workshop.generation import plan_devices

        self._devices(monkeypatch, 24, 12)
        a, _ = models
        object.__setattr__(a, "size_bytes", int(8e9))

        chosen, reason = plan_devices(a)

        assert chosen == [0]
        assert "no cross-GPU transfers" in reason

    def test_the_roomiest_card_wins(self, monkeypatch, models):
        from llm_workshop.generation import plan_devices

        self._devices(monkeypatch, 12, 24)  # the big one is second
        a, _ = models
        object.__setattr__(a, "size_bytes", int(15e9))

        assert plan_devices(a)[0] == [1]

    def test_a_model_too_big_for_one_card_is_spread(self, monkeypatch, models):
        from llm_workshop.generation import plan_devices

        self._devices(monkeypatch, 24, 12)
        a, _ = models
        object.__setattr__(a, "size_bytes", int(30e9))

        chosen, reason = plan_devices(a)

        assert chosen == [0, 1]
        assert "spreading" in reason

    def test_an_explicit_request_always_wins(self, monkeypatch, models):
        """Including a deliberately bad one: setting up the slow case on purpose is
        a thing you might well want to measure."""
        from llm_workshop.generation import plan_devices

        self._devices(monkeypatch, 24, 12)
        a, _ = models
        object.__setattr__(a, "size_bytes", int(4e9))  # would fit on one

        assert plan_devices(a, requested=[0, 1]) == ([0, 1], "as requested")
        assert plan_devices(a, requested=[]) == ([], "as requested")

    def test_no_gpus_means_cpu(self, monkeypatch, models):
        from llm_workshop.generation import plan_devices

        self._devices(monkeypatch)
        a, _ = models

        chosen, reason = plan_devices(a)

        assert chosen == []
        assert "CPU" in reason

    def test_dtype_changes_the_estimate_for_a_checkpoint(self, models_dir):
        """float32 doubles a bf16 checkpoint's footprint, and that can be the
        difference between one card and two."""
        from conftest import write_hf_checkpoint

        from llm_workshop.discovery import scan
        from llm_workshop.generation import estimated_vram

        write_hf_checkpoint(models_dir / "repo")
        model = scan([models_dir])[0]
        object.__setattr__(model, "parameters", int(8e9))

        assert estimated_vram(model, "float32") > estimated_vram(model, "bfloat16")


class TestFiniteLogits:
    """The guard that stops NaN logits reaching torch.multinomial.

    A device-side assert there does not raise a catchable error so much as poison
    the CUDA context for the rest of the process — including the call that would
    have freed the VRAM.
    """

    def _guard(self, dtype):
        import torch

        from llm_workshop.generation import _FiniteLogits

        return _FiniteLogits(dtype, torch), torch

    def test_negative_infinity_is_allowed(self):
        """top-k and top-p mask rejected tokens with -inf, and custom processors run
        *after* them. A plain isfinite() check here rejects every sampled
        generation there has ever been."""
        guard, torch = self._guard(None)
        scores = torch.tensor([[1.0, float("-inf"), 2.0, float("-inf")]])

        assert guard(None, scores) is scores

    def test_nan_is_refused(self):
        guard, torch = self._guard(None)
        scores = torch.tensor([[1.0, float("nan"), 2.0]])

        with pytest.raises(GenerationError, match="non-finite logits"):
            guard(None, scores)

    def test_positive_infinity_is_refused(self):
        """+inf softmaxes to NaN, so it is just as fatal as NaN itself."""
        guard, torch = self._guard(None)
        scores = torch.tensor([[1.0, float("inf")]])

        with pytest.raises(GenerationError, match="non-finite logits"):
            guard(None, scores)

    def test_float16_gets_the_actionable_hint(self):
        """The overflow means one thing in practice: the checkpoint is in a dtype it
        cannot survive. Gemma ships float16 and is trained in bfloat16."""
        import torch

        guard, _ = self._guard(torch.float16)
        scores = torch.tensor([[float("nan")]])

        with pytest.raises(GenerationError, match="bfloat16"):
            guard(None, scores)

    def test_ordinary_logits_pass_straight_through(self):
        guard, torch = self._guard(None)
        scores = torch.tensor([[0.1, 0.2, 0.3]])

        assert guard(None, scores) is scores

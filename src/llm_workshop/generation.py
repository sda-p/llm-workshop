"""Running the models.

Both backends are fed **the prompt string the inspector shows** — never a
conversation we hand off for someone else to template. That is the whole promise
of the tool, and it is why we drive llama.cpp through ``/completion`` (raw prompt)
rather than ``/v1/chat/completions`` (which would apply its own template), and why
the transformers path tokenizes our rendered text instead of calling
``apply_chat_template`` again.

One model is resident at a time. VRAM does not multiplex, and a workshop that
silently loaded a second 15B model beside the first would just OOM.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum

import httpx

from . import paths
from .adapters import Adapter
from .discovery import Model
from .media import MEDIA_MARKER, Media, decode_audio, decode_video, load_image

log = logging.getLogger(__name__)

#: How long to wait for a backend to become ready. A cold 15B read off a spinning
#: disk genuinely takes minutes.
LOAD_TIMEOUT = 600

#: Generation events sent to the client, as-is, over SSE.
Event = dict[str, object]


class RuntimeState(str, Enum):
    IDLE = "idle"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"


@dataclass(slots=True)
class Sampling:
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 40
    repeat_penalty: float = 1.05
    max_tokens: int = 512
    seed: int | None = None


@dataclass(slots=True)
class RuntimeStatus:
    state: RuntimeState = RuntimeState.IDLE
    model_id: str | None = None
    model_name: str | None = None
    backend: str | None = None
    detail: str | None = None
    generating: bool = False
    #: Where the weights actually landed, e.g. "cuda:0".
    placement: str | None = None
    #: Why they landed there — the interesting half when it was our choice.
    placement_reason: str | None = None
    #: Free VRAM per GPU once the weights are in. What is left here is what the
    #: context has to live in.
    free_after_load: dict[int, int] = field(default_factory=dict)
    #: The LoRA adapter applied on top of the base, if any.
    lora: str | None = None


class GenerationError(RuntimeError):
    pass


class Runtime(ABC):
    """A loaded model that can be prompted."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self._cancel = threading.Event()

    @abstractmethod
    def generate(self, prompt: str, media: list[Media], sampling: Sampling) -> Iterator[Event]: ...

    @abstractmethod
    def close(self) -> None: ...

    def cancel(self) -> None:
        self._cancel.set()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ------------------------------------------------------------------ placement


@dataclass(slots=True)
class Device:
    index: int
    name: str
    total_bytes: int
    free_bytes: int


def cuda_devices() -> list[Device]:
    """The GPUs, with what is actually free on them right now."""
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []

    devices = []
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        devices.append(
            Device(
                index=index,
                name=torch.cuda.get_device_properties(index).name,
                total_bytes=int(total),
                free_bytes=int(free),
            )
        )
    return devices


_BYTES_PER_PARAM = {"float32": 4, "float16": 2, "bfloat16": 2}

#: KV cache, activations, and the allocator's slack. Crude, but it only has to be
#: good enough to answer "does this obviously fit on one card".
_OVERHEAD_BYTES = 2_000_000_000
_OVERHEAD_FACTOR = 1.05

#: Share of each GPU held back from the weights, so the context has somewhere to go.
#:
#: accelerate balances *weights* and knows nothing about the KV cache -- which then
#: has to live on whichever card holds the layer. Left alone it fills the smallest
#: GPU to the brim: measured on a 3090 + 3060, the 3060 came back with 0.2 GB free,
#: which is a few hundred tokens of context and no more.
#:
#: A *fraction* rather than a fixed number of bytes, because the KV cache a card
#: needs is proportional to the layers it holds, which is proportional to how much
#: of it we filled. Reserving the same share everywhere keeps the leftovers in
#: proportion too, instead of starving the small card.
_RESERVE_FRACTION = 0.25
_RESERVE_FLOOR = 1_000_000_000

#: How the two backends spell a per-GPU cap.
MemoryLimits = dict[int, int]


def estimated_vram(model: Model, dtype: str = "auto") -> int:
    """Roughly what this model will need resident."""
    weights = model.size_bytes
    # Only meaningful for a checkpoint: a GGUF's file size *is* its resident size,
    # and multiplying a quantized model's parameter count by 2 would be nonsense.
    if model.format == "hf" and dtype != "auto" and model.parameters:
        weights = model.parameters * _BYTES_PER_PARAM.get(dtype, 2)
    return int(weights * _OVERHEAD_FACTOR) + _OVERHEAD_BYTES


def capacity(device: Device, limits: MemoryLimits | None) -> int:
    """How much of a GPU we are willing to use."""
    limit = (limits or {}).get(device.index)
    return min(device.free_bytes, limit) if limit else device.free_bytes


def weight_budgets(devices: list[int], limits: MemoryLimits | None) -> MemoryLimits:
    """What each GPU may spend on *weights*.

    An explicit cap is taken at face value -- you set it, you meant it, including a
    tight one you want to measure. Otherwise hold back a share of the card so the
    context has somewhere to live.
    """
    free = {d.index: d.free_bytes for d in cuda_devices()}
    budgets: MemoryLimits = {}
    for index in devices:
        available = free.get(index, 0)
        explicit = (limits or {}).get(index)
        if explicit:
            budgets[index] = min(explicit, available)
        else:
            reserve = max(_RESERVE_FLOOR, int(available * _RESERVE_FRACTION))
            budgets[index] = max(available - reserve, 0)
    return budgets


def plan_devices(
    model: Model,
    dtype: str = "auto",
    requested: list[int] | None = None,
    limits: MemoryLimits | None = None,
) -> tuple[list[int], str]:
    """Decide which GPUs to put a model on.

    Both backends spread a model across every GPU they can see by default, and for
    a model that fits on one card that is strictly a loss: every forward pass then
    pays for cross-device transfers over PCIe. So when it fits on one, use one.

    An explicit request always wins -- the point of the tool is to let you set up
    the case you want to measure, including a deliberately bad one.
    """
    if requested is not None:
        return requested, "as requested"

    devices = cuda_devices()
    if not devices:
        return [], "no CUDA devices — running on CPU"

    needed = estimated_vram(model, dtype)
    # A cap makes a card smaller, so it has to count when deciding whether the model
    # fits on one.
    for device in sorted(devices, key=lambda d: -capacity(d, limits)):
        if capacity(device, limits) >= needed:
            return [device.index], f"fits on cuda:{device.index} — no cross-GPU transfers"

    return (
        [d.index for d in devices],
        f"needs ~{needed / 1e9:.1f} GB, more than any single GPU has free — spreading",
    )


def describe_placement(devices: list[int]) -> str:
    if not devices:
        return "cpu"
    return ", ".join(f"cuda:{index}" for index in devices)


def _die_with_parent():
    """Ask the kernel to SIGTERM the child if we die.

    Without this, a backend that is SIGKILLed (or crashes hard enough to skip
    atexit) strands a llama-server holding every byte of VRAM it had loaded, and
    the next run finds the GPU mysteriously full. Linux-only; elsewhere the atexit
    hook is the whole story.

    libc and the constant are resolved at import time: preexec_fn runs between
    fork and exec, where doing real work in a threaded process invites deadlock.
    """
    if sys.platform != "linux":
        return None

    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return None

    PR_SET_PDEATHSIG = 1

    def hook() -> None:
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)

    return hook


_PDEATHSIG_HOOK = _die_with_parent()


# ---------------------------------------------------------------- llama.cpp


class LlamaServerRuntime(Runtime):
    """A llama-server subprocess, driven over HTTP.

    We POST to ``/completion`` with the rendered prompt verbatim. Images ride
    along in ``multimodal_data``, and mtmd swaps each ``<__media__>`` marker in the
    prompt for the model's real image tokens.
    """

    def __init__(
        self,
        model: Model,
        *,
        n_gpu_layers: int = 999,
        ctx_size: int = 8192,
        devices: list[int] | None = None,
        memory_limits: MemoryLimits | None = None,
    ) -> None:
        super().__init__(model)
        self.devices = devices if devices is not None else []
        self.placement = describe_placement(self.devices)
        self.warning: str | None = None
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self._client = httpx.Client(timeout=httpx.Timeout(None, connect=10))

        binary = paths.llama_binary("llama-server")
        if not binary.is_file():
            raise GenerationError("llama.cpp is not built — run scripts/build-llama.sh")

        command = [
            str(binary),
            "-m",
            str(model.path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-ngl",
            str(n_gpu_layers),
            "-c",
            str(ctx_size),
            # We never use llama-server's chat endpoints -- we render the template
            # ourselves and POST a raw prompt to /completion. Leaving jinja on only
            # creates a way to fail: llama.cpp compiles the model's template at
            # startup and *refuses to boot* if its parser cannot handle it.
            # Apriel-1.6 is exactly such a model ("Unable to generate parser for
            # this template"), and it runs perfectly well here regardless.
            "--no-jinja",
        ]
        if model.projector:
            # Without this the model is text-only, however many images you send.
            command += ["--mmproj", str(model.projector.path)]

        # llama.cpp's lever is --tensor-split: proportions of the *layers*, in the
        # order of the visible devices. Turn the per-GPU budgets into that ratio, so
        # a card you capped ends up holding proportionally fewer layers (and keeps
        # the rest of its VRAM for the KV cache).
        if len(self.devices) > 1:
            budgets = weight_budgets(self.devices, memory_limits)
            total = sum(budgets.values())
            if total > 0:
                split = ",".join(f"{budgets[d] / total:.4f}" for d in self.devices)
                command += ["--tensor-split", split]

        # llama.cpp randomises its media marker per process (`<__media_XXXX__>`)
        # so that text arriving from an untrusted user cannot forge an image slot.
        # We have to know the marker *before* the server exists -- it goes into the
        # prompt the renderer builds and the inspector displays -- so pin it.
        # The trade-off is real but right for a local workbench: type the marker
        # into a message yourself and you will confuse the tokenizer, and you will
        # also see it sitting there in the raw context.
        environment = {**os.environ, "LLAMA_MEDIA_MARKER": MEDIA_MARKER}

        # llama.cpp layer-splits across every GPU it can see, so the way to keep a
        # model on one card is to only show it one card. CUDA_VISIBLE_DEVICES is
        # the whole mechanism -- no -ts/-mg juggling, and the indices llama.cpp
        # reports stay 0..n-1 of what we selected.
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(d) for d in self.devices)

        log.info("starting llama-server on :%d for %s (%s)", self.port, model.name, self.placement)
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
            preexec_fn=_PDEATHSIG_HOOK,  # noqa: PLW1509 — see _die_with_parent
        )
        # llama-server is chatty on stderr and that is where load failures show up.
        # Keep the tail so a failed start can say why.
        self._log: list[str] = []
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()

        try:
            self._await_ready()
        except Exception:
            self.close()
            raise

    def _drain(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            self._log.append(line.rstrip())
            del self._log[:-200]

    def _tail(self, lines: int = 12) -> str:
        return "\n".join(self._log[-lines:])

    def _await_ready(self) -> None:
        deadline = time.monotonic() + LOAD_TIMEOUT
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise GenerationError(f"llama-server exited while loading:\n{self._tail()}")
            try:
                response = self._client.get(f"{self.base}/health", timeout=2)
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass  # not up yet
            time.sleep(0.4)
        raise GenerationError(f"llama-server did not come up within {LOAD_TIMEOUT}s")

    def generate(self, prompt: str, media: list[Media], sampling: Sampling) -> Iterator[Event]:
        import base64

        self._cancel.clear()

        # The object form of "prompt" is what carries attachments. mtmd sniffs the
        # bytes to tell a picture from a sound, so image and audio ride the same
        # channel here -- unlike the transformers side.
        if media:
            payload_prompt: object = {
                "prompt_string": prompt,
                "multimodal_data": [base64.b64encode(item.data).decode() for item in media],
            }
        else:
            payload_prompt = prompt

        payload = {
            "prompt": payload_prompt,
            "stream": True,
            "n_predict": sampling.max_tokens,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "repeat_penalty": sampling.repeat_penalty,
            "cache_prompt": True,
        }
        if sampling.seed is not None:
            payload["seed"] = sampling.seed

        started = time.monotonic()
        produced = 0
        text: list[str] = []
        stop_reason = "eos"

        with self._client.stream("POST", f"{self.base}/completion", json=payload) as response:
            if response.status_code != 200:
                response.read()
                raise GenerationError(f"llama-server rejected the prompt: {response.text}")

            for line in response.iter_lines():
                if self._cancel.is_set():
                    stop_reason = "cancelled"
                    break
                if not line.startswith("data: "):
                    continue

                chunk = json.loads(line[6:])
                if chunk.get("content"):
                    piece = chunk["content"]
                    text.append(piece)
                    produced += 1
                    yield {"type": "token", "text": piece}

                if chunk.get("stop"):
                    produced = chunk.get("tokens_predicted", produced)
                    # llama.cpp reports "eos" | "word" | "limit". Calling a
                    # truncated generation "eos" would hide the fact that the
                    # answer was cut off at max_tokens.
                    stop_reason = {
                        "limit": "length",
                        "word": "stop_word",
                    }.get(chunk.get("stop_type", ""), "eos")
                    break

        yield _done(text, produced, stop_reason, started)

    def close(self) -> None:
        self.cancel()
        self._client.close()
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5)


# ------------------------------------------------------------- transformers


class TransformersRuntime(Runtime):
    """A model in-process, streamed with TextIteratorStreamer."""

    def __init__(
        self,
        model: Model,
        *,
        devices: list[int] | None = None,
        dtype: str = "auto",
        memory_limits: MemoryLimits | None = None,
        lora: Adapter | None = None,
    ) -> None:
        super().__init__(model)
        import torch
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer

        self._torch = torch
        path = str(model.path)
        self.dtype_request = dtype
        resolved: object = dtype
        if dtype != "auto":
            resolved = getattr(torch, dtype, None)
            if resolved is None:
                raise GenerationError(f"unknown dtype {dtype!r}")

        # `device_map="auto"` spreads a model over every visible GPU whether or not
        # it needs to, and then every forward pass pays PCIe for the privilege.
        # Pinning to a single card is `{"": index}` — not "auto" with a hint.
        devices = devices if devices is not None else []
        self.devices = devices
        self.placement = describe_placement(devices)

        max_memory: dict[int | str, int] | None = None
        limited = {i: v for i, v in (memory_limits or {}).items() if v}

        if not devices:
            device_map: object = {"": "cpu"}
        elif len(devices) == 1 and devices[0] not in limited:
            device_map = {"": devices[0]}
        else:
            # "sequential", not "auto". In accelerate, "auto" means *balanced*: it
            # recomputes the per-GPU budgets to spread the weights evenly and treats
            # whatever you passed as advice. On unequal cards that is exactly wrong
            # -- it fills the small GPU to the brim (measured: 0.2 GB left on a
            # 12 GB card) while leaving the big one half empty, and then offloads the
            # remainder to *disk*. "sequential" honours max_memory literally: fill
            # each card up to its budget, in order.
            device_map = "sequential"
            max_memory = dict(weight_budgets(devices, memory_limits))

        self.weight_budgets = dict(max_memory) if max_memory else {}

        config = AutoConfig.from_pretrained(path)
        self.is_multimodal = bool(model.modalities) or hasattr(config, "vision_config")

        if self.is_multimodal:
            from transformers import AutoModelForImageTextToText

            self.processor = AutoProcessor.from_pretrained(path)
            self.tokenizer = getattr(
                self.processor, "tokenizer", None
            ) or AutoTokenizer.from_pretrained(path)
            loader = AutoModelForImageTextToText
        else:
            from transformers import AutoModelForCausalLM

            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            loader = AutoModelForCausalLM

        # The rate the audio encoder was trained at -- ask it, never assume.
        # Resample to anything else and the model hears the sound at the wrong
        # speed, which it will happily describe rather than complain about.
        extractor = getattr(self.processor, "feature_extractor", None)
        self.audio_sample_rate = int(getattr(extractor, "sampling_rate", 16000) or 16000)

        # Likewise the frame count: the video processor samples a fixed number and
        # refuses a clip that has fewer, so we have to know what it wants.
        video_processor = getattr(self.processor, "video_processor", None)
        self.video_frames = int(getattr(video_processor, "num_frames", 32) or 32)

        log.info(
            "loading %s with %s (dtype=%s, %s)",
            model.name,
            loader.__name__,
            dtype,
            self.placement,
        )
        self.net = loader.from_pretrained(
            path, dtype=resolved, device_map=device_map, max_memory=max_memory
        )

        # Read placement off the *base* model, before any adapter wraps it: the
        # device map lives on the base, and once a PeftModel is in front, its
        # attribute forwarding can obscure where the weights actually sit.
        #
        # accelerate will quietly spill layers to CPU rather than fail when the
        # weights do not fit in VRAM, and the result is a model that works but
        # runs ~20x slower. That is worth saying out loud rather than leaving the
        # user to wonder why a 9B model crawls.
        assignment = getattr(self.net, "hf_device_map", None) or {}
        spilled = [str(d) for d in assignment.values() if str(d) in ("cpu", "disk")]
        self.warning: str | None = None
        if spilled and devices:
            where = " and ".join(sorted(set(spilled)))
            self.warning = (
                f"{len(spilled)} of {len(assignment)} module groups did not fit in VRAM and were "
                f"offloaded to {where} — generation will be slow. Raise a device's memory limit, "
                f"pick more GPUs, or load a quantized GGUF instead."
            )
            log.warning("%s: %s", model.name, self.warning)

        # Report where the weights actually landed, not where we asked for them.
        used = {str(d) for d in assignment.values()} if assignment else set()
        if used:
            self.placement = ", ".join(sorted(f"cuda:{d}" if d.isdigit() else d for d in used))

        # Where inputs must be fed. Captured from the base before wrapping, so it
        # does not depend on PeftModel forwarding `.device` through to the base.
        self.input_device = self.net.device

        # Apply the LoRA on top of the base, if one was chosen. This turns
        # ``self.net`` into a PeftModel that delegates generation to the base but
        # adds the adapter's low-rank deltas to every forward pass.
        self.lora_name: str | None = None
        if lora is not None:
            self.net = self._apply_lora(model, lora)

        self.net.eval()
        self.dtype = next(self.net.parameters()).dtype

    def _apply_lora(self, model: Model, lora: Adapter):
        """Wrap the base model in the adapter, and flag where the adapter and the
        base disagree about how they should be prompted.

        A LoRA only changes *weights*. The template and vocabulary the inspector
        shows still come from the base checkpoint, which is correct as long as the
        fine-tune did not change them — so when it did, say so rather than quietly
        show a prompt the adapter was not trained on.
        """
        from peft import PeftModel

        log.info("applying LoRA %s (r=%s) onto %s", lora.name, lora.r, model.name)
        try:
            net = PeftModel.from_pretrained(self.net, str(lora.path))
        except Exception as exc:  # noqa: BLE001 — reshaped into a GenerationError
            raise GenerationError(
                f"could not apply LoRA '{lora.name}': {exc}. It was trained against "
                f"{lora.base_model or 'an unknown base'}; a LoRA only fits the model it was "
                f"trained on."
            ) from exc
        self.lora_name = lora.name

        notes: list[str] = []
        if lora.base_model_id and lora.base_model_id != model.id:
            notes.append(
                f"this adapter names a different base ({lora.base_model}); it loaded onto "
                f"{model.name} regardless, so the layer shapes lined up — but the weights it "
                "expects may not be these."
            )
        if (
            lora.template
            and model.chat_template
            and lora.template.strip() != model.chat_template.strip()
        ):
            notes.append(
                f"the adapter ships its own chat template, which differs from {model.name}'s — "
                "the inspector shows the base template, not the adapter's."
            )
        if lora.changes_vocabulary:
            notes.append(
                "the adapter saved its own embeddings/output head, so the tokenizer and "
                "vocabulary shown here are the base's and may not match."
            )
        if notes:
            note = "LoRA note: " + " ".join(notes)
            self.warning = f"{self.warning} {note}" if self.warning else note
            log.warning("%s + %s: %s", model.name, lora.name, note)

        return net

    def generate(self, prompt: str, media: list[Media], sampling: Sampling) -> Iterator[Event]:
        from threading import Thread

        from transformers import TextIteratorStreamer

        self._cancel.clear()

        # add_special_tokens=False, always: the chat template has already placed
        # every special token. Letting the tokenizer add its own is how a prompt
        # ends up with two BOS.
        if media and self.processor is not None:
            # `images=` and `audio=` are separate arguments, and the processor pairs
            # the Nth image with the Nth image placeholder in the text. So the
            # payloads have to be split by kind, in order.
            attachments: dict[str, list] = {}
            images = [load_image(m.data) for m in media if m.kind == "image"]
            if images:
                attachments["images"] = images

            sounds = [
                decode_audio(m.data, self.audio_sample_rate) for m in media if m.kind == "audio"
            ]
            if sounds:
                attachments["audio"] = sounds

            clips = [decode_video(m.data, self.video_frames) for m in media if m.kind == "video"]
            if clips:
                attachments["videos"] = [clip.frames for clip in clips]
                # Without this the processor guesses 24 fps and builds the frame
                # timestamps it shows the model out of the guess -- a 60 fps clip
                # then reads as running at less than half speed.
                attachments["video_metadata"] = [
                    {
                        "fps": clip.fps,
                        "duration": clip.duration,
                        "total_num_frames": len(clip.frames),
                    }
                    for clip in clips
                ]

            # The processor expands each placeholder the template emitted into
            # however many tokens this model spends per image or per second of
            # audio, and builds the pixel_values / input_features to match.
            inputs = self.processor(
                text=prompt, **attachments, return_tensors="pt", add_special_tokens=False
            )
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)

        # Move *and cast*. The processor hands back float32 pixel_values whatever
        # the model's dtype is, and feeding those to a half-precision vision tower
        # is not something transformers fixes for you. Integer tensors (input_ids,
        # attention_mask, token_type_ids) must keep their dtype.
        inputs = {
            key: (
                value.to(self.input_device, dtype=self.dtype)
                if value.is_floating_point()
                else value.to(self.input_device)
            )
            for key, value in inputs.items()
        }
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            # Special tokens are not noise here, they are the subject. The only
            # thing we drop is the trailing stop token, below, so the chat bubble
            # matches what llama.cpp returns.
            skip_special_tokens=False,
        )

        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=sampling.max_tokens,
            do_sample=sampling.temperature > 0,
            temperature=sampling.temperature or None,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            repetition_penalty=sampling.repeat_penalty,
            stopping_criteria=[_CancelCriteria(self._cancel)],
            logits_processor=[_FiniteLogits(self.dtype, self._torch)],
        )
        if sampling.seed is not None:
            self._torch.manual_seed(sampling.seed)

        errors: list[BaseException] = []

        def run() -> None:
            try:
                with self._torch.inference_mode():
                    self.net.generate(**kwargs)
            except BaseException as exc:  # noqa: BLE001 — reported to the caller
                errors.append(exc)
            finally:
                streamer.end()

        worker = Thread(target=run, daemon=True)
        worker.start()

        started = time.monotonic()
        produced = 0
        text: list[str] = []

        stop_strings = {t for t in (self.tokenizer.eos_token, self.tokenizer.pad_token) if t}

        for piece in streamer:
            if not piece:
                continue
            # Drop a trailing stop token rather than showing it as generated text.
            for stop in stop_strings:
                if piece.endswith(stop):
                    piece = piece[: -len(stop)]
            if piece:
                text.append(piece)
                produced += 1
                yield {"type": "token", "text": piece}

        worker.join(timeout=5)
        if errors:
            failure = errors[0]
            # Our own errors already say what they mean; only a raw torch exception
            # needs its class name spelled out.
            if isinstance(failure, GenerationError):
                raise failure
            raise GenerationError(f"{type(failure).__name__}: {failure}")

        stop_reason = "cancelled" if self._cancel.is_set() else "eos"
        event = _done(text, produced, stop_reason, started)
        event["prompt_tokens"] = prompt_tokens
        yield event

    def close(self) -> None:
        self.cancel()

        # Drop every reference without binding one to a local: `net = self.net;
        # del self.net` looks like it frees the model, but `net` keeps it alive
        # through the gc.collect() below, so the VRAM never comes back.
        self.net = None
        self.processor = None
        self.tokenizer = None

        import gc

        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class _CancelCriteria:
    """StoppingCriteria that watches an Event, so Stop actually stops."""

    def __init__(self, cancel: threading.Event) -> None:
        self.cancel = cancel

    def __call__(self, input_ids, scores, **kwargs) -> bool:  # noqa: ANN001, ARG002
        return self.cancel.is_set()


class _FiniteLogits:
    """Refuse to sample from NaN.

    A model that overflows produces non-finite logits, and torch.multinomial
    answers that with a *device-side assert* -- which does not raise a catchable
    Python error so much as poison the CUDA context for the rest of the process:
    every later call fails, including the one that would have freed the VRAM.

    Catching it one step earlier turns an unrecoverable server into an error
    message. And the message can be a useful one, because in practice this means
    exactly one thing: the checkpoint is running in a dtype it cannot survive.
    Gemma is the standard example -- trained in bfloat16, shipped with
    ``"dtype": "float16"`` in its config, and float16 overflows in the vision tower
    while text-only generation looks perfectly fine.
    """

    def __init__(self, dtype, torch) -> None:  # noqa: ANN001
        self.dtype = dtype
        self._torch = torch

    def __call__(self, input_ids, scores):  # noqa: ANN001, ARG002
        # NaN and +inf only. Custom processors run *after* the built-in ones, and
        # top-k/top-p mask the tokens they reject by setting them to -inf -- so a
        # plain isfinite() check here rejects every sampled generation there has
        # ever been. -inf is the machinery working; NaN is the model dying.
        torch = self._torch
        if not (torch.isnan(scores).any() or torch.isposinf(scores).any()):
            return scores

        hint = ""
        if self.dtype == torch.float16:
            hint = (
                " The model is loaded as float16; models trained in bfloat16 "
                "(Gemma among them) overflow in it. Reload with dtype=bfloat16."
            )
        raise GenerationError(f"the model produced non-finite logits.{hint}")


def _done(text: list[str], tokens: int, stop_reason: str, started: float) -> Event:
    elapsed = max(time.monotonic() - started, 1e-6)
    return {
        "type": "done",
        "text": "".join(text),
        "tokens": tokens,
        "stop_reason": stop_reason,
        "elapsed": round(elapsed, 3),
        "tokens_per_second": round(tokens / elapsed, 1) if tokens else 0.0,
    }


# ------------------------------------------------------------------ manager


@dataclass
class _Slot:
    runtime: Runtime | None = None
    status: RuntimeStatus = field(default_factory=RuntimeStatus)


class RuntimeManager:
    """Holds the one resident model."""

    def __init__(self) -> None:
        self._slot = _Slot()
        self._lock = threading.Lock()
        # Held for the duration of a generation, so a second Send cannot interleave
        # tokens from two requests into one stream.
        self._generating = threading.Lock()

    def status(self) -> RuntimeStatus:
        with self._lock:
            status = self._slot.status
            return RuntimeStatus(
                state=status.state,
                model_id=status.model_id,
                model_name=status.model_name,
                backend=status.backend,
                detail=status.detail,
                generating=self._generating.locked(),
                placement=status.placement,
                placement_reason=status.placement_reason,
                free_after_load=status.free_after_load,
                lora=status.lora,
            )

    def load(
        self,
        model: Model,
        *,
        n_gpu_layers: int = 999,
        ctx_size: int = 8192,
        devices: list[int] | None = None,
        dtype: str = "auto",
        memory_limits: MemoryLimits | None = None,
        lora: Adapter | None = None,
    ) -> RuntimeStatus:
        """Load a model, replacing whatever was resident. Blocking."""
        # Validate before evicting the resident model: a request we cannot honour
        # should leave whatever is loaded exactly where it is.
        if lora is not None and model.format != "hf":
            raise GenerationError(
                f"LoRA adapters apply to transformers checkpoints; {model.name} is a "
                f"{model.format.upper()} run through llama.cpp."
            )

        with self._lock:
            if self._slot.status.state == RuntimeState.LOADING:
                raise GenerationError("a model is already loading")
            self._unload_locked()
            self._slot.status = RuntimeStatus(
                state=RuntimeState.LOADING,
                model_id=model.id,
                model_name=model.name,
                backend=model.backend,
            )

        chosen, reason = plan_devices(model, dtype, devices, memory_limits)
        log.info("%s -> %s (%s)", model.name, describe_placement(chosen), reason)

        try:
            runtime: Runtime = (
                LlamaServerRuntime(
                    model,
                    n_gpu_layers=n_gpu_layers,
                    ctx_size=ctx_size,
                    devices=chosen,
                    memory_limits=memory_limits,
                )
                if model.format == "gguf"
                else TransformersRuntime(
                    model, devices=chosen, dtype=dtype, memory_limits=memory_limits, lora=lora
                )
            )
        except Exception as exc:  # noqa: BLE001 — surfaced to the client
            log.exception("failed to load %s", model.name)
            with self._lock:
                self._slot.runtime = None
                self._slot.status = RuntimeStatus(
                    state=RuntimeState.ERROR,
                    model_id=model.id,
                    model_name=model.name,
                    backend=model.backend,
                    detail=str(exc),
                )
            return self.status()

        with self._lock:
            self._slot.runtime = runtime
            self._slot.status = RuntimeStatus(
                state=RuntimeState.READY,
                model_id=model.id,
                model_name=model.name,
                backend=model.backend,
                # A model that loaded but spilled to CPU is "ready" and 20x slow.
                detail=getattr(runtime, "warning", None),
                placement=getattr(runtime, "placement", None),
                placement_reason=reason,
                # What is left on each card *after* the weights. This is the number
                # that decides how much context you get, and the only honest way to
                # tune a cap is to watch it move.
                free_after_load={d.index: d.free_bytes for d in cuda_devices()},
                lora=getattr(runtime, "lora_name", None),
            )
        return self.status()

    def _unload_locked(self) -> None:
        if self._slot.runtime is not None:
            try:
                self._slot.runtime.close()
            except Exception:  # noqa: BLE001
                log.exception("error while unloading")
            self._slot.runtime = None
        self._slot.status = RuntimeStatus()

    def unload(self) -> RuntimeStatus:
        with self._lock:
            self._unload_locked()
        return self.status()

    def cancel(self) -> None:
        with self._lock:
            if self._slot.runtime is not None:
                self._slot.runtime.cancel()

    def generate(
        self, model: Model, prompt: str, media: list[Media], sampling: Sampling
    ) -> Iterator[Event]:
        with self._lock:
            runtime = self._slot.runtime
            state = self._slot.status
        if runtime is None or state.state != RuntimeState.READY:
            raise GenerationError(f"{model.name} is not loaded — load it first")
        if state.model_id != model.id:
            raise GenerationError(f"{state.model_name} is loaded, not {model.name}")

        if not self._generating.acquire(blocking=False):
            raise GenerationError("a generation is already running")
        try:
            yield from runtime.generate(prompt, media, sampling)
        finally:
            self._generating.release()


#: Process-wide. One model, one machine.
manager = RuntimeManager()

# A llama-server that outlives us keeps every byte of VRAM it loaded. Give it back
# on the way out -- Ctrl-C, SIGTERM from a supervisor, and unhandled exceptions all
# run atexit. A SIGKILL does not, which is what _die_with_parent is for.
atexit.register(manager.unload)

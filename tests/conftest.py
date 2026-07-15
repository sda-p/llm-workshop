"""Fixtures that build real model files on disk.

The GGUF fixtures are written with the official ``gguf.GGUFWriter``, so the tests
check our reader against the reference implementation rather than against our own
idea of the format.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFWriter

TINY_TEMPLATE = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"


#: gguf.TokenType
NORMAL, CONTROL = 1, 3


def write_gguf(
    path: Path,
    *,
    arch: str = "llama",
    name: str = "Tiny Test Model",
    vocab_size: int = 0,
    tokens: list[str] | None = None,
    token_types: list[int] | None = None,
    chat_template: str | None = TINY_TEMPLATE,
    file_type: int = 15,  # MOSTLY_Q4_K_M
    context_length: int = 4096,
    extra: dict | None = None,
) -> Path:
    writer = GGUFWriter(str(path), arch)
    writer.add_name(name)
    writer.add_file_type(file_type)
    writer.add_context_length(context_length)
    if chat_template is not None:
        writer.add_chat_template(chat_template)
    if tokens is not None:
        writer.add_token_list(tokens)
        writer.add_token_types(token_types or [NORMAL] * len(tokens))
    elif vocab_size:
        writer.add_token_list([f"tok{i}" for i in range(vocab_size)])
    for key, value in (extra or {}).items():
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)

    # Two small tensors: 8 + 4 = 12 parameters.
    writer.add_tensor("a.weight", np.zeros((2, 4), dtype=np.float32))
    writer.add_tensor("b.weight", np.zeros((4,), dtype=np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def write_mmproj(path: Path, *, audio: bool = False) -> Path:
    """A projector: architecture 'clip', not a chattable model."""
    writer = GGUFWriter(str(path), "clip")
    writer.add_name("Tiny Projector")
    writer.add_file_type(1)
    writer.add_bool("clip.has_vision_encoder", not audio)
    if audio:
        writer.add_bool("clip.has_audio_encoder", True)
    writer.add_string("clip.projector_type", "pixtral")
    writer.add_tensor("v.weight", np.zeros((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def write_safetensors(path: Path, tensors: dict[str, list[int]]) -> Path:
    """Minimal safetensors file: u64 header length, JSON header, then data."""
    header: dict = {}
    offset = 0
    blobs = []
    for name, shape in tensors.items():
        count = int(np.prod(shape)) if shape else 1
        nbytes = count * 4  # F32
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        blobs.append(b"\0" * nbytes)
        offset += nbytes

    raw = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        for blob in blobs:
            fh.write(blob)
    return path


def write_hf_checkpoint(
    directory: Path,
    *,
    config: dict | None = None,
    chat_template_file: str | None = TINY_TEMPLATE,
    chat_template_in_tokenizer: str | None = None,
    shards: int = 1,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    base = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "dtype": "bfloat16",
        "max_position_embeddings": 8192,
    }
    base.update(config or {})
    (directory / "config.json").write_text(json.dumps(base))

    tokenizer_config: dict = {"model_max_length": 8192}
    if chat_template_in_tokenizer:
        tokenizer_config["chat_template"] = chat_template_in_tokenizer
    (directory / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))

    if chat_template_file:
        (directory / "chat_template.jinja").write_text(chat_template_file)

    if shards == 1:
        write_safetensors(directory / "model.safetensors", {"w": [10, 10]})  # 100 params
    else:
        for i in range(1, shards + 1):
            write_safetensors(
                directory / f"model-{i:05d}-of-{shards:05d}.safetensors",
                {f"w{i}": [10, 10]},  # 100 params each
            )
    return directory


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    return tmp_path / "models"


@pytest.fixture
def loras_dir(tmp_path: Path) -> Path:
    return tmp_path / "loras"


def write_adapter(
    directory: Path,
    *,
    base_model: str | None = "/models/base",
    peft_type: str = "LORA",
    r: int = 16,
    alpha: int = 32,
    target_modules=("q_proj", "v_proj"),
    task_type: str = "CAUSAL_LM",
    modules_to_save: list[str] | None = None,
    chat_template: str | None = None,
    weight_bytes: int = 64,
) -> Path:
    """A directory shaped like a PEFT adapter: adapter_config.json plus weights."""
    directory.mkdir(parents=True, exist_ok=True)
    config: dict = {
        "peft_type": peft_type,
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": alpha,
        "target_modules": list(target_modules),
        "task_type": task_type,
    }
    if modules_to_save is not None:
        config["modules_to_save"] = modules_to_save
    (directory / "adapter_config.json").write_text(json.dumps(config))
    (directory / "adapter_model.safetensors").write_bytes(b"\0" * weight_bytes)
    if chat_template is not None:
        (directory / "chat_template.jinja").write_text(chat_template)
    return directory


def mp4_bytes(frames: int = 10, fps: int = 10, size: int = 32) -> bytes:
    """A real, tiny mp4 — so the decoder is exercised rather than mocked."""
    import io

    import av
    import numpy as np

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = stream.height = size
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            # A ramp, so frames are distinguishable from one another.
            picture = np.full((size, size, 3), (i * 255) // max(frames - 1, 1), dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        container.mux(stream.encode())
    return buffer.getvalue()

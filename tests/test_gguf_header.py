from __future__ import annotations

import pytest
from conftest import TINY_TEMPLATE, write_gguf, write_mmproj

from llm_workshop.gguf_header import (
    FULL_ARRAY_LIMIT,
    ArraySummary,
    GGUFError,
    quantization_label,
    read_gguf_header,
)


def test_reads_metadata(tmp_path):
    header = read_gguf_header(write_gguf(tmp_path / "m.gguf"))

    assert header.architecture == "llama"
    assert header.get("general.name") == "Tiny Test Model"
    assert header.get("llama.context_length") == 4096
    assert header.get("tokenizer.chat_template") == TINY_TEMPLATE
    assert header.tensor_count == 2
    assert header.parameter_count == 12  # (2, 4) + (4,)
    assert header.tensor_types == {"F32": 2}


def test_file_type_wins_over_tensor_types(tmp_path):
    # The tensors here are all F32, but the header declares Q4_K_M. The declared
    # file type is authoritative: it is the only thing that distinguishes mixes
    # like Q4_K_S from Q4_K_M, which share the same tensor types.
    header = read_gguf_header(write_gguf(tmp_path / "m.gguf", file_type=15))
    assert quantization_label(header) == "Q4_K_M"


def test_quantization_falls_back_to_dominant_tensor_type(tmp_path):
    header = read_gguf_header(write_gguf(tmp_path / "m.gguf"))
    header.metadata.pop("general.file_type")
    assert quantization_label(header) == "F32"


def test_large_arrays_are_summarised_not_materialised(tmp_path):
    """A real vocabulary is ~131k strings. Returning it in full would dwarf the
    rest of the payload, so past a threshold we summarise."""
    size = FULL_ARRAY_LIMIT * 4
    header = read_gguf_header(write_gguf(tmp_path / "m.gguf", vocab_size=size))

    tokens = header.metadata["tokenizer.ggml.tokens"]
    assert isinstance(tokens, ArraySummary)
    assert tokens.length == size
    assert tokens.element_type == "STRING"
    assert tokens.preview[:2] == ["tok0", "tok1"]
    assert len(tokens.preview) < size

    # Summaries must not masquerade as values.
    assert header.get("tokenizer.ggml.tokens") is None


def test_small_arrays_are_kept_whole(tmp_path):
    header = read_gguf_header(write_gguf(tmp_path / "m.gguf", vocab_size=4))
    assert header.metadata["tokenizer.ggml.tokens"] == ["tok0", "tok1", "tok2", "tok3"]


def test_skipping_a_long_array_keeps_later_keys_readable(tmp_path):
    """The regression that matters: if the walk over a skipped array is off by a
    byte, every key after it is garbage."""
    path = write_gguf(
        tmp_path / "m.gguf",
        vocab_size=FULL_ARRAY_LIMIT * 10,
        extra={"z.after.vocab": "sentinel"},
    )
    header = read_gguf_header(path)

    assert header.get("z.after.vocab") == "sentinel"
    assert header.get("tokenizer.chat_template") == TINY_TEMPLATE
    assert header.parameter_count == 12  # tensor section still lines up


def test_projector_is_identified_by_architecture(tmp_path):
    header = read_gguf_header(write_mmproj(tmp_path / "mmproj.gguf"))
    assert header.is_projector
    assert header.get("clip.projector_type") == "pixtral"

    assert not read_gguf_header(write_gguf(tmp_path / "m.gguf")).is_projector


def test_rejects_non_gguf(tmp_path):
    path = tmp_path / "fake.gguf"
    path.write_bytes(b"NOTGGUF!" + b"\0" * 64)
    with pytest.raises(GGUFError, match="bad magic"):
        read_gguf_header(path)


def test_rejects_truncated_file(tmp_path):
    path = tmp_path / "trunc.gguf"
    path.write_bytes(b"GGUF")
    with pytest.raises(GGUFError):
        read_gguf_header(path)


def test_rejects_truncated_header(tmp_path):
    """Magic and counts are intact, but the key/value block is cut short."""
    full = write_gguf(tmp_path / "m.gguf", vocab_size=256).read_bytes()
    path = tmp_path / "cut.gguf"
    path.write_bytes(full[:100])
    with pytest.raises(GGUFError, match="truncated"):
        read_gguf_header(path)

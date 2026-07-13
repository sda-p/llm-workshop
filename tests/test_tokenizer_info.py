from __future__ import annotations

import json

import numpy as np
from conftest import write_hf_checkpoint
from gguf import GGUFWriter

from llm_workshop.discovery import scan
from llm_workshop.tokenizer_info import for_model


def write_gguf_with_vocab(path, tokens, token_types, *, bos=None, eos=None, pad=None):
    """A GGUF whose special tokens are ids into the vocabulary -- as they really are."""
    writer = GGUFWriter(str(path), "llama")
    writer.add_name("Vocab Model")
    writer.add_file_type(1)
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    if bos is not None:
        writer.add_bos_token_id(bos)
    if eos is not None:
        writer.add_eos_token_id(eos)
    if pad is not None:
        writer.add_pad_token_id(pad)
    writer.add_chat_template("{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}")
    writer.add_tensor("a.weight", np.zeros((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


NORMAL, CONTROL = 1, 3


def test_gguf_special_tokens_resolve_through_the_vocabulary(models_dir):
    """GGUF stores ids, not strings. The strings live in the 131k-entry vocabulary
    array that the scanner deliberately skips, so they have to be fetched by index."""
    models_dir.mkdir(parents=True)
    # Pad the vocabulary out past the summarisation threshold so this exercises
    # the skip-and-capture path rather than the small-array path.
    tokens = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"] + [
        f"tok{i}" for i in range(500)
    ]
    types = [CONTROL] * 5 + [NORMAL] * 500

    write_gguf_with_vocab(models_dir / "m.gguf", tokens, types, bos=1, eos=2)
    model = scan([models_dir])[0]

    info = for_model(model)

    assert info.special == {"bos_token": "<s>", "eos_token": "</s>"}
    assert "<|im_start|>" in info.control_tokens
    assert "<|im_end|>" in info.control_tokens
    assert "tok0" not in info.control_tokens  # ordinary tokens are not tags
    assert info.source == "gguf"


def test_gguf_control_tokens_found_late_in_the_vocabulary(models_dir):
    """A real vocabulary puts some control tokens at high indices (Apriel's
    <|end|> sits at 999). Capture must not stop early."""
    models_dir.mkdir(parents=True)
    tokens = [f"tok{i}" for i in range(600)] + ["<|end|>"]
    types = [NORMAL] * 600 + [CONTROL]

    write_gguf_with_vocab(models_dir / "m.gguf", tokens, types, eos=600)
    info = for_model(scan([models_dir])[0])

    assert info.special["eos_token"] == "<|end|>"
    assert info.control_tokens == ["<|end|>"]


def test_gguf_without_special_tokens_is_not_fatal(models_dir):
    models_dir.mkdir(parents=True)
    write_gguf_with_vocab(models_dir / "m.gguf", ["a", "b"], [NORMAL, NORMAL])

    info = for_model(scan([models_dir])[0])
    assert info.special == {}


def test_hf_special_tokens_from_tokenizer_config(models_dir):
    directory = write_hf_checkpoint(models_dir / "repo")
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<s>",
                "eos_token": {"content": "</s>", "special": True},  # AddedToken form
                "added_tokens_decoder": {
                    "1": {"content": "<|im_start|>", "special": True},
                    "2": {"content": "not_special", "special": False},
                },
            }
        )
    )

    info = for_model(scan([models_dir])[0])

    assert info.special == {"bos_token": "<s>", "eos_token": "</s>"}
    assert "<|im_start|>" in info.control_tokens
    assert "not_special" not in info.control_tokens


def test_hf_special_tokens_found_in_tokenizer_json(models_dir):
    """Some checkpoints keep their special tokens *only* in tokenizer.json --
    including <|im_start|>, which their template emits on every turn. Reading
    tokenizer_config.json alone would miss the most important tag in the context."""
    directory = write_hf_checkpoint(models_dir / "repo")
    (directory / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    (directory / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": [
                    {"id": 1, "content": "<|im_start|>", "special": True},
                    {"id": 2, "content": "<|im_end|>", "special": True},
                    {"id": 3, "content": "ordinary", "special": False},
                ]
            }
        )
    )

    info = for_model(scan([models_dir])[0])

    assert "<|im_start|>" in info.control_tokens
    assert "ordinary" not in info.control_tokens


def test_hf_multimodal_placeholder_tokens_are_tags(models_dir):
    """image_token and friends appear in a rendered context the moment an image is
    attached, so they need to highlight as tags."""
    directory = write_hf_checkpoint(models_dir / "repo")
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "</s>", "image_token": "<|image_pad|>"})
    )

    info = for_model(scan([models_dir])[0])

    assert "<|image_pad|>" in info.control_tokens
    # ...but it is not a template variable: transformers passes only the standard
    # special-token map, and adding to it would change what a template renders.
    assert "image_token" not in info.template_vars()


def test_template_vars_include_additional_special_tokens(models_dir):
    directory = write_hf_checkpoint(models_dir / "repo")
    (directory / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}))

    info = for_model(scan([models_dir])[0])
    variables = info.template_vars()

    assert variables["bos_token"] == "<s>"
    assert "additional_special_tokens" in variables

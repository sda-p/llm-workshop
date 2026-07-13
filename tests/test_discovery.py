from __future__ import annotations

import json

from conftest import TINY_TEMPLATE, write_gguf, write_hf_checkpoint, write_mmproj, write_safetensors

from llm_workshop.discovery import model_id, scan
from llm_workshop.hf_meta import is_checkpoint_dir, read_checkpoint


def _by_name(models):
    return {m.name: m for m in models}


def test_finds_gguf_and_hf_side_by_side(models_dir):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "tiny.gguf", name="Tiny GGUF")
    write_hf_checkpoint(models_dir / "tiny-hf")

    models = _by_name(scan([models_dir]))

    assert models["Tiny GGUF"].backend == "llama.cpp"
    assert models["Tiny GGUF"].format == "gguf"
    assert models["tiny-hf"].backend == "transformers"
    assert models["tiny-hf"].format == "hf"


def test_shards_collapse_into_one_model(models_dir):
    models_dir.mkdir(parents=True)
    for i in (1, 2, 3):
        write_gguf(models_dir / f"big-{i:05d}-of-00003.gguf", name="Big Model")

    models = scan([models_dir])

    assert len(models) == 1
    assert len(models[0].files) == 3
    # The first shard is the one that carries the metadata block.
    assert models[0].path.name == "big-00001-of-00003.gguf"
    assert [f.name for f in models[0].files] == [
        "big-00001-of-00003.gguf",
        "big-00002-of-00003.gguf",
        "big-00003-of-00003.gguf",
    ]


def test_projector_is_attached_not_listed(models_dir):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "vlm-Q4_K_M.gguf", name="VLM")
    write_mmproj(models_dir / "mmproj-vlm-f16.gguf")

    models = scan([models_dir])

    # The projector is not a model you can chat with.
    assert len(models) == 1
    model = models[0]
    assert model.projector is not None
    assert model.projector.path.name == "mmproj-vlm-f16.gguf"
    assert model.projector.projector_type == "pixtral"
    assert model.multimodal
    assert model.modalities == ["image"]


def test_audio_projector_reports_audio(models_dir):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "omni.gguf", name="Omni")
    write_mmproj(models_dir / "mmproj-omni.gguf", audio=True)

    model = scan([models_dir])[0]
    assert model.modalities == ["audio"]


def test_projector_pairs_by_name_when_several_models_share_a_dir(models_dir):
    """A quant folder can hold several models and several projectors. Pair them by
    name, and do not let the quant label in the filename confuse the match: the
    model is Q4_K_M while its projector is F16."""
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "llava-7b-Q4_K_M.gguf", name="Llava")
    write_gguf(models_dir / "qwen-vl-72b-Q8_0.gguf", name="QwenVL")
    write_mmproj(models_dir / "mmproj-llava-7b-f16.gguf")
    write_mmproj(models_dir / "mmproj-qwen-vl-72b-f16.gguf")

    models = _by_name(scan([models_dir]))

    assert models["Llava"].projector.path.name == "mmproj-llava-7b-f16.gguf"
    assert models["QwenVL"].projector.path.name == "mmproj-qwen-vl-72b-f16.gguf"


def test_text_only_gguf_has_no_projector(models_dir):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "text.gguf", name="Text")

    model = scan([models_dir])[0]
    assert model.projector is None
    assert not model.multimodal


def test_unreadable_gguf_is_reported_not_fatal(models_dir):
    """A truncated download must not take the whole scan down with it."""
    models_dir.mkdir(parents=True)
    (models_dir / "broken.gguf").write_bytes(b"NOTGGUF!" + b"\0" * 64)
    write_gguf(models_dir / "good.gguf", name="Good")

    models = _by_name(scan([models_dir]))

    assert models["Good"].error is None
    assert models["broken"].error is not None
    assert "magic" in models["broken"].error


def test_checkpoint_needs_weights_not_just_a_config(tmp_path):
    """Plenty of directories carry a config.json without being a model."""
    bare = tmp_path / "not-a-model"
    bare.mkdir()
    (bare / "config.json").write_text(json.dumps({"model_type": "llama"}))

    assert not is_checkpoint_dir(bare)
    assert scan([tmp_path]) == []

    write_safetensors(bare / "model.safetensors", {"w": [4, 4]})
    assert is_checkpoint_dir(bare)
    assert len(scan([tmp_path])) == 1


def test_hf_checkpoint_dir_is_a_leaf(models_dir):
    """Do not descend into a checkpoint and surface its innards as more models."""
    checkpoint = write_hf_checkpoint(models_dir / "repo")
    nested = checkpoint / "subdir"
    nested.mkdir()
    write_gguf(nested / "stray.gguf", name="Stray")

    models = scan([models_dir])

    assert [m.name for m in models] == ["repo"]


def test_nested_checkpoint_beside_ggufs(models_dir):
    """The real layout that motivated this: GGUFs at the top, an HF repo below."""
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "top.gguf", name="Top")
    write_hf_checkpoint(models_dir / "nested-repo", shards=4)

    models = _by_name(scan([models_dir]))

    assert set(models) == {"Top", "nested-repo"}
    assert len(models["nested-repo"].files) == 4
    assert models["nested-repo"].parameters == 400  # 4 shards x 100


def test_hf_parameter_count_from_safetensors_header(models_dir):
    checkpoint = write_hf_checkpoint(models_dir / "repo")
    meta = read_checkpoint(checkpoint)
    assert meta.parameter_count == 100  # 10x10, read without loading weights


def test_standalone_chat_template_file_wins(models_dir):
    """transformers v5 writes chat_template.jinja, and for many models that is the
    only copy. Where both exist, the file is the live one."""
    checkpoint = write_hf_checkpoint(
        models_dir / "repo",
        chat_template_file="FROM_FILE",
        chat_template_in_tokenizer="FROM_TOKENIZER_CONFIG",
    )
    meta = read_checkpoint(checkpoint)

    assert meta.chat_template == "FROM_FILE"
    assert meta.chat_template_source == "chat_template.jinja"


def test_chat_template_falls_back_to_tokenizer_config(models_dir):
    checkpoint = write_hf_checkpoint(
        models_dir / "repo",
        chat_template_file=None,
        chat_template_in_tokenizer=TINY_TEMPLATE,
    )
    meta = read_checkpoint(checkpoint)

    assert meta.chat_template == TINY_TEMPLATE
    assert meta.chat_template_source == "tokenizer_config.json"


def test_vision_config_marks_checkpoint_multimodal(models_dir):
    write_hf_checkpoint(models_dir / "vlm", config={"vision_config": {"image_size": 336}})

    model = scan([models_dir])[0]
    assert model.multimodal
    assert model.modalities == ["image"]


def test_ids_are_stable_across_scans(models_dir):
    models_dir.mkdir(parents=True)
    path = write_gguf(models_dir / "tiny.gguf")

    first = scan([models_dir])[0].id
    second = scan([models_dir])[0].id

    assert first == second == model_id(path)


def test_missing_root_is_not_an_error(tmp_path):
    assert scan([tmp_path / "nope"]) == []


def test_junk_directories_are_skipped(models_dir):
    models_dir.mkdir(parents=True)
    cache = models_dir / ".cache"
    cache.mkdir()
    write_gguf(cache / "cached.gguf", name="Cached")
    write_gguf(models_dir / "real.gguf", name="Real")

    assert [m.name for m in scan([models_dir])] == ["Real"]


def test_an_unreadable_directory_does_not_kill_the_scan(models_dir):
    """Every real mount point has a root-owned lost+found in it. One unreadable
    directory must not take down the scan of every model on the drive."""
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "good.gguf", name="Good")

    forbidden = models_dir / "forbidden"
    forbidden.mkdir()
    (forbidden / "config.json").write_text("{}")
    forbidden.chmod(0o000)

    try:
        assert [m.name for m in scan([models_dir])] == ["Good"]
    finally:
        forbidden.chmod(0o755)  # so pytest can clean up


def test_lost_and_found_is_skipped(models_dir):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "good.gguf", name="Good")
    lost = models_dir / "lost+found"
    lost.mkdir()
    write_gguf(lost / "stray.gguf", name="Stray")

    assert [m.name for m in scan([models_dir])] == ["Good"]

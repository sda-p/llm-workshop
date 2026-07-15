from __future__ import annotations

import pytest
from conftest import write_adapter, write_gguf, write_hf_checkpoint

from llm_workshop.adapters import read_adapter, scan_adapters
from llm_workshop.discovery import model_id, scan
from llm_workshop.generation import GenerationError, RuntimeManager
from llm_workshop.registry import ModelRegistry


class TestDiscovery:
    def test_finds_an_adapter_by_its_config(self, loras_dir):
        write_adapter(loras_dir / "ad", base_model="/models/base")
        found = scan_adapters([loras_dir])

        assert [a.name for a in found] == ["ad"]
        adapter = found[0]
        assert adapter.is_lora
        assert adapter.r == 16
        assert adapter.alpha == 32
        assert adapter.target_modules == ["q_proj", "v_proj"]
        assert adapter.task_type == "CAUSAL_LM"
        assert adapter.size_bytes == 64
        assert adapter.error is None

    def test_base_id_matches_what_a_scan_gives_the_base(self, loras_dir, tmp_path):
        """The whole point of base_model_id: a model the user loads and the adapter
        trained against must resolve to the *same* id, or the UI can never pair
        them."""
        base = tmp_path / "the-base"
        write_adapter(loras_dir / "ad", base_model=str(base))

        adapter = scan_adapters([loras_dir])[0]
        assert adapter.base_model_id == model_id(base)

    def test_a_hub_id_base_resolves_to_no_local_id(self, loras_dir):
        """A bare hub id is not a path on this box. Running it through resolve()
        would anchor it to the cwd and mint an id matching nothing, so it stays
        None rather than lying."""
        write_adapter(loras_dir / "ad", base_model="google/gemma-3-12b")

        adapter = scan_adapters([loras_dir])[0]
        assert adapter.base_model == "google/gemma-3-12b"
        assert adapter.base_model_id is None

    def test_ships_own_template_is_flagged(self, loras_dir):
        write_adapter(loras_dir / "with", chat_template="{{ messages }}")
        write_adapter(loras_dir / "without")

        by_name = {a.name: a for a in scan_adapters([loras_dir])}
        assert by_name["with"].has_own_template
        assert by_name["with"].template == "{{ messages }}"
        assert not by_name["without"].has_own_template

    def test_saved_embeddings_flag_a_vocabulary_change(self, loras_dir):
        write_adapter(loras_dir / "vocab", modules_to_save=["embed_tokens", "lm_head"])
        write_adapter(loras_dir / "plain", modules_to_save=[])

        by_name = {a.name: a for a in scan_adapters([loras_dir])}
        assert by_name["vocab"].changes_vocabulary
        assert by_name["plain"].modules_to_save == []
        assert not by_name["plain"].changes_vocabulary

    def test_unreadable_config_is_an_error_not_a_crash(self, loras_dir):
        directory = loras_dir / "broken"
        directory.mkdir(parents=True)
        (directory / "adapter_config.json").write_text("{ not json")

        adapter = read_adapter(directory)
        assert adapter.error is not None
        assert "unreadable" in adapter.error

    def test_missing_root_is_skipped(self, tmp_path):
        assert scan_adapters([tmp_path / "nope"]) == []


class TestNotConfusedWithModels:
    def test_an_adapter_dir_is_not_discovered_as_a_model(self, models_dir):
        """An adapter has adapter_config.json, not config.json + weights, so the
        model scan must not pick it up as something to load on its own."""
        models_dir.mkdir(parents=True)
        write_hf_checkpoint(models_dir / "real", config={"model_type": "llama"})
        write_adapter(models_dir / "adapter")

        names = {m.name for m in scan([models_dir])}
        assert "real" in names
        assert "adapter" not in names


class TestRegistry:
    def test_registry_scans_and_serves_adapters(self, models_dir, loras_dir):
        models_dir.mkdir(parents=True)
        write_gguf(models_dir / "m.gguf", name="G")
        write_adapter(loras_dir / "ad")

        registry = ModelRegistry(roots=[models_dir], adapter_roots=[loras_dir])
        adapters = registry.all_adapters()

        assert [a.name for a in adapters] == ["ad"]
        assert registry.get_adapter(adapters[0].id) is adapters[0]
        assert registry.get_adapter("nope") is None


class TestLoadGuard:
    def test_a_lora_cannot_be_applied_to_a_gguf(self, models_dir, loras_dir):
        """llama.cpp does not take a PEFT adapter. The guard has to fire *before*
        the resident model is evicted, so a bad request costs nothing."""
        models_dir.mkdir(parents=True)
        write_gguf(models_dir / "m.gguf", name="G")
        gguf_model = scan([models_dir])[0]
        adapter = read_adapter(write_adapter(loras_dir / "ad"))

        manager = RuntimeManager()
        with pytest.raises(GenerationError, match="transformers checkpoints"):
            manager.load(gguf_model, lora=adapter)

        # And nothing was loaded as a side effect.
        assert manager.status().state.value == "idle"

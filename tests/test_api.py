from __future__ import annotations

import pytest
from conftest import write_gguf, write_hf_checkpoint, write_mmproj
from fastapi.testclient import TestClient

from llm_workshop.app import create_app
from llm_workshop.registry import ModelRegistry


@pytest.fixture
def client(models_dir, monkeypatch):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "vlm-Q4_K_M.gguf", name="VLM", vocab_size=512)
    write_mmproj(models_dir / "mmproj-vlm-f16.gguf")
    write_hf_checkpoint(models_dir / "hf-repo")

    # Point the app's registry at the fixture tree.
    monkeypatch.setattr("llm_workshop.app.registry", ModelRegistry([models_dir]))
    return TestClient(create_app())


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert "llama_built" in body


def test_list_models(client):
    body = client.get("/api/models").json()
    names = {m["name"] for m in body["models"]}

    assert names == {"VLM", "hf-repo"}  # the projector is not a model
    assert body["scanned_at"] is not None


def test_summary_omits_heavy_fields(client):
    """The picker fetches every model at once. A chat template and a vocabulary
    preview per model would dwarf everything else in the payload."""
    model = client.get("/api/models").json()["models"][0]

    assert "chat_template" not in model
    assert "raw_metadata" not in model
    assert model["has_chat_template"] is True


def test_model_detail(client):
    listed = client.get("/api/models").json()["models"]
    vlm = next(m for m in listed if m["name"] == "VLM")

    detail = client.get(f"/api/models/{vlm['id']}").json()

    assert detail["quantization"] == "Q4_K_M"
    assert detail["projector"]["filename"] == "mmproj-vlm-f16.gguf"
    assert detail["multimodal"] is True
    assert detail["chat_template"].startswith("{% for m in messages %}")
    assert detail["raw_metadata"]["general.architecture"] == "llama"
    # The vocabulary comes back summarised, not in full.
    assert detail["raw_metadata"]["tokenizer.ggml.tokens"]["__array__"] is True
    assert detail["raw_metadata"]["tokenizer.ggml.tokens"]["length"] == 512


def test_chat_template_is_served_verbatim(client):
    listed = client.get("/api/models").json()["models"]
    vlm = next(m for m in listed if m["name"] == "VLM")

    response = client.get(f"/api/models/{vlm['id']}/chat-template")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    # Raw Jinja, not JSON-escaped: it should drop straight into an editor.
    assert response.text == "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"


def test_unknown_model_is_404(client):
    assert client.get("/api/models/deadbeefcafe").status_code == 404
    assert client.get("/api/models/deadbeefcafe/chat-template").status_code == 404


def test_ids_are_opaque_so_paths_cannot_be_addressed(client):
    """Ids are looked up in the scan, so a path that was never discovered cannot
    be reached -- traversal is off the table by construction."""
    assert client.get("/api/models/..%2f..%2f..%2fetc%2fpasswd").status_code == 404


def test_refresh_picks_up_a_new_model(client, models_dir):
    assert len(client.get("/api/models").json()["models"]) == 2

    write_gguf(models_dir / "late.gguf", name="Late Arrival")

    assert len(client.get("/api/models").json()["models"]) == 2  # cached
    body = client.post("/api/models/refresh").json()

    assert "Late Arrival" in {m["name"] for m in body["models"]}

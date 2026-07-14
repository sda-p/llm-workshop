"""The chat endpoint, with a fake runtime behind it.

The one thing that must hold, whatever else changes: the prompt the model is fed
is the prompt the inspector renders. So the fake echoes its prompt back, and the
test compares it against /render.
"""

from __future__ import annotations

import base64
import json

import pytest
from conftest import write_gguf, write_mmproj
from fastapi.testclient import TestClient
from test_generation import FakeRuntime

from llm_workshop.app import create_app
from llm_workshop.generation import RuntimeManager
from llm_workshop.registry import ModelRegistry

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{% if m['content'] is string %}{{ m['content'] }}"
    "{% else %}{% for p in m['content'] %}{{ p['text'] }}{% endfor %}{% endif %}"
    "<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class EchoRuntime(FakeRuntime):
    """Streams the prompt it was given straight back."""

    def generate(self, prompt, media, sampling):
        yield {"type": "token", "text": prompt}
        yield {
            "type": "done",
            "text": prompt,
            "tokens": 1,
            "stop_reason": "eos",
            "elapsed": 0.1,
            "tokens_per_second": 10.0,
        }


@pytest.fixture
def client(models_dir, monkeypatch):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "m.gguf", name="M", chat_template=CHATML)
    # A projector, so the model can actually see — attachments are refused for a
    # model with no encoder for them, which is the point of test_media.py.
    write_mmproj(models_dir / "mmproj-m.gguf")

    monkeypatch.setattr("llm_workshop.generation.LlamaServerRuntime", EchoRuntime)
    manager = RuntimeManager()
    monkeypatch.setattr("llm_workshop.app.manager", manager)
    monkeypatch.setattr("llm_workshop.app.registry", ModelRegistry([models_dir]))
    return TestClient(create_app())


def model_id(client):
    return client.get("/api/models").json()["models"][0]["id"]


def events(response):
    out = []
    for block in response.text.split("\n\n"):
        line = block.strip()
        if line.startswith("data:"):
            out.append(json.loads(line[5:]))
    return out


def test_runtime_starts_idle(client):
    assert client.get("/api/runtime").json()["state"] == "idle"


def test_load_and_unload(client):
    ident = model_id(client)

    loaded = client.post(f"/api/models/{ident}/load", json={}).json()
    assert loaded["state"] == "ready"
    assert loaded["model_name"] == "M"

    assert client.post("/api/runtime/unload").json()["state"] == "idle"


def test_chat_without_loading_streams_an_error(client):
    """Not an HTTP error: the stream is already open by the time we know, so the
    failure has to arrive as an event the UI can show."""
    response = client.post(
        f"/api/models/{model_id(client)}/chat",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    error = [e for e in events(response) if e["type"] == "error"]
    assert error and "not loaded" in error[0]["message"]


def test_chat_streams_tokens(client):
    ident = model_id(client)
    client.post(f"/api/models/{ident}/load", json={})

    response = client.post(
        f"/api/models/{ident}/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": True},
    )
    stream = events(response)

    assert stream[0]["type"] == "start"
    assert stream[1]["type"] == "token"
    assert stream[-1]["type"] == "done"
    assert stream[-1]["tokens_per_second"] == 10.0


def test_the_model_is_fed_exactly_what_the_inspector_renders(client):
    """The whole promise of the tool, asserted: /render and /chat must produce the
    same prompt, byte for byte."""
    ident = model_id(client)
    client.post(f"/api/models/{ident}/load", json={})
    body = {"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": True}

    rendered = client.post(f"/api/models/{ident}/render", json=body).json()["text"]
    stream = events(client.post(f"/api/models/{ident}/chat", json=body))

    start = stream[0]
    echoed = next(e for e in stream if e["type"] == "token")["text"]

    assert start["prompt"] == rendered
    assert echoed == rendered  # what the runtime actually received


def test_a_template_override_reaches_the_model(client):
    ident = model_id(client)
    client.post(f"/api/models/{ident}/load", json={})

    stream = events(
        client.post(
            f"/api/models/{ident}/chat",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "template": "OVERRIDDEN:{{ messages[0]['content'] }}",
            },
        )
    )

    assert stream[0]["prompt"] == "OVERRIDDEN:hi"


def test_images_are_split_out_of_the_prompt(client):
    """The marker goes in the prompt; the bytes go to the runtime separately."""
    ident = model_id(client)
    client.post(f"/api/models/{ident}/load", json={})
    png = base64.b64encode(b"\x89PNG-pixels").decode()

    stream = events(
        client.post(
            f"/api/models/{ident}/chat",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "url": f"data:image/png;base64,{png}"},
                            {"type": "text", "text": "what?"},
                        ],
                    }
                ]
            },
        )
    )

    start = stream[0]
    assert start["media"] == 1
    assert "<__media__>" in start["prompt"]
    assert png not in start["prompt"]  # no base64 in the context


def test_a_broken_template_is_422_before_the_stream_opens(client):
    ident = model_id(client)
    client.post(f"/api/models/{ident}/load", json={})

    response = client.post(
        f"/api/models/{ident}/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "template": "{% if %}"},
    )

    assert response.status_code == 422


def test_an_undecodable_image_is_422(client):
    ident = model_id(client)
    client.post(f"/api/models/{ident}/load", json={})

    response = client.post(
        f"/api/models/{ident}/chat",
        json={
            "messages": [
                {"role": "user", "content": [{"type": "image", "url": "data:image/png;base64,!!"}]}
            ]
        },
    )

    assert response.status_code == 422


def test_stop_is_reported_by_the_runtime(client):
    ident = model_id(client)
    client.post(f"/api/models/{ident}/load", json={})

    assert client.post("/api/runtime/stop").json()["state"] == "ready"

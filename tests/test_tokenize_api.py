"""Wiring tests for the tokenize endpoints.

The tokenizers themselves are exercised against real models (a synthetic fixture
GGUF has no usable vocabulary, and transformers cannot load a fabricated
checkpoint). What is tested here is that the plumbing carries offsets, special
flags and per-tag token counts through to the response intact.
"""

from __future__ import annotations

import pytest
from conftest import CONTROL, write_gguf
from fastapi.testclient import TestClient

from llm_workshop.app import create_app
from llm_workshop.registry import ModelRegistry
from llm_workshop.tokenization import Token, Tokenization, TokenizerUnavailable

CHATML = "{% for m in messages %}<|im_start|>{{ m['content'] }}<|begin_system|>{% endfor %}"
MESSAGES = [{"role": "user", "content": "Hi"}]


def fake_tokenization(text: str) -> Tokenization:
    """Tokens for '<|im_start|>Hi<|begin_system|>':
    <|im_start|> is one real token; <|begin_system|> is shredded into four."""
    spans = [
        (0, 12, 1, True),  # <|im_start|>
        (12, 14, 2, False),  # Hi
        (14, 16, 3, False),  # <|
        (16, 21, 4, False),  # begin
        (21, 28, 5, False),  # _system
        (28, 30, 6, False),  # |>
    ]
    return Tokenization(
        tokens=[
            Token(id=tid, piece=text[s:e], start=s, end=e, special=sp) for s, e, tid, sp in spans
        ],
        backend="llama.cpp",
        aligned=True,
    )


@pytest.fixture
def client(models_dir, monkeypatch):
    models_dir.mkdir(parents=True)
    # <|im_start|> is in the vocabulary; <|begin_system|>, which the template also
    # emits, is not -- exactly the Apriel situation.
    write_gguf(
        models_dir / "m.gguf",
        name="M",
        chat_template=CHATML,
        tokens=["<|im_start|>", "a", "b"],
        token_types=[CONTROL, 1, 1],
    )

    monkeypatch.setattr("llm_workshop.app.registry", ModelRegistry([models_dir]))
    monkeypatch.setattr(
        "llm_workshop.chat.tokenize", lambda model, text, info: fake_tokenization(text)
    )
    monkeypatch.setattr(
        "llm_workshop.app.tokenize", lambda model, text, info: fake_tokenization(text)
    )
    return TestClient(create_app())


def model_id(client):
    return client.get("/api/models").json()["models"][0]["id"]


def test_tokenize_endpoint(client):
    response = client.post(
        f"/api/models/{model_id(client)}/tokenize",
        json={"text": "<|im_start|>Hi<|begin_system|>"},
    )

    body = response.json()
    assert response.status_code == 200
    assert body["backend"] == "llama.cpp"
    assert body["count"] == 6
    assert body["aligned"] is True
    assert body["tokens"][0] == {
        "id": 1,
        "piece": "<|im_start|>",
        "start": 0,
        "end": 12,
        "special": True,
    }


def test_render_without_tokenize_does_not_tokenize(client):
    body = client.post(f"/api/models/{model_id(client)}/render", json={"messages": MESSAGES}).json()

    assert body["tokenization"] is None
    assert all(tag["token_count"] is None for tag in body["tags"])


def test_render_with_tokenize_annotates_every_tag(client):
    """The payoff: a real special token costs 1, and a tag the vocabulary does not
    have costs however many pieces it is shredded into."""
    body = client.post(
        f"/api/models/{model_id(client)}/render",
        json={"messages": MESSAGES, "tokenize": True},
    ).json()

    assert body["tokenization"]["count"] == 6
    by_tag = {tag["text"]: tag for tag in body["tags"]}

    assert by_tag["<|im_start|>"]["kind"] == "special"
    assert by_tag["<|im_start|>"]["token_count"] == 1

    assert by_tag["<|begin_system|>"]["kind"] == "unknown"
    assert by_tag["<|begin_system|>"]["token_count"] == 4


def test_unavailable_tokenizer_is_503(client, monkeypatch):
    def boom(model, text, info):
        raise TokenizerUnavailable("llama.cpp is not built")

    monkeypatch.setattr("llm_workshop.app.tokenize", boom)
    response = client.post(f"/api/models/{model_id(client)}/tokenize", json={"text": "hi"})

    assert response.status_code == 503
    assert "not built" in response.json()["detail"]


def test_unaligned_tokenization_leaves_tag_counts_unset(client, monkeypatch):
    """If offsets could not be established we say so, rather than drawing
    highlights in the wrong place."""

    def unaligned(model, text, info):
        return Tokenization(
            tokens=[Token(id=1, piece="?", start=None, end=None)],
            backend="llama.cpp",
            aligned=False,
        )

    monkeypatch.setattr("llm_workshop.chat.tokenize", unaligned)
    body = client.post(
        f"/api/models/{model_id(client)}/render",
        json={"messages": MESSAGES, "tokenize": True},
    ).json()

    assert body["tokenization"]["aligned"] is False
    assert all(tag["token_count"] is None for tag in body["tags"])

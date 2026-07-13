from __future__ import annotations

import pytest
from conftest import write_gguf
from fastapi.testclient import TestClient

from llm_workshop.app import create_app
from llm_workshop.registry import ModelRegistry

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

MESSAGES = [{"role": "user", "content": "Hi"}]


@pytest.fixture
def client(models_dir, monkeypatch):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "m.gguf", name="M", chat_template=CHATML)
    write_gguf(models_dir / "bare.gguf", name="Bare", chat_template=None)

    monkeypatch.setattr("llm_workshop.app.registry", ModelRegistry([models_dir]))
    return TestClient(create_app())


def model_id(client, name):
    listed = client.get("/api/models").json()["models"]
    return next(m["id"] for m in listed if m["name"] == name)


def render(client, name, **body):
    body.setdefault("messages", MESSAGES)
    return client.post(f"/api/models/{model_id(client, name)}/render", json=body)


def test_renders_with_the_models_own_template(client):
    body = render(client, "M", add_generation_prompt=True).json()

    assert body["text"] == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert body["length"] == len(body["text"])
    assert body["template_source"] == "tokenizer.chat_template"


def test_add_generation_prompt_is_honoured(client):
    body = render(client, "M", add_generation_prompt=False).json()
    assert not body["text"].endswith("<|im_start|>assistant\n")


def test_template_override(client):
    body = render(client, "M", template="OVERRIDE:{{ messages[0]['content'] }}").json()

    assert body["text"] == "OVERRIDE:Hi"
    assert body["template_source"] == "override"


def test_broken_override_is_422_with_a_line_number(client):
    """A hand-edited template that does not compile is the expected case, not a
    server fault -- and the editor needs to know which line to point at."""
    response = render(client, "M", template="ok\n{% if %}\n")

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["line"] == 2
    assert "syntax" in detail["detail"]


def test_template_raise_exception_is_422(client):
    response = render(client, "M", template="{{ raise_exception('no system messages') }}")

    assert response.status_code == 422
    assert "no system messages" in response.json()["detail"]["detail"]


def test_model_without_a_template_is_422(client):
    response = render(client, "Bare")

    assert response.status_code == 422
    assert "no chat template" in response.json()["detail"]["detail"]


def test_model_without_a_template_can_still_be_rendered_with_an_override(client):
    body = render(client, "Bare", template="X{{ messages[0]['content'] }}").json()
    assert body["text"] == "XHi"


def test_message_keys_reach_the_template_untouched(client):
    """Templates branch on keys we have never heard of. Whatever is sent must
    arrive."""
    body = render(
        client,
        "M",
        messages=[{"role": "assistant", "content": "x", "reasoning_content": "because"}],
        template="{% for m in messages %}{{ m.get('reasoning_content', 'none') }}{% endfor %}",
    ).json()

    assert body["text"] == "because"


def test_absent_keys_stay_absent(client):
    """A template that branches on a missing key must see it missing, not as a
    null someone helpfully filled in."""
    body = render(
        client,
        "M",
        messages=[{"role": "user", "content": "x"}],
        template="{% for m in messages %}{{ 'yes' if 'tool_calls' in m else 'no' }}{% endfor %}",
    ).json()

    assert body["text"] == "no"


def test_multimodal_content_parts_render(client):
    """These fixtures are GGUF, and for llama.cpp an image part becomes the media
    marker before the template ever sees it — mtmd swaps the marker for the model's
    real image tokens at the last moment. So the template's own `<|image|>` branch
    is *not* what gets sent, and the inspector must show the marker that is.

    (A transformers model keeps the image part, so its template's placeholder does
    render — see test_media.py.)
    """
    body = render(
        client,
        "M",
        messages=[
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what?"}]}
        ],
        template=(
            "{% for m in messages %}{% for p in m['content'] %}"
            "{% if p['type'] == 'image' %}<|image|>{% else %}{{ p['text'] }}{% endif %}"
            "{% endfor %}{% endfor %}"
        ),
    ).json()

    assert body["text"] == "<__media__>what?"


def test_tools_reach_the_template(client):
    body = render(
        client,
        "M",
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        template="{% for t in tools %}{{ t['function']['name'] }}{% endfor %}",
    ).json()

    assert body["text"] == "get_weather"


def test_unknown_tags_are_flagged(client):
    """The template emits a tag the vocabulary has no token for. It will be split
    into several ordinary tokens, and that is worth surfacing."""
    body = render(client, "M", template="<|begin_system|>{{ messages[0]['content'] }}").json()

    assert body["unknown_tags"] == ["<|begin_system|>"]
    assert [(t["text"], t["kind"]) for t in body["tags"]] == [("<|begin_system|>", "unknown")]


def test_tokenizer_endpoint(client):
    response = client.get(f"/api/models/{model_id(client, 'M')}/tokenizer")

    assert response.status_code == 200
    assert "special" in response.json()


def test_render_on_unknown_model_is_404(client):
    assert (
        client.post("/api/models/deadbeefcafe/render", json={"messages": MESSAGES}).status_code
        == 404
    )

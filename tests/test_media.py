from __future__ import annotations

import base64

import pytest
from conftest import write_gguf, write_hf_checkpoint

from llm_workshop.chat import MEDIA_MARKER, MediaError, prepare_media
from llm_workshop.discovery import scan

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n-fake-pixels-").decode()
DATA_URL = f"data:image/png;base64,{PNG}"


@pytest.fixture
def gguf_model(models_dir):
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "m.gguf", name="G")
    return scan([models_dir])[0]


@pytest.fixture
def hf_model(models_dir):
    write_hf_checkpoint(models_dir / "repo")
    return scan([models_dir])[0]


def image_message(url=DATA_URL):
    return [
        {
            "role": "user",
            "content": [{"type": "image", "url": url}, {"type": "text", "text": "what is this?"}],
        }
    ]


def test_gguf_gets_the_media_marker(gguf_model):
    """llama.cpp wants <__media__> where the image goes, and swaps it for the
    model's real image tokens at tokenisation time. The template's own [IMG] would
    just be text to it."""
    prepared, media = prepare_media(gguf_model, image_message())

    assert prepared[0]["content"] == [
        {"type": "text", "text": MEDIA_MARKER},
        {"type": "text", "text": "what is this?"},
    ]
    assert len(media) == 1
    assert media[0].startswith(b"\x89PNG")


def test_transformers_keeps_the_part_type(hf_model):
    """The processor expands whatever placeholder the template emits, so the part
    has to stay an image part — but the payload must not ride into the prompt."""
    prepared, media = prepare_media(hf_model, image_message())

    assert prepared[0]["content"] == [
        {"type": "image"},
        {"type": "text", "text": "what is this?"},
    ]
    assert len(media) == 1


def test_payload_never_reaches_the_template(gguf_model, hf_model):
    for model in (gguf_model, hf_model):
        prepared, _ = prepare_media(model, image_message())
        rendered = str(prepared)
        assert "base64" not in rendered
        assert PNG not in rendered


def test_bare_base64_is_accepted(gguf_model):
    _, media = prepare_media(gguf_model, image_message(url=PNG))
    assert media[0].startswith(b"\x89PNG")


def test_media_order_is_preserved(gguf_model):
    first = base64.b64encode(b"one").decode()
    second = base64.b64encode(b"two").decode()
    messages = [
        {"role": "user", "content": [{"type": "image", "url": first}]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "image", "url": second}]},
    ]

    _, media = prepare_media(gguf_model, messages)

    # The backend pairs the Nth marker with the Nth blob, so order is load-bearing.
    assert media == [b"one", b"two"]


def test_plain_text_messages_pass_through_untouched(gguf_model):
    messages = [{"role": "user", "content": "hello", "extra": 1}]
    prepared, media = prepare_media(gguf_model, messages)

    assert prepared == messages
    assert media == []


def test_non_media_parts_are_left_alone(gguf_model):
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    prepared, media = prepare_media(gguf_model, messages)

    assert prepared[0]["content"] == [{"type": "text", "text": "hi"}]
    assert media == []


def test_missing_attachment_is_a_media_error(gguf_model):
    with pytest.raises(MediaError, match="no data"):
        prepare_media(gguf_model, [{"role": "user", "content": [{"type": "image"}]}])


def test_undecodable_attachment_is_a_media_error(gguf_model):
    with pytest.raises(MediaError, match="could not decode"):
        prepare_media(gguf_model, image_message(url="data:image/png;base64,!!!not-base64!!!"))


def test_render_tolerates_an_unattached_image(gguf_model):
    """While composing, an image part with no file yet must still show where the
    image will sit — not blank the inspector with an error."""
    prepared, media = prepare_media(
        gguf_model, [{"role": "user", "content": [{"type": "image"}]}], require_data=False
    )

    assert prepared[0]["content"] == [{"type": "text", "text": MEDIA_MARKER}]
    assert media == []


def test_generating_still_demands_the_pixels(gguf_model):
    with pytest.raises(MediaError):
        prepare_media(gguf_model, [{"role": "user", "content": [{"type": "image"}]}])

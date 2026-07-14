from __future__ import annotations

import base64
import io
import struct
import wave

import numpy as np
import pytest
from conftest import write_gguf, write_hf_checkpoint, write_mmproj

from llm_workshop.chat import prepare_media
from llm_workshop.discovery import scan
from llm_workshop.media import MEDIA_MARKER, MediaError, decode_audio

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n-fake-pixels-").decode()
DATA_URL = f"data:image/png;base64,{PNG}"


def wav_bytes(seconds: float = 0.25, rate: int = 44100, channels: int = 1) -> bytes:
    """A real WAV, so the decoder is exercised rather than mocked."""
    frames = int(rate * seconds)
    tone = (np.sin(2 * np.pi * 440 * np.arange(frames) / rate) * 0.5 * 32767).astype("<i2")
    if channels == 2:
        tone = np.repeat(tone, 2)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(tone.tobytes())
    return buffer.getvalue()


def audio_url(**kwargs) -> str:
    return "data:audio/wav;base64," + base64.b64encode(wav_bytes(**kwargs)).decode()


@pytest.fixture
def seeing_gguf(models_dir):
    """A GGUF with a vision projector — it can see, and nothing else."""
    models_dir.mkdir(parents=True)
    write_gguf(models_dir / "m.gguf", name="G")
    write_mmproj(models_dir / "mmproj-m.gguf")
    return scan([models_dir])[0]


@pytest.fixture
def seeing_hf(models_dir):
    write_hf_checkpoint(models_dir / "repo", config={"vision_config": {"image_size": 336}})
    return scan([models_dir])[0]


@pytest.fixture
def hearing_hf(models_dir):
    write_hf_checkpoint(models_dir / "repo", config={"audio_config": {"sampling_rate": 16000}})
    return scan([models_dir])[0]


@pytest.fixture
def deaf_hf(models_dir):
    """Text only."""
    write_hf_checkpoint(models_dir / "repo")
    return scan([models_dir])[0]


def image_message(url=DATA_URL):
    return [
        {
            "role": "user",
            "content": [{"type": "image", "url": url}, {"type": "text", "text": "what is this?"}],
        }
    ]


def audio_message(url=None):
    return [
        {
            "role": "user",
            "content": [
                {"type": "audio", "url": url or audio_url()},
                {"type": "text", "text": "what do you hear?"},
            ],
        }
    ]


class TestPlaceholders:
    def test_gguf_gets_the_media_marker(self, seeing_gguf):
        """llama.cpp wants <__media__> where the image goes, and swaps it for the
        model's real image tokens at tokenisation time."""
        prepared, media = prepare_media(seeing_gguf, image_message())

        assert prepared[0]["content"] == [
            {"type": "text", "text": MEDIA_MARKER},
            {"type": "text", "text": "what is this?"},
        ]
        assert [m.kind for m in media] == ["image"]
        assert media[0].data.startswith(b"\x89PNG")

    def test_transformers_keeps_the_part_type(self, seeing_hf):
        """The processor expands whatever placeholder the template emits, so the
        part has to stay an image part — but the payload must not ride along."""
        prepared, media = prepare_media(seeing_hf, image_message())

        assert prepared[0]["content"] == [
            {"type": "image"},
            {"type": "text", "text": "what is this?"},
        ]
        assert [m.kind for m in media] == ["image"]

    def test_payload_never_reaches_the_template(self, seeing_gguf, seeing_hf):
        for model in (seeing_gguf, seeing_hf):
            prepared, _ = prepare_media(model, image_message())
            assert PNG not in str(prepared)


class TestKinds:
    def test_audio_survives_as_audio(self, hearing_hf):
        """images= and audio= are different arguments to the processor, so the kind
        has to make it all the way through. A bare list[bytes] could not."""
        _, media = prepare_media(hearing_hf, audio_message())

        assert [m.kind for m in media] == ["audio"]
        assert media[0].data[:4] == b"RIFF"

    def test_order_is_preserved_across_kinds(self, models_dir):
        """The processor pairs the Nth image with the Nth image placeholder. Order
        is load-bearing."""
        write_hf_checkpoint(
            models_dir / "repo",
            config={"vision_config": {}, "audio_config": {}},
        )
        model = scan([models_dir])[0]

        _, media = prepare_media(
            model,
            [
                {"role": "user", "content": [{"type": "image", "url": DATA_URL}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "audio", "url": audio_url()}]},
            ],
        )

        assert [m.kind for m in media] == ["image", "audio"]


class TestModalityChecks:
    def test_a_model_that_cannot_hear_refuses_audio(self, seeing_hf):
        """Sending audio to a model with no audio encoder does not fail cleanly
        downstream — it produces a placeholder nothing fills and an answer invented
        out of nothing. Refuse it where we can say why."""
        with pytest.raises(MediaError, match="cannot hear"):
            prepare_media(seeing_hf, audio_message())

    def test_a_text_only_model_refuses_images(self, deaf_hf):
        with pytest.raises(MediaError, match="cannot see"):
            prepare_media(deaf_hf, image_message())

    def test_video_is_refused_as_unsupported(self, models_dir):
        write_hf_checkpoint(models_dir / "repo", config={"video_config": {}})
        model = scan([models_dir])[0]

        with pytest.raises(MediaError, match="not supported yet"):
            prepare_media(
                model,
                [{"role": "user", "content": [{"type": "video", "url": DATA_URL}]}],
            )

    def test_rendering_does_not_enforce_modality(self, deaf_hf):
        """While composing you can point an attachment at any model and see what the
        template does with it. Only *sending* needs an encoder."""
        prepared, media = prepare_media(deaf_hf, image_message(), require_data=False)

        assert prepared[0]["content"][0] == {"type": "image"}
        assert len(media) == 1


class TestErrors:
    def test_missing_attachment_is_an_error(self, seeing_gguf):
        with pytest.raises(MediaError, match="no data"):
            prepare_media(seeing_gguf, [{"role": "user", "content": [{"type": "image"}]}])

    def test_undecodable_attachment_is_an_error(self, seeing_gguf):
        with pytest.raises(MediaError, match="could not decode"):
            prepare_media(seeing_gguf, image_message(url="data:image/png;base64,!!!nope!!!"))

    def test_render_tolerates_an_unattached_image(self, seeing_gguf):
        prepared, media = prepare_media(
            seeing_gguf,
            [{"role": "user", "content": [{"type": "image"}]}],
            require_data=False,
        )

        assert prepared[0]["content"] == [{"type": "text", "text": MEDIA_MARKER}]
        assert media == []

    def test_plain_text_messages_pass_through_untouched(self, seeing_gguf):
        messages = [{"role": "user", "content": "hello", "extra": 1}]
        prepared, media = prepare_media(seeing_gguf, messages)

        assert prepared == messages
        assert media == []


class TestDecodeAudio:
    """An audio encoder is trained at one sample rate and takes one channel. Hand it
    a 44.1 kHz stereo file unchanged and the model hears the sound at the wrong
    speed — and describes it, rather than complaining."""

    def test_resamples_to_the_encoders_rate(self):
        wave_data = decode_audio(wav_bytes(seconds=1.0, rate=44100), 16000)

        assert wave_data.dtype == np.float32
        assert abs(len(wave_data) - 16000) < 100  # one second at the target rate

    def test_downmixes_stereo_to_mono(self):
        wave_data = decode_audio(wav_bytes(seconds=0.5, rate=16000, channels=2), 16000)

        assert wave_data.ndim == 1
        assert abs(len(wave_data) - 8000) < 100

    def test_leaves_matching_audio_alone(self):
        wave_data = decode_audio(wav_bytes(seconds=0.5, rate=16000), 16000)
        assert abs(len(wave_data) - 8000) < 2

    def test_garbage_is_a_media_error(self):
        with pytest.raises(MediaError, match="could not decode the audio"):
            decode_audio(b"this is not a sound" + struct.pack("<I", 0), 16000)

"""Attachments: what they are, and how to turn them into what a model can eat.

An image and a clip of audio are not interchangeable bytes. transformers wants
``images=[PIL]`` and ``audio=[waveform at the encoder's sample rate]`` as separate
arguments, so the kind has to survive all the way from the message to the
processor. That is the whole reason this module exists rather than a bare
``list[bytes]``.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
from dataclasses import dataclass
from typing import Any, Literal

#: llama.cpp's mtmd marker. Its server replaces every attachment with this string
#: *before* applying a template, then swaps the marker for the model's real image
#: (or audio) tokens at tokenisation time. So a prompt bound for llama.cpp must
#: carry the marker, not the `[IMG]` (or whatever) that the template would emit.
#: Overridable in llama.cpp via LLAMA_MEDIA_MARKER; we pin it to the default.
MEDIA_MARKER = "<__media__>"

Kind = Literal["image", "audio", "video"]

#: Content-part types that carry a payload, and the modality each one means. Both
#: the plain names and the OpenAI-flavoured ones, because templates see both.
KIND_OF: dict[str, Kind] = {
    "image": "image",
    "image_url": "image",
    "audio": "audio",
    "input_audio": "audio",
    "video": "video",
    "input_video": "video",
}

MEDIA_TYPES = frozenset(KIND_OF)

#: What we can actually feed a model today. A video part still renders (you can see
#: where it would go), but sending one is refused rather than silently mangled.
SUPPORTED_KINDS: frozenset[Kind] = frozenset({"image", "audio"})

_DATA_URL = re.compile(r"^data:[^;,]*(;base64)?,", re.IGNORECASE)


class MediaError(ValueError):
    """An attachment could not be decoded, or this model cannot take it."""


@dataclass(slots=True)
class Media:
    kind: Kind
    data: bytes


def decode_payload(part: dict[str, Any]) -> bytes:
    """Pull the bytes out of a content part (a data: URL, or bare base64)."""
    raw = part.get("url") or part.get("data")
    if not isinstance(raw, str) or not raw:
        raise MediaError(f"{part.get('type')} part has no data — attach a file")

    payload = _DATA_URL.sub("", raw, count=1)
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MediaError(f"could not decode the {part.get('type')} attachment: {exc}") from exc


def load_image(data: bytes):
    """Bytes -> RGB PIL image."""
    from PIL import Image, UnidentifiedImageError

    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise MediaError(f"could not read the image: {exc}") from exc


def decode_audio(data: bytes, sample_rate: int):
    """Bytes -> mono float32 waveform at the encoder's sample rate.

    An audio encoder is trained at one sample rate (16 kHz, for every model that
    matters) and takes a single channel. Handing it a 48 kHz stereo MP3 unchanged
    does not fail loudly -- it just makes the model hear something twice as fast as
    the thing you gave it. So downmix and resample, always.
    """
    import numpy as np
    import soundfile
    import soxr

    try:
        wave, source_rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except (soundfile.LibsndfileError, RuntimeError, OSError) as exc:
        raise MediaError(
            f"could not decode the audio: {exc}. WAV, FLAC, OGG and MP3 are readable."
        ) from exc

    if wave.ndim > 1:  # stereo (or more) -> mono
        wave = wave.mean(axis=1)
    if source_rate != sample_rate:
        wave = soxr.resample(wave, source_rate, sample_rate)

    return np.asarray(wave, dtype=np.float32)


def audio_duration(data: bytes) -> float | None:
    """Seconds, for reporting. None if unreadable."""
    import soundfile

    try:
        info = soundfile.info(io.BytesIO(data))
    except Exception:  # noqa: BLE001 — this is only ever a nicety
        return None
    return float(info.duration)

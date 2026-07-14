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

SUPPORTED_KINDS: frozenset[Kind] = frozenset({"image", "audio", "video"})

#: Cap on frames pulled out of a container before subsampling. A 30-second clip at
#: 30 fps is 900 frames of raw RGB -- hundreds of megabytes -- and the model is only
#: ever going to look at a few dozen of them.
MAX_DECODED_FRAMES = 512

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


@dataclass(slots=True)
class DecodedVideo:
    #: (T, H, W, 3) uint8 RGB.
    frames: Any
    #: Frames per second *of this array* — not of the source file, because we
    #: stride. The model builds frame timestamps from it, so it has to describe
    #: what we actually hand over.
    fps: float
    #: Seconds of real time the clip covers.
    duration: float


def decode_video(data: bytes, frames_wanted: int = 32) -> DecodedVideo:
    """Bytes -> RGB frames, plus the timing the model needs to read them.

    Three things the processor will not do for you:

    * It samples a fixed number of frames (32, for Gemma) and **errors** if the clip
      has fewer -- so a one-second clip at 24 fps is rejected outright. Short clips
      are stretched up to the count instead, by repeating frames evenly.
    * It has no opinion about how many frames you decode. A 30-second clip at 30 fps
      is 900 frames of raw RGB, several hundred megabytes, of which the model looks
      at a few dozen. Stride the decode instead.
    * Given pre-sampled frames and no metadata it **guesses 24 fps**, and builds the
      frame timestamps it shows the model out of that guess. A 60 fps clip then reads
      as running at less than half speed. So report the real timing.
    """
    import av
    import numpy as np

    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.video:
                raise MediaError("that file has no video stream")

            stream = container.streams.video[0]
            stream.thread_type = "AUTO"

            duration = 0.0
            if stream.duration and stream.time_base:
                duration = float(stream.duration * stream.time_base)
            elif container.duration:
                duration = container.duration / av.time_base

            # Stride when the container knows its own length; otherwise decode until
            # the cap and subsample afterwards.
            total = stream.frames or 0
            stride = max(1, total // MAX_DECODED_FRAMES) if total else 1

            frames = []
            for index, frame in enumerate(container.decode(stream)):
                if index % stride:
                    continue
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) >= MAX_DECODED_FRAMES:
                    break

            source_fps = float(stream.average_rate) if stream.average_rate else 0.0
    except MediaError:
        raise
    except Exception as exc:  # noqa: BLE001 — PyAV raises a zoo of its own errors
        raise MediaError(f"could not decode the video: {exc}") from exc

    if not frames:
        raise MediaError("that video has no frames")

    if len(frames) < frames_wanted:
        # Too short for the processor's sampler. Stretch it by repeating frames
        # evenly rather than letting it refuse the clip.
        picks = np.linspace(0, len(frames) - 1, frames_wanted).round().astype(int)
        frames = [frames[i] for i in picks]

    if not duration and source_fps:
        duration = (total or len(frames)) / source_fps

    # The fps of what we are handing over, which is what the timestamps must be
    # built from — striding a 60 fps clip does not give the model 60 fps.
    fps = (len(frames) / duration) if duration > 0 else (source_fps or 24.0)

    return DecodedVideo(
        frames=np.stack(frames).astype(np.uint8),
        fps=fps,
        duration=duration or len(frames) / fps,
    )


def audio_duration(data: bytes) -> float | None:
    """Seconds, for reporting. None if unreadable."""
    import soundfile

    try:
        info = soundfile.info(io.BytesIO(data))
    except Exception:  # noqa: BLE001 — this is only ever a nicety
        return None
    return float(info.duration)

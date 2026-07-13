"""A fast, read-only parser for GGUF headers.

Why not use ``gguf.GGUFReader``? Because it materialises every metadata array as
numpy objects, and one of those arrays is the tokenizer vocabulary. On a 15B
model that is 131k strings, and reading a single header costs ~5.5 seconds --
warm, with the file in page cache. Scanning a directory of models with it is
hopeless.

The header itself is small (~8 MB on that same model). This parser mmaps the
file, walks the key/value block, and *skips* array payloads it does not need
rather than building objects from them, which brings the same read down to a few
milliseconds. Large arrays are reported as a summary (type, length, a short
preview) instead of in full.

We still lean on the ``gguf`` package for the quantisation enums, since those
gain new members over time and the names are worth getting from the source.
"""

from __future__ import annotations

import mmap
import struct
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"

#: Arrays with at most this many elements are returned in full; longer ones are
#: summarised. Keeps token vocabularies out of the response while preserving
#: genuinely useful small arrays (eos token ids, clip image mean/std, ...).
FULL_ARRAY_LIMIT = 64

#: How many elements of a summarised array to keep as a preview.
ARRAY_PREVIEW = 8


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


# struct format + byte width for the fixed-size scalar types
_SCALAR = {
    GGUFValueType.UINT8: ("<B", 1),
    GGUFValueType.INT8: ("<b", 1),
    GGUFValueType.UINT16: ("<H", 2),
    GGUFValueType.INT16: ("<h", 2),
    GGUFValueType.UINT32: ("<I", 4),
    GGUFValueType.INT32: ("<i", 4),
    GGUFValueType.FLOAT32: ("<f", 4),
    GGUFValueType.BOOL: ("<?", 1),
    GGUFValueType.UINT64: ("<Q", 8),
    GGUFValueType.INT64: ("<q", 8),
    GGUFValueType.FLOAT64: ("<d", 8),
}


class GGUFError(ValueError):
    """The file is not a GGUF file, or its header is malformed."""


@dataclass(slots=True)
class ArraySummary:
    """Stand-in for an array too large to return in full."""

    element_type: str
    length: int
    preview: list[Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "__array__": True,
            "element_type": self.element_type,
            "length": self.length,
            "preview": self.preview,
        }


@dataclass(slots=True)
class GGUFHeader:
    path: Path
    version: int
    tensor_count: int
    metadata: dict[str, Any] = field(default_factory=dict)
    #: Total number of weights, summed across tensor shapes.
    parameter_count: int = 0
    #: ggml type name -> number of tensors using it, e.g. {"Q4_K": 289, "F32": 97}
    tensor_types: dict[str, int] = field(default_factory=dict)
    #: Elements pulled out of otherwise-skipped arrays: key -> {index: value}.
    #: See the ``capture`` argument of :func:`read_gguf_header`.
    captured: dict[str, dict[int, Any]] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        value = self.metadata.get(key, default)
        return default if isinstance(value, ArraySummary) else value

    @property
    def architecture(self) -> str | None:
        return self.get("general.architecture")

    @property
    def is_projector(self) -> bool:
        """True for mmproj files -- the vision/audio encoder half of a VLM."""
        return self.architecture == "clip"


class _Cursor:
    """Sequential reader over an mmap, with a bounds-checked offset."""

    __slots__ = ("buf", "off", "size")

    def __init__(self, buf: memoryview, size: int) -> None:
        self.buf = buf
        self.off = 0
        self.size = size

    def _need(self, n: int) -> int:
        start = self.off
        end = start + n
        if end > self.size:
            raise GGUFError(f"header truncated: wanted {n} bytes at offset {start}")
        self.off = end
        return start

    def scalar(self, vtype: GGUFValueType) -> Any:
        fmt, width = _SCALAR[vtype]
        return struct.unpack_from(fmt, self.buf, self._need(width))[0]

    def u32(self) -> int:
        return struct.unpack_from("<I", self.buf, self._need(4))[0]

    def u64(self) -> int:
        return struct.unpack_from("<Q", self.buf, self._need(8))[0]

    def string(self) -> str:
        length = self.u64()
        start = self._need(length)
        return bytes(self.buf[start : start + length]).decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        self._need(self.u64())

    def skip(self, n: int) -> None:
        self._need(n)


def _read_value(cur: _Cursor, vtype: GGUFValueType) -> Any:
    if vtype == GGUFValueType.STRING:
        return cur.string()
    if vtype == GGUFValueType.ARRAY:
        return _read_array(cur)
    if vtype in _SCALAR:
        return cur.scalar(vtype)
    raise GGUFError(f"unknown GGUF value type {int(vtype)}")


def _skip_value(cur: _Cursor, vtype: GGUFValueType) -> None:
    """Advance past a value without building a Python object for it."""
    if vtype == GGUFValueType.STRING:
        cur.skip_string()
    elif vtype == GGUFValueType.ARRAY:
        _read_array(cur)  # arrays are self-describing; reading skips internally
    elif vtype in _SCALAR:
        cur.skip(_SCALAR[vtype][1])
    else:
        raise GGUFError(f"unknown GGUF value type {int(vtype)}")


def _read_array(
    cur: _Cursor,
    *,
    full: bool = False,
    wanted: Collection[int] | None = None,
    sink: dict[int, Any] | None = None,
) -> list[Any] | ArraySummary:
    """Read one array value.

    Args:
        full: materialise every element, however many there are.
        wanted: element indices to capture into ``sink`` while walking past the
            rest. This is how a special token id is resolved to its string
            without paying for the other 131k entries of the vocabulary.
    """
    etype = GGUFValueType(cur.u32())
    count = cur.u64()

    if full or count <= FULL_ARRAY_LIMIT:
        values = _read_all(cur, etype, count)
        if sink is not None and wanted:
            for index in wanted:
                if 0 <= index < count:
                    sink[index] = values[index]
        return values

    # Too big to hand back (this is where tokenizer vocabularies live). Take a
    # short preview, then walk the remainder without materialising anything.
    preview = [_read_value(cur, etype) for _ in range(min(ARRAY_PREVIEW, count))]
    if sink is not None and wanted:
        for index in wanted:
            if 0 <= index < len(preview):
                sink[index] = preview[index]
    remaining = count - len(preview)
    base = len(preview)

    if etype in _SCALAR:
        # Fixed width, so a wanted element is a direct offset -- no walking.
        width = _SCALAR[etype][1]
        start = cur.off
        cur.skip(width * remaining)
        if sink is not None and wanted:
            for index in wanted:
                if base <= index < count:
                    sink[index] = struct.unpack_from(
                        _SCALAR[etype][0], cur.buf, start + (index - base) * width
                    )[0]
    elif etype == GGUFValueType.STRING:
        # Variable width, and the hot path: a token vocabulary is ~131k strings.
        # Walk it inline -- going through _skip_value here costs ~1.4us per
        # element in dispatch overhead alone, which dominates the whole parse.
        # unpack_from raises if a length runs past the buffer, so this stays
        # bounds-safe without an explicit check per element.
        buf, off = cur.buf, cur.off
        unpack_from = struct.unpack_from
        capture = set(wanted) if (wanted and sink is not None) else ()
        for i in range(base, count):
            length = unpack_from("<Q", buf, off)[0]
            off += 8
            if i in capture:
                sink[i] = bytes(buf[off : off + length]).decode("utf-8", errors="replace")
            off += length
        if off > cur.size:
            raise GGUFError(f"header truncated: array of {count} strings overruns the file")
        cur.off = off
    else:
        # Nested arrays: rare, no need to specialise.
        for _ in range(remaining):
            _skip_value(cur, etype)

    return ArraySummary(element_type=etype.name, length=count, preview=preview)


def _read_all(cur: _Cursor, etype: GGUFValueType, count: int) -> list[Any]:
    """Materialise every element of an array."""
    if etype in _SCALAR and count > 1:
        # Bulk-unpack numerics in one call. A 131k-entry token_type array costs
        # microseconds this way and tens of milliseconds element by element.
        fmt, width = _SCALAR[etype]
        start = cur.off
        cur.skip(width * count)
        return list(struct.unpack_from(f"<{count}{fmt[1]}", cur.buf, start))
    return [_read_value(cur, etype) for _ in range(count)]


def _read_tensor_info(cur: _Cursor, count: int) -> tuple[int, dict[str, int]]:
    """Walk the tensor directory, returning (parameter_count, type histogram)."""
    from gguf import GGMLQuantizationType  # local: keeps module import cheap

    params = 0
    types: dict[str, int] = {}
    for _ in range(count):
        cur.skip_string()  # tensor name
        n_dims = cur.u32()
        elements = 1
        for _ in range(n_dims):
            elements *= cur.u64()
        raw_type = cur.u32()
        cur.skip(8)  # offset into the tensor data blob

        params += elements
        try:
            name = GGMLQuantizationType(raw_type).name
        except ValueError:
            name = f"TYPE_{raw_type}"  # a quant type newer than our gguf package
        types[name] = types.get(name, 0) + 1
    return params, types


def read_gguf_header(
    path: str | Path,
    *,
    with_tensors: bool = True,
    full_arrays: Collection[str] = (),
    capture: Mapping[str, Collection[int]] | None = None,
) -> GGUFHeader:
    """Parse the metadata header of a GGUF file.

    Only the header is touched -- the tensor data blob is never read, so this is
    cheap even on a 30 GB checkpoint.

    Args:
        with_tensors: also walk the tensor directory to compute the parameter
            count and quantisation histogram. Skip it for the fastest possible
            read when you only need the key/value metadata.
        full_arrays: keys whose arrays should be returned in full, however long
            (used for ``tokenizer.ggml.token_type``, which is numeric and bulk
            reads in microseconds).
        capture: key -> element indices to pull out of an array that is otherwise
            skipped. Lands in ``header.captured``. This is how a special token id
            becomes a token string without materialising the whole vocabulary.
    """
    path = Path(path)
    with open(path, "rb") as fh:
        size = path.stat().st_size
        if size < 24:
            raise GGUFError(f"{path.name}: too small to be a GGUF file")

        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            buf = memoryview(mm)
            try:
                cur = _Cursor(buf, size)

                if bytes(cur.buf[:4]) != GGUF_MAGIC:
                    raise GGUFError(f"{path.name}: not a GGUF file (bad magic)")
                cur.skip(4)

                version = cur.u32()
                if version < 2:
                    # v1 sized its lengths with u32 rather than u64.
                    raise GGUFError(f"{path.name}: GGUF v{version} is too old to read")

                tensor_count = cur.u64()
                kv_count = cur.u64()

                metadata: dict[str, Any] = {}
                captured: dict[str, dict[int, Any]] = {}
                for _ in range(kv_count):
                    key = cur.string()
                    vtype = GGUFValueType(cur.u32())
                    if vtype == GGUFValueType.ARRAY:
                        wanted = capture.get(key) if capture else None
                        sink: dict[int, Any] = {}
                        metadata[key] = _read_array(
                            cur,
                            full=key in full_arrays,
                            wanted=wanted,
                            sink=sink if wanted else None,
                        )
                        if sink:
                            captured[key] = sink
                    else:
                        metadata[key] = _read_value(cur, vtype)

                params, types = _read_tensor_info(cur, tensor_count) if with_tensors else (0, {})
            finally:
                buf.release()  # mmap will not close while a memoryview is open

    return GGUFHeader(
        path=path,
        version=version,
        tensor_count=tensor_count,
        metadata=metadata,
        parameter_count=params,
        tensor_types=types,
        captured=captured,
    )


def quantization_label(header: GGUFHeader) -> str | None:
    """Human-facing quant name, e.g. ``Q4_K_M``.

    ``general.file_type`` is the authoritative label: it distinguishes mixes that
    the tensor types alone cannot (Q4_K_S and Q4_K_M are both mostly Q4_K). Fall
    back to the dominant tensor type when the key is absent, which happens with
    some third-party converters.
    """
    from gguf import LlamaFileType

    ftype = header.get("general.file_type")
    if isinstance(ftype, int):
        try:
            # e.g. MOSTLY_Q4_K_M -> Q4_K_M, ALL_F32 -> F32
            name = LlamaFileType(ftype).name
            return name.removeprefix("MOSTLY_").removeprefix("ALL_")
        except ValueError:
            pass

    if header.tensor_types:
        quants = {t: n for t, n in header.tensor_types.items() if t not in ("F32", "F16")}
        pool = quants or header.tensor_types
        return max(pool, key=lambda t: pool[t])
    return None

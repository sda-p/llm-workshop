"""Token-ID inspection: what the model *actually* receives, token by token.

Two backends, one shape of answer.

**transformers** is easy: a fast tokenizer hands back offsets directly.

**GGUF** has no Python tokenizer, and reimplementing BPE/SPM detokenisation to get
one would be a correctness liability across model families. Instead we shell out
to ``llama-tokenize``, which loads the model with ``vocab_only`` -- 0.9 s and
360 MB even on an 8.8 GB checkpoint, because the weights are never touched. It is
the same tokenizer the model will actually be run with, which is the whole point.

Both paths report byte offsets into the source text, so a format tag can be lined
up against the tokens it really produced. That is how you find out that a template
emitting ``<|begin_system|>`` against a vocabulary with no such token is quietly
spending six tokens on it.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from . import paths
from .discovery import Model
from .tokenizer_info import TokenizerInfo

#: `  1234 -> 'piece'` -- but a piece can itself contain newlines and quotes, so
#: this only ever anchors the *start* of a token; see _parse_llama_output.
_ANCHOR = re.compile(r"^\s*(\d+) -> '")

_TOKENIZE_TIMEOUT = 300


class TokenizerUnavailable(RuntimeError):
    """No tokenizer could be run for this model."""


@dataclass(slots=True)
class Token:
    id: int
    piece: str
    #: Byte offsets into the source text. None when alignment could not be
    #: established -- better to say so than to draw a highlight in the wrong place.
    start: int | None = None
    end: int | None = None
    special: bool = False


@dataclass(slots=True)
class Tokenization:
    tokens: list[Token]
    backend: str
    #: True when every token carries an exact offset into the source text.
    aligned: bool

    @property
    def count(self) -> int:
        return len(self.tokens)


def _parse_llama_output(stdout: str, expected: int) -> list[tuple[int, str]]:
    """Parse ``llama-tokenize`` output into (id, piece) pairs.

    Pieces are printed raw on Linux -- no escaping -- so a token whose text is
    ``'>\\n'`` spills across a line boundary. Reconstruct by treating the next
    anchor (or the trailing count line) as the terminator, then check the total
    against the count llama-tokenize reports. A parse that silently dropped a
    token would corrupt every offset after it, so a mismatch is an error, not a
    shrug.
    """
    lines = stdout.split("\n")
    body = [ln for ln in lines if not ln.startswith("Total number of tokens:")]
    while body and body[-1] == "":
        body.pop()

    tokens: list[tuple[int, str]] = []
    i = 0
    while i < len(body):
        match = _ANCHOR.match(body[i])
        if not match:
            raise TokenizerUnavailable(f"unparsable llama-tokenize output: {body[i]!r}")

        piece = body[i][match.end() :]
        # Absorb continuation lines until the piece's closing quote lines up with
        # the start of the next token.
        while not (
            piece.endswith("'") and (i + 1 >= len(body) or _ANCHOR.match(body[i + 1]) is not None)
        ):
            i += 1
            if i >= len(body):
                raise TokenizerUnavailable("truncated llama-tokenize output")
            piece += "\n" + body[i]

        tokens.append((int(match.group(1)), piece[:-1]))
        i += 1

    if len(tokens) != expected:
        raise TokenizerUnavailable(
            f"llama-tokenize reported {expected} tokens but {len(tokens)} were parsed"
        )
    return tokens


def _tokenize_gguf(model: Model, text: str, info: TokenizerInfo) -> Tokenization:
    binary = paths.llama_binary("llama-tokenize")
    if not binary.is_file():
        raise TokenizerUnavailable("llama.cpp is not built -- run scripts/build-llama.sh")

    # Via a file, not -p: the text is a full prompt with newlines and quotes in
    # it, and it has no business going through argv.
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as handle:
        handle.write(text)
        prompt_file = handle.name

    try:
        result = subprocess.run(
            [
                str(binary),
                "-m",
                str(model.path),
                "-f",
                prompt_file,
                # The chat template already emits BOS. Letting the tokenizer add
                # another would double it -- a classic way to quietly degrade a
                # prompt.
                "--no-bos",
                # Do not interpret backslash escapes: a literal \n in the text is
                # a backslash and an n, and must tokenise as such.
                "--no-escape",
                "--log-disable",
                "--show-count",
            ],
            capture_output=True,
            text=True,
            timeout=_TOKENIZE_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise TokenizerUnavailable("llama-tokenize timed out") from exc
    finally:
        Path(prompt_file).unlink(missing_ok=True)

    if result.returncode != 0:
        raise TokenizerUnavailable(
            f"llama-tokenize failed: {result.stderr.strip() or result.returncode}"
        )

    counts = [ln for ln in result.stdout.split("\n") if ln.startswith("Total number of tokens:")]
    if not counts:
        raise TokenizerUnavailable("llama-tokenize printed no token count")
    expected = int(counts[0].split(":")[1])

    pairs = _parse_llama_output(result.stdout, expected)

    # llama.cpp gives us pieces, not offsets. Concatenating the pieces
    # reconstructs the input exactly -- verify that rather than assume it, and
    # fall back to offset-less tokens if a vocabulary ever breaks the assumption.
    aligned = "".join(piece for _, piece in pairs) == text

    tokens: list[Token] = []
    cursor = 0
    for token_id, piece in pairs:
        if aligned:
            start, end = cursor, cursor + len(piece)
            cursor = end
        else:
            start = end = None
        tokens.append(
            Token(
                id=token_id,
                piece=piece,
                start=start,
                end=end,
                special=token_id in info.control_ids,
            )
        )

    return Tokenization(tokens=tokens, backend="llama.cpp", aligned=aligned)


_hf_tokenizers: dict[str, object] = {}
_hf_lock = threading.Lock()


def _load_hf_tokenizer(model: Model):
    with _hf_lock:
        cached = _hf_tokenizers.get(model.id)
    if cached is not None:
        return cached

    from transformers import AutoTokenizer  # heavy import, keep it lazy

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model.path))
    except Exception as exc:  # noqa: BLE001 -- transformers raises a menagerie
        raise TokenizerUnavailable(f"could not load tokenizer for {model.name}: {exc}") from exc

    with _hf_lock:
        _hf_tokenizers[model.id] = tokenizer
    return tokenizer


def _tokenize_hf(model: Model, text: str, info: TokenizerInfo) -> Tokenization:
    tokenizer = _load_hf_tokenizer(model)

    # add_special_tokens=False: the chat template has already placed every special
    # token exactly where it wants them. Letting the tokenizer add its own on top
    # is how prompts end up with two BOS tokens.
    if tokenizer.is_fast:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
    else:
        encoded = tokenizer(text, add_special_tokens=False)
        offsets = None

    ids = encoded["input_ids"]
    tokens: list[Token] = []
    for index, token_id in enumerate(ids):
        start = end = None
        piece = ""
        if offsets is not None:
            start, end = offsets[index]
            piece = text[start:end]
        else:
            piece = tokenizer.convert_ids_to_tokens(token_id)
        tokens.append(
            Token(
                id=token_id,
                piece=piece,
                start=start,
                end=end,
                special=token_id in info.control_ids,
            )
        )

    return Tokenization(tokens=tokens, backend="transformers", aligned=offsets is not None)


#: Tokenising a GGUF costs ~1 s (a fresh process loads the vocabulary each time),
#: and the editor will ask for the same context repeatedly. Small LRU.
_CACHE_SIZE = 32
_cache: OrderedDict[tuple[str, str], Tokenization] = OrderedDict()
_cache_lock = threading.Lock()


def tokenize(model: Model, text: str, info: TokenizerInfo) -> Tokenization:
    """Tokenise text with the model's own tokenizer."""
    key = (model.id, text)
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit

    if model.format == "gguf":
        result = _tokenize_gguf(model, text, info)
    else:
        result = _tokenize_hf(model, text, info)

    with _cache_lock:
        _cache[key] = result
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return result


def count_tokens_in_span(tokens: list[Token], start: int, end: int) -> int:
    """How many tokens overlap [start, end).

    The payoff of the whole exercise: line a format tag up against the tokens it
    produced. One means the vocabulary has the tag. Six means the model is reading
    it as ``' <'``, ``'|'``, ``'begin'``, ``'_system'``, ``'|'``, ``'>'``.
    """
    return sum(
        1
        for t in tokens
        if t.start is not None and t.end is not None and t.start < end and t.end > start
    )

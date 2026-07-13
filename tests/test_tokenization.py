from __future__ import annotations

import pytest

from llm_workshop.tokenization import (
    Token,
    TokenizerUnavailable,
    _parse_llama_output,
    count_tokens_in_span,
)


class TestParseLlamaOutput:
    """llama-tokenize prints pieces raw and unescaped on Linux, so parsing its
    output is not a one-liner. A dropped token would shift every offset after it."""

    def test_simple(self):
        out = "     1 -> '<s>'\n 22177 -> 'Hello'\nTotal number of tokens: 2\n"
        assert _parse_llama_output(out, 2) == [(1, "<s>"), (22177, "Hello")]

    def test_piece_containing_a_newline(self):
        """A real token from Apriel's vocabulary is '>\\n' -- the piece itself
        spans a line break, so a line-per-token parser silently corrupts."""
        out = "  1561 -> '>\n'\n  4568 -> 'You'\nTotal number of tokens: 2\n"
        assert _parse_llama_output(out, 2) == [(1561, ">\n"), (4568, "You")]

    def test_piece_containing_a_quote(self):
        out = "   123 -> '''\n   456 -> 'ok'\nTotal number of tokens: 2\n"
        assert _parse_llama_output(out, 2) == [(123, "'"), (456, "ok")]

    def test_piece_that_is_only_a_newline(self):
        out = "   198 -> '\n'\nTotal number of tokens: 1\n"
        assert _parse_llama_output(out, 1) == [(198, "\n")]

    def test_piece_with_leading_space(self):
        out = "  4304 -> ' world'\nTotal number of tokens: 1\n"
        assert _parse_llama_output(out, 1) == [(4304, " world")]

    def test_count_mismatch_is_an_error(self):
        """Silently returning fewer tokens than llama-tokenize found would put
        every subsequent offset in the wrong place. Fail loudly instead."""
        out = "     1 -> '<s>'\nTotal number of tokens: 2\n"
        with pytest.raises(TokenizerUnavailable, match="reported 2 tokens but 1"):
            _parse_llama_output(out, 2)

    def test_garbage_is_an_error(self):
        with pytest.raises(TokenizerUnavailable, match="unparsable"):
            _parse_llama_output("this is not tokenizer output\n", 1)


class TestCountTokensInSpan:
    def _tokens(self, spans):
        return [Token(id=i, piece="x", start=s, end=e) for i, (s, e) in enumerate(spans)]

    def test_single_token_tag(self):
        # <|end|> occupying [10, 17) as one token
        tokens = self._tokens([(0, 10), (10, 17), (17, 20)])
        assert count_tokens_in_span(tokens, 10, 17) == 1

    def test_shredded_tag(self):
        """The Apriel case: <|begin_system|> spans [3, 19) and the vocabulary has
        no such token, so it costs six."""
        tokens = self._tokens([(0, 3), (3, 5), (5, 6), (6, 11), (11, 18), (18, 19), (19, 20)])
        assert count_tokens_in_span(tokens, 3, 19) == 5

    def test_partial_overlap_counts(self):
        tokens = self._tokens([(0, 5), (5, 10)])
        assert count_tokens_in_span(tokens, 3, 7) == 2

    def test_unaligned_tokens_are_ignored(self):
        tokens = [Token(id=1, piece="x", start=None, end=None)]
        assert count_tokens_in_span(tokens, 0, 10) == 0

    def test_adjacent_tokens_do_not_count(self):
        """A token ending exactly where the span starts does not overlap it."""
        tokens = self._tokens([(0, 5), (5, 10)])
        assert count_tokens_in_span(tokens, 5, 10) == 1

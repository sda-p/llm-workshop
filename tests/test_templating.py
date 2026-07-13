from __future__ import annotations

import pytest

from llm_workshop.templating import TemplateError, compile_template, find_tags, render

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

MESSAGES = [
    {"role": "system", "content": "Be terse."},
    {"role": "user", "content": "Hi"},
]


def test_renders_a_conversation():
    out = render(CHATML, MESSAGES, add_generation_prompt=False)
    assert out == "<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"


def test_add_generation_prompt():
    out = render(CHATML, MESSAGES, add_generation_prompt=True)
    assert out.endswith("<|im_start|>assistant\n")


def test_special_tokens_reach_the_template():
    out = render(
        "{{ bos_token }}hello{{ eos_token }}",
        [],
        special_tokens={"bos_token": "<s>", "eos_token": "</s>"},
    )
    assert out == "<s>hello</s>"


def test_tools_and_documents_reach_the_template():
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    out = render(
        "{% for t in tools %}{{ t['function']['name'] }}{% endfor %}"
        "{% for d in documents %}|{{ d['title'] }}{% endfor %}",
        [],
        tools=tools,
        documents=[{"title": "doc1", "text": "..."}],
    )
    assert out == "get_weather|doc1"


def test_extra_variables_reach_the_template():
    out = render("{{ enable_thinking }}", [], extra={"enable_thinking": True})
    assert out == "True"


def test_trim_blocks_and_lstrip_blocks_are_on():
    """transformers renders with both enabled. Without them, every block tag
    would leave behind a newline and the prompt would be subtly wrong."""
    out = render("{% if true %}\nX\n{% endif %}", [])
    assert out == "X\n"


def test_loopcontrols_extension_is_available():
    out = render(
        "{% for i in [1,2,3] %}{% if i == 2 %}{% break %}{% endif %}{{ i }}{% endfor %}", []
    )
    assert out == "1"


def test_tojson_does_not_escape_html():
    """Jinja's built-in tojson escapes <, > and &, which mangles tool-call
    arguments. transformers overrides the filter and so do we."""
    out = render("{{ value | tojson }}", [], extra={"value": {"expr": "a < b && c > d"}})
    assert out == '{"expr": "a < b && c > d"}'


def test_tojson_keeps_non_ascii():
    out = render("{{ value | tojson }}", [], extra={"value": {"x": "café"}})
    assert out == '{"x": "café"}'


def test_strftime_now_is_available():
    out = render("{{ strftime_now('%Y') }}", [])
    assert len(out) == 4 and out.isdigit()


def test_generation_tag_renders():
    """Templates that mark assistant turns with {% generation %} must still
    render; without the extension registered Jinja rejects the tag outright."""
    out = render("a{% generation %}b{% endgeneration %}c", [])
    assert out == "abc"


def test_raise_exception_surfaces_the_template_authors_message():
    """A template rejecting its input is not a server fault -- the message is
    written for a human and must survive intact."""
    with pytest.raises(TemplateError, match="System messages are not supported"):
        render("{{ raise_exception('System messages are not supported') }}", [])


def test_syntax_error_reports_a_line_number():
    with pytest.raises(TemplateError) as exc:
        compile_template("ok\n{% if %}\n")
    assert exc.value.line == 2


def test_sandbox_blocks_attribute_escapes():
    """The environment is sandboxed: a hand-pasted template is untrusted input."""
    with pytest.raises(TemplateError):
        render("{{ ''.__class__.__mro__ }}", [])


def test_bad_message_shape_is_a_template_error_not_a_crash():
    with pytest.raises(TemplateError):
        render(
            "{% for m in messages %}{{ m['content'][0]['text'] }}{% endfor %}", [{"role": "user"}]
        )


def test_multimodal_content_parts_pass_through():
    parts = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is this?"}]}
    ]
    out = render(
        "{% for m in messages %}{% for p in m['content'] %}"
        "{% if p['type'] == 'image' %}<|image|>{% else %}{{ p['text'] }}{% endif %}"
        "{% endfor %}{% endfor %}",
        parts,
    )
    assert out == "<|image|>what is this?"


class TestFindTags:
    def test_marks_vocabulary_tokens_as_special(self):
        spans = find_tags("<|im_start|>user<|im_end|>", ["<|im_start|>", "<|im_end|>"])

        assert [(s.text, s.kind) for s in spans] == [
            ("<|im_start|>", "special"),
            ("<|im_end|>", "special"),
        ]

    def test_flags_tags_the_vocabulary_does_not_contain(self):
        """The Apriel case: the model's own template emits <|begin_system|>, and
        its vocabulary has no such token -- so the model sees several ordinary
        tokens where the author meant one. Worth flagging, not hiding."""
        spans = find_tags("<|begin_system|>hi<|end|>", ["<|end|>"])

        assert [(s.text, s.kind) for s in spans] == [
            ("<|begin_system|>", "unknown"),
            ("<|end|>", "special"),
        ]

    def test_longest_token_wins(self):
        spans = find_tags("<|im_start|>assistant", ["<|im_start|>", "<|im_start|>assistant"])
        assert [s.text for s in spans] == ["<|im_start|>assistant"]

    def test_spans_point_at_the_right_offsets(self):
        text = "hello <|eot|> world"
        span = find_tags(text, ["<|eot|>"])[0]
        assert text[span.start : span.end] == "<|eot|>"

    def test_prose_is_not_mistaken_for_tags(self):
        assert find_tags("see [1] and a < b, x > y", ["<|im_end|>"]) == []

    def test_no_control_tokens_still_finds_unknown_tags(self):
        spans = find_tags("<|weird|>", [])
        assert [(s.text, s.kind) for s in spans] == [("<|weird|>", "unknown")]


class TestMediaTags:
    def test_the_media_marker_is_its_own_kind(self):
        """The backend swaps this for image embeddings — the model never sees these
        characters, so calling them tokens would be a lie."""
        spans = find_tags("a<__media__>b", [], media_marker="<__media__>")

        assert [(s.text, s.kind) for s in spans] == [("<__media__>", "media")]

    def test_the_marker_wins_over_the_unknown_tag_heuristic(self):
        spans = find_tags("<|begin_user|><__media__>", ["<|x|>"], media_marker="<__media__>")

        assert [(s.text, s.kind) for s in spans] == [
            ("<|begin_user|>", "unknown"),
            ("<__media__>", "media"),
        ]

    def test_no_marker_means_no_media_tags(self):
        """A transformers checkpoint keeps its own image token, which really is in
        the vocabulary — there is no marker to find."""
        assert find_tags("<__media__>", []) == []

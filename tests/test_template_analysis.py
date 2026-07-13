"""Reading a template's knobs off its own syntax tree.

The templates here are miniatures of the real thing: Gemma-4 and Qwen-3.5 both gate
their scratchpad on `enable_thinking`, and Gemma-4 additionally runs an ungated
`strip_thinking()` macro over assistant history.
"""

from __future__ import annotations

import pytest

from llm_workshop.template_analysis import analyze, compile_with_neutralized
from llm_workshop.templating import TemplateError, render

# The shape that matters, boiled down: a flag that opens the scratchpad, and a
# macro that scrubs scratchpads out of history.
REASONING = """
{%- macro strip_thinking(text) -%}
    {%- set ns = namespace(out='') -%}
    {%- for part in text.split('<end>') -%}
        {%- if '<think>' in part -%}
            {%- set ns.out = ns.out + part.split('<think>')[0] -%}
        {%- else -%}
            {%- set ns.out = ns.out + part -%}
        {%- endif -%}
    {%- endfor -%}
    {{- ns.out | trim -}}
{%- endmacro -%}
{%- for message in messages -%}
    {%- set role = message['role'] -%}
    <|{{ role }}|>
    {%- if role == 'assistant' -%}{{ strip_thinking(message['content']) }}
    {%- else -%}{{ message['content'] }}{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    <|assistant|>
    {%- if not (enable_thinking is defined and enable_thinking) -%}<think><end>{%- endif -%}
{%- endif -%}
"""

MESSAGES = [{"role": "user", "content": "hi"}]


class TestAnalyze:
    def test_finds_the_reasoning_flag(self):
        interface = analyze(REASONING)

        assert [v.name for v in interface.variables] == ["enable_thinking"]
        flag = interface.variables[0]
        assert flag.kind == "boolean"
        # The template asks `is defined`, so unset and false are different states.
        assert flag.checks_defined is True

    def test_locals_are_not_knobs(self):
        """A template assigns dozens of names to itself — `role`, namespaces, loop
        variables. jinja2.meta reports every one of them as undeclared; none of
        them is a knob the user can turn."""
        names = {v.name for v in analyze(REASONING).variables}

        assert "role" not in names
        assert "ns" not in names
        assert "part" not in names
        assert "message" not in names

    def test_the_standard_calling_convention_is_not_a_knob(self):
        names = {v.name for v in analyze(REASONING).variables}

        assert "messages" not in names
        assert "add_generation_prompt" not in names
        assert "bos_token" not in names

    def test_finds_macros_and_their_arguments(self):
        macros = {m.name: m for m in analyze(REASONING).macros}

        assert macros["strip_thinking"].args == ["text"]
        assert macros["strip_thinking"].neutralizable is True

    def test_a_non_conditional_variable_is_a_value_not_a_toggle(self):
        interface = analyze("{{ reasoning_effort }}{% for m in messages %}{% endfor %}")

        assert interface.variables[0].name == "reasoning_effort"
        assert interface.variables[0].kind == "value"

    def test_a_template_with_no_knobs_reports_none(self):
        interface = analyze("{% for m in messages %}{{ m['content'] }}{% endfor %}")

        assert interface.variables == []
        assert interface.macros == []

    def test_a_broken_template_raises_with_a_line(self):
        with pytest.raises(TemplateError) as exc:
            analyze("ok\n{% if %}")
        assert exc.value.line == 2


class TestEnableThinking:
    """The behaviour the flag actually controls."""

    def test_unset_pre_closes_the_scratchpad(self):
        out = render(REASONING, MESSAGES, add_generation_prompt=True)

        # An empty, already-closed think block: the model is being told not to.
        assert out.endswith("<|assistant|><think><end>")

    def test_false_pre_closes_it_too(self):
        out = render(
            REASONING, MESSAGES, add_generation_prompt=True, extra={"enable_thinking": False}
        )
        assert out.endswith("<think><end>")

    def test_true_leaves_the_scratchpad_open(self):
        out = render(
            REASONING, MESSAGES, add_generation_prompt=True, extra={"enable_thinking": True}
        )

        # Nothing after the turn header: the model writes its own think block.
        assert out.endswith("<|assistant|>")
        assert "<think><end>" not in out


class TestNeutralize:
    HISTORY = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "<think>secret reasoning<end>Hello!"},
    ]

    def test_history_is_scrubbed_by_default(self):
        """The intended use: the model never sees its own old scratchpads."""
        out = render(REASONING, self.HISTORY, add_generation_prompt=False)

        assert "secret reasoning" not in out
        assert "Hello!" in out

    def test_neutralizing_the_macro_leaves_the_scratchpads_in(self):
        """The out-of-distribution stress case, which no template variable exposes —
        the macro runs unconditionally, so the macro itself has to be stubbed."""
        template = compile_with_neutralized(REASONING, ["strip_thinking"])
        out = render(template, self.HISTORY, add_generation_prompt=False)

        assert "secret reasoning" in out
        assert "Hello!" in out

    def test_neutralizing_is_opt_in(self):
        template = compile_with_neutralized(REASONING, [])
        out = render(template, self.HISTORY, add_generation_prompt=False)

        assert "secret reasoning" not in out

    def test_naming_a_macro_that_does_not_exist_is_an_error(self):
        with pytest.raises(TemplateError, match="no macro named"):
            compile_with_neutralized(REASONING, ["nonexistent"])

    def test_a_zero_argument_macro_neutralizes_to_nothing(self):
        source = "{% macro banner() %}HEADER{% endmacro %}{{ banner() }}body"

        assert render(source, []) == "HEADERbody"
        assert render(compile_with_neutralized(source, ["banner"]), []) == "body"

"""Pin our Jinja environment against the one transformers actually uses.

We render chat templates ourselves rather than calling ``apply_chat_template``,
because a GGUF model has no transformers tokenizer to call it on. That buys us a
liability: if transformers changes its environment, our renders drift, and a
drifting prompt does not raise -- it just quietly feeds the model something
slightly different from what everyone else feeds it.

So we compile the same template both ways and demand identical output. If
transformers moves, this test fails and tells us to follow.
"""

from __future__ import annotations

import pytest

from llm_workshop.templating import build_environment

transformers_compile = pytest.importorskip(
    "transformers.utils.chat_template_utils"
)._compile_jinja_template


MESSAGES = [
    {"role": "system", "content": "Be terse."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi."},
    {"role": "user", "content": "Bye"},
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a <city> & region",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]

# Each of these leans on a different quirk of the environment: block trimming,
# the overridden tojson, loopcontrols, the generation tag, non-ascii handling.
TEMPLATES = {
    "chatml": (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    ),
    "whitespace_control": (
        "{% for m in messages %}\n"
        "  {% if m['role'] == 'system' %}\n"
        "SYS: {{ m['content'] }}\n"
        "  {% else %}\n"
        "{{ m['role'] }}: {{ m['content'] }}\n"
        "  {% endif %}\n"
        "{% endfor %}"
    ),
    "bos_eos": (
        "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{{ eos_token }}{% endfor %}"
    ),
    "tools_tojson": (
        "{% if tools %}{% for t in tools %}{{ t | tojson }}\n{% endfor %}{% endif %}"
        "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    ),
    "tojson_indent": "{{ tools | tojson(indent=2) }}",
    "loopcontrols": (
        "{% for m in messages %}{% if m['role'] == 'assistant' %}{% break %}{% endif %}"
        "{{ m['content'] }}|{% endfor %}"
    ),
    "generation_tag": (
        "{% for m in messages %}{% if m['role'] == 'assistant' %}"
        "{% generation %}{{ m['content'] }}{% endgeneration %}"
        "{% else %}{{ m['content'] }}{% endif %}{% endfor %}"
    ),
    "non_ascii": "{% for m in messages %}{{ m['content'] }} — café 🙂\n{% endfor %}",
    "strip_blocks": "{%- for m in messages %}\n  {{- m['role'] -}}\n{% endfor -%}\n",
}


@pytest.mark.parametrize("name", sorted(TEMPLATES))
@pytest.mark.parametrize("add_generation_prompt", [True, False])
def test_matches_transformers(name: str, add_generation_prompt: bool):
    source = TEMPLATES[name]
    kwargs = dict(
        messages=MESSAGES,
        tools=TOOLS,
        documents=None,
        add_generation_prompt=add_generation_prompt,
        bos_token="<s>",
        eos_token="</s>",
    )

    theirs = transformers_compile(source).render(**kwargs)
    ours = build_environment().from_string(source).render(**kwargs)

    assert ours == theirs


def test_raise_exception_behaves_the_same():
    source = "{{ raise_exception('nope') }}"

    with pytest.raises(Exception) as theirs:
        transformers_compile(source).render(messages=[])
    with pytest.raises(Exception) as ours:
        build_environment().from_string(source).render(messages=[])

    assert str(ours.value) == str(theirs.value)

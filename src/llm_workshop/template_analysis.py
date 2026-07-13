"""What knobs does this chat template actually have?

Reasoning models are configured through their template, not their weights.
Gemma-4 and Qwen-3.5 both take an ``enable_thinking`` variable that decides whether
the generation prompt leaves a scratchpad *open* for the model to think in, or
pre-closes it and forces a direct answer. Miss it and you only ever see half the
model — which is exactly what happens by default, silently.

Rather than hardcode a list of blessed variable names (which would go stale the
moment a new model invents one), we read them off the template's own syntax tree.
Anything the template loads but never assigns, and that isn't part of the standard
calling convention, is a knob the user is allowed to turn.

Macros get the same treatment. Gemma-4's ``strip_thinking()`` runs unconditionally
over assistant history and no variable gates it, so the only way to ask "what
happens if the scratchpads stay in?" is to neutralise the macro itself. We do that
on the AST — replace its body with a passthrough of its first argument — rather
than by rewriting source text, which is a good way to mangle a template.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import jinja2
from jinja2 import nodes

from .templating import TemplateError, build_environment

#: The calling convention every chat template shares. Not knobs -- we always supply
#: these. Mirrors what transformers passes.
STANDARD_VARIABLES = frozenset(
    {
        "messages",
        "tools",
        "documents",
        "add_generation_prompt",
        "bos_token",
        "eos_token",
        "unk_token",
        "pad_token",
        "sep_token",
        "cls_token",
        "mask_token",
        "eot_token",
        "eom_token",
        "additional_special_tokens",
    }
)

#: Jinja gives these to every template.
_BUILTIN_NAMES = frozenset({"loop", "range", "dict", "namespace", "lipsum", "cycler", "joiner"})

VariableKind = Literal["boolean", "value"]


@dataclass(slots=True)
class TemplateVariable:
    name: str
    #: Whether the template only ever uses it as a condition. Drives the UI: a
    #: boolean gets a tri-state toggle, anything else a free JSON value.
    kind: VariableKind
    #: The template guards it with `is defined`, so *unset* and *false* are not the
    #: same thing and the UI must be able to express both.
    checks_defined: bool = False


@dataclass(slots=True)
class TemplateMacro:
    name: str
    args: list[str] = field(default_factory=list)

    @property
    def neutralizable(self) -> bool:
        """A one-or-more-argument macro can be stubbed out to return its input.

        That is what turns ``strip_thinking(content)`` into ``content``.
        """
        return bool(self.args)


@dataclass(slots=True)
class TemplateInterface:
    variables: list[TemplateVariable] = field(default_factory=list)
    macros: list[TemplateMacro] = field(default_factory=list)


def _target_names(target: nodes.Node) -> set[str]:
    if isinstance(target, nodes.Name):
        return {target.name}
    if isinstance(target, nodes.NSRef):
        # {% set ns.field = ... %} assigns through `ns`, which was declared earlier.
        return {target.name}
    if isinstance(target, nodes.Tuple):
        return {item.name for item in target.items if isinstance(item, nodes.Name)}
    return set()


def _assigned_names(tree: nodes.Template) -> set[str]:
    """Every name the template binds itself.

    jinja2.meta.find_undeclared_variables is not enough on its own: it reports any
    name assigned inside a loop or branch as undeclared, so a real template comes
    back claiming `role`, `ns_txt` and two dozen other locals are knobs.
    """
    names: set[str] = set()

    for node in tree.find_all((nodes.Assign, nodes.AssignBlock)):
        names |= _target_names(node.target)
    for node in tree.find_all(nodes.For):
        names |= _target_names(node.target)
    for node in tree.find_all(nodes.With):
        for target in node.targets:
            names |= _target_names(target)
    for node in tree.find_all(nodes.Macro):
        names.add(node.name)
        names |= {arg.name for arg in node.args}

    return names


def _conditional_names(tree: nodes.Template) -> set[str]:
    """Names used only as conditions — i.e. the ones that behave like flags."""
    names: set[str] = set()

    def collect(expr: nodes.Node) -> None:
        for name in expr.find_all(nodes.Name):
            names.add(name.name)

    for node in tree.find_all(nodes.If):
        collect(node.test)
    for node in tree.find_all(nodes.CondExpr):
        collect(node.test)
    for node in tree.find_all(nodes.Not):
        collect(node.node)

    return names


def _defined_guarded_names(tree: nodes.Template) -> set[str]:
    """Names the template probes with `is defined`."""
    names: set[str] = set()
    for test in tree.find_all(nodes.Test):
        if test.name == "defined" and isinstance(test.node, nodes.Name):
            names.add(test.node.name)
    return names


def parse(source: str, env: jinja2.Environment | None = None) -> nodes.Template:
    env = env or build_environment()
    try:
        return env.parse(source)
    except jinja2.TemplateSyntaxError as exc:
        raise TemplateError(f"template syntax error: {exc.message}", line=exc.lineno) from exc


def analyze(source: str) -> TemplateInterface:
    """Read a template's knobs off its own syntax tree."""
    env = build_environment()
    tree = parse(source, env)

    assigned = _assigned_names(tree)
    conditional = _conditional_names(tree)
    guarded = _defined_guarded_names(tree)
    ignore = assigned | STANDARD_VARIABLES | _BUILTIN_NAMES | set(env.globals)

    loaded = {node.name for node in tree.find_all(nodes.Name) if node.ctx == "load"}

    variables = [
        TemplateVariable(
            name=name,
            kind="boolean" if name in conditional else "value",
            checks_defined=name in guarded,
        )
        for name in sorted(loaded - ignore)
    ]

    macros = [
        TemplateMacro(name=node.name, args=[arg.name for arg in node.args])
        for node in tree.find_all(nodes.Macro)
    ]
    macros.sort(key=lambda m: m.name)

    return TemplateInterface(variables=variables, macros=macros)


def compile_with_neutralized(source: str, neutralize: list[str]) -> jinja2.Template:
    """Compile a template with the named macros stubbed out to identity.

    ``strip_thinking(content)`` becomes ``content``: the scratchpads stay in the
    history, which is out of distribution for the model and precisely the thing you
    might want to stress. The rewrite happens on the AST, so nothing depends on
    guessing where a macro's body ends in the source text.
    """
    env = build_environment()
    tree = parse(source, env)

    wanted = set(neutralize)
    if not wanted:
        return env.from_string(source)

    found: set[str] = set()
    for node in tree.find_all(nodes.Macro):
        if node.name not in wanted:
            continue
        found.add(node.name)
        if node.args:
            # Hand back the first argument untouched.
            node.body = [nodes.Output([nodes.Name(node.args[0].name, "load")])]
        else:
            node.body = [nodes.Output([nodes.Const("")])]

    missing = wanted - found
    if missing:
        raise TemplateError(f"this template has no macro named {', '.join(sorted(missing))}")

    try:
        code = env.compile(tree)
    except jinja2.TemplateError as exc:
        raise TemplateError(str(exc)) from exc
    return jinja2.Template.from_code(env, code, env.make_globals(None), None)

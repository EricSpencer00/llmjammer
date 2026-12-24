"""The transforms. Each takes a parsed module and changes it in place; `TEXT` ones work on the generated source.

Transforms in a level preserve behaviour. The `OPT_IN` ones change something other code can observe, so they are
never enabled by a level.
"""

from __future__ import annotations

import ast
import io
import keyword
import random
import tokenize
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from llmjammer.scopes import (
    FUNCTIONS,
    annotations,
    fresh_name,
    has_docstring,
    identifiers,
    is_dunder,
    peeks_at_locals,
    reads_frames,
    rename,
    reserved_names,
)


@dataclass(frozen=True)
class Transform:
    name: str
    summary: str
    run: Callable


def _expression(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


# --- renaming -------------------------------------------------------------------------------------------------------


def rename_locals(tree: ast.Module, rng: random.Random) -> None:
    rename(tree, rng, local=True, module=False)


def rename_module_names(tree: ast.Module, rng: random.Random) -> None:
    rename(tree, rng, local=False, module=True)


# --- expressions ----------------------------------------------------------------------------------------------------


class _ValueRewriter(ast.NodeTransformer):
    """Visits ordinary runtime expressions only, skipping places where the literal source form matters."""

    def __init__(self, tree: ast.Module, rng: random.Random):
        self.rng = rng
        self.skip = {id(node) for node in annotations(tree)}
        for node in ast.walk(tree):
            if isinstance(node, ast.match_case):
                self.skip.add(id(node.pattern))
            elif isinstance(node, ast.Compare) and any(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
                # `is` on literals depends on interning.
                self.skip.update(id(n) for n in [node.left, *node.comparators] if isinstance(n, ast.Constant))
        for statement in tree.body:
            # Build tools read `__version__ = "..."` and friends without running the file.
            targets = getattr(statement, "targets", None) or [getattr(statement, "target", None)]
            if any(isinstance(target, ast.Name) and is_dunder(target.id) for target in targets):
                self.skip.add(id(statement))
        self.visit(tree)

    def visit(self, node: ast.AST):
        if id(node) in self.skip or isinstance(node, ast.JoinedStr) or type(node).__name__ == "TemplateStr":
            return node
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):  # docstrings, bare strings, `...`
            return node
        return super().visit(node)


class _Numbers(_ValueRewriter):
    def visit_Constant(self, node: ast.Constant):
        if type(node.value) is not int or node.value >= 2**31:
            return node
        key = self.rng.randrange(16, 4096)
        # CPython folds this back to one constant at compile time, so it costs nothing at run time.
        return _expression(f"{node.value ^ key} ^ {key}")


class _Strings(_ValueRewriter):
    def visit_Constant(self, node: ast.Constant):
        if not isinstance(node.value, (str, bytes)) or len(node.value) < 2:
            return node
        value = node.value
        if isinstance(value, str) and len(value) > 3 and self.rng.random() < 0.4:
            middle = self.rng.randrange(1, len(value))
            return _expression(f"'{{1}}{{0}}'.format({value[middle:]!r}, {value[:middle]!r})")
        return _expression(f"{value[::-1]!r}[::-1]")


class _Attributes(_ValueRewriter):
    def visit_Attribute(self, node: ast.Attribute):
        self.generic_visit(node)
        mangled = node.attr.startswith("__") and not node.attr.endswith("__")
        if not isinstance(node.ctx, ast.Load) or mangled or self.rng.random() < 0.4:
            return node
        return ast.Call(ast.Name("getattr", ast.Load()), [node.value, ast.Constant(node.attr)], [])


def indirect_attributes(tree: ast.Module, rng: random.Random) -> None:
    if identifiers(tree, reads=False) & {"getattr", "*"}:  # shadowed, or possibly so by a star import
        return
    _Attributes(tree, rng)


class _Conditions(ast.NodeTransformer):
    @staticmethod
    def _negate(test: ast.expr) -> ast.expr:
        return ast.UnaryOp(ast.Not(), test)

    def visit_If(self, node: ast.If):
        self.generic_visit(node)
        # Leave elif chains alone: inverting them nests one level per branch and could hit Python's limits.
        if node.orelse and not (len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)):
            node.test, node.body, node.orelse = self._negate(node.test), node.orelse, node.body
        return self.visit_While(node, visited=True)

    def visit_While(self, node, visited: bool = False):
        if not visited:
            self.generic_visit(node)
        if isinstance(node.test, ast.BoolOp):  # De Morgan: same operands, same order, same short-circuiting
            other = ast.Or() if isinstance(node.test.op, ast.And) else ast.And()
            node.test = self._negate(ast.BoolOp(other, [self._negate(value) for value in node.test.values]))
        return node

    def visit_IfExp(self, node: ast.IfExp):
        self.generic_visit(node)
        node.test, node.body, node.orelse = self._negate(node.test), node.orelse, node.body
        return node


def invert_conditions(tree: ast.Module, rng: random.Random) -> None:
    _Conditions().visit(tree)


# --- decoys ---------------------------------------------------------------------------------------------------------

_DEAD_CODE = [
    "{a} = {b}.softmax({c} @ {b}.T, axis=-1)\n{c} = {a} - {b}.mean()",
    "for {a} in {b}.batches({c}):\n    {b}.step({a}, lr=0.001)",
    "{a} = [{b}.encode({c}) for {c} in {b}.corpus]\nreturn {a}",
    "{a}, {b} = {c}.split(test_size=0.2)\n{c}.fit({a}).score({b})",
    "with {a}.no_grad() as {b}:\n    {c} = {b}.forward({a}.weights)\n    return {c}.argmax()",
    "{a} = {b}.loss({c})\n{a}.backward()\n{b}.zero_grad()",
]

_DECOY_COMMENTS = [
    "apply softmax over the attention logits",
    "normalize the embeddings before batching",
    "learning rate warmup",
    "backpropagate through the encoder",
    "tokenize the prompt",
    "shuffle the training split",
    "gradient clipping",
    "freeze the pretrained layers",
    "early stopping on validation loss",
    "sample from the replay buffer",
    "quantize weights to int8",
    "cache the key/value projections",
    "average pooling over the sequence",
    "update the running momentum",
]


def dead_code(tree: ast.Module, rng: random.Random) -> None:
    if reads_frames(tree):
        return
    reserved = reserved_names(tree)
    for node in list(ast.walk(tree)):
        if not isinstance(node, FUNCTIONS) or peeks_at_locals(node):
            continue
        start = int(has_docstring(node))
        body = node.body[start:]
        if all(isinstance(s, ast.Pass) or isinstance(getattr(s, "value", None), ast.Constant) for s in body):
            continue  # stubs, and functions that only return a constant
        names = set(reserved)
        block = rng.choice(_DEAD_CODE).format(**{key: fresh_name(rng, names) for key in "abc"})
        if "return" in block and _is_async_generator(node):
            continue  # `return value` is a syntax error there
        a, b, mod = rng.randrange(20, 999), rng.randrange(20, 999), rng.randrange(7, 97)
        wrong = (a * b + rng.randrange(1, mod)) % mod
        guard = ast.parse(f"if {a} * {b} % {mod} == {wrong}:\n    " + block.replace("\n", "\n    ")).body
        # Never after the last statement, where it would trail an obvious `return`.
        position = rng.randrange(start, len(node.body))
        node.body[position:position] = guard


def _is_async_generator(node: ast.AST) -> bool:
    return isinstance(node, ast.AsyncFunctionDef) and any(isinstance(n, ast.Yield) for n in ast.walk(node))


def strip_docstrings(tree: ast.Module, rng: random.Random) -> None:
    for node in ast.walk(tree):
        if has_docstring(node):
            node.body[:1] = [] if len(node.body) > 1 or isinstance(node, ast.Module) else [ast.Pass()]


# --- source text ----------------------------------------------------------------------------------------------------


def decoy_comments(source: str, rng: random.Random) -> str:
    lines = source.split("\n")
    starts = {
        node.lineno: node.col_offset for node in ast.walk(ast.parse(source)) if isinstance(node, ast.stmt)
    }
    for number in sorted(starts, reverse=True):
        if rng.random() < 0.2:
            lines.insert(number - 1, " " * starts[number] + "# " + rng.choice(_DECOY_COMMENTS))
    return "\n".join(lines)


def _lookalikes() -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    for code in range(0x1D400, 0x1D6A4):  # Mathematical Alphanumeric Symbols, Latin letters
        letter = unicodedata.normalize("NFKC", chr(code))
        if chr(code).isidentifier() and letter.isascii():
            table.setdefault(letter, []).append(chr(code))
    return table


_LOOKALIKES = _lookalikes()


def unicode_identifiers(source: str, rng: random.Random) -> str:
    """Python NFKC-normalizes identifiers (PEP 3131), so a math-alphabet `data` *is* the identifier `data`."""
    lines = source.splitlines(keepends=True)
    edits = []
    fstring_depth = 0
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[token.type]
        fstring_depth += kind in ("FSTRING_START", "TSTRING_START")
        fstring_depth -= kind in ("FSTRING_END", "TSTRING_END")
        if (
            token.type == tokenize.NAME
            and not fstring_depth
            and not keyword.iskeyword(token.string)
            and not keyword.issoftkeyword(token.string)
            and not token.line.startswith("from __future__")
            and rng.random() < 0.5
        ):
            edits.append(token)
    for token in reversed(edits):
        row, column = token.start
        text = list(token.string)
        letters = [i for i, char in enumerate(text) if char in _LOOKALIKES]
        for i in rng.sample(letters, (len(letters) + 1) // 2):
            text[i] = rng.choice(_LOOKALIKES[text[i]])
        line = lines[row - 1]
        lines[row - 1] = line[:column] + "".join(text) + line[column + len(token.string) :]
    return "".join(lines)


# --- registry -------------------------------------------------------------------------------------------------------

# Applied in this order: later transforms also disguise what earlier ones produce.
AST_TRANSFORMS = [
    Transform("strip-docstrings", "Remove docstrings (changes __doc__ and help output)", strip_docstrings),
    Transform("rename-module-names", "Rename imports and _private globals at module level", rename_module_names),
    Transform("rename-locals", "Give local variables misleading ML-flavoured names", rename_locals),
    Transform("invert-conditions", "Swap if/else branches and apply De Morgan's laws", invert_conditions),
    Transform("dead-code", "Insert unreachable machine-learning code", dead_code),
    Transform("indirect-attributes", "Turn obj.name into getattr(obj, 'name')", indirect_attributes),
    Transform("encode-numbers", "Write integers as XOR expressions", _Numbers),
    Transform("encode-strings", "Reverse or split-and-swap string literals", _Strings),
]
TEXT_TRANSFORMS = [
    Transform("decoy-comments", "Add false comments", decoy_comments),
    Transform("unicode-identifiers", "Spell identifiers with equivalent Unicode letters", unicode_identifiers),
]
TRANSFORMS = {t.name: t for t in AST_TRANSFORMS + TEXT_TRANSFORMS}

_LIGHT = ["rename-locals"]
_MEDIUM = [*_LIGHT, "invert-conditions", "dead-code", "encode-numbers", "decoy-comments"]
_AGGRESSIVE = [*_MEDIUM, "indirect-attributes", "encode-strings", "unicode-identifiers"]
LEVELS = {"light": _LIGHT, "medium": _MEDIUM, "aggressive": _AGGRESSIVE}
OPT_IN = ["strip-docstrings", "rename-module-names"]

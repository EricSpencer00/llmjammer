"""Scope analysis and renaming.

Renames only names that nothing outside the file can observe. Everything reachable from elsewhere (functions, classes,
attributes, parameter names, module globals) keeps its name.
"""

from __future__ import annotations

import ast
import builtins
import keyword
import random
import re
from collections.abc import Callable, Iterator

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

# Calls that can look local variables up by name.
_PEEKING_NAMES = {"locals", "eval", "exec"}
_PEEKING_WITHOUT_ARGS = {"vars", "dir"}
# Things that let *another* function read our locals by name: give up on the whole file.
_FRAME_ATTRS = {"_getframe", "currentframe", "f_locals", "getargvalues", "getinnerframes", "getouterframes"}
_FRAME_MODULES = {"numexpr", "duckdb"}

_WORDS = (
    "accuracy attention backprop batch checkpoint corpus dataset decoder dropout embedding encoder epoch "
    "gradient kernel layer logits loss model momentum neuron numpy optimizer pandas policy pooling prompt "
    "regressor reward sampler scheduler sigmoid sklearn softmax tensor tensorflow tokenizer torch weights"
).split()


def is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def identifiers(tree: ast.AST, *, reads: bool = True) -> set[str]:
    """Every name bound (and read) anywhere in the tree. Attributes are excluded: they live in another namespace."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if reads or not isinstance(node.ctx, ast.Load):
                found.add(node.id)
        elif isinstance(node, ast.arg):
            found.add(node.arg)
        elif isinstance(node, ast.alias):
            found.update(((node.asname or node.name).split(".")[0], node.name.split(".")[0]))
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            found.update(node.names)
        elif isinstance(node, ast.MatchMapping):
            found.add(node.rest or "")
        elif isinstance(getattr(node, "name", None), str):  # defs, handlers, match captures, type parameters
            found.add(node.name)  # type: ignore[attr-defined]
    return found


def fresh_name(rng: random.Random, avoid: set[str]) -> str:
    """A plausible, misleading identifier that is not in `avoid`. The result is added to `avoid`."""
    size = 1
    while True:
        for _ in range(12):
            name = "_".join(rng.choice(_WORDS) for _ in range(size))
            if name not in avoid:
                avoid.add(name)
                return name
        size += 1


def reserved_names(tree: ast.AST) -> set[str]:
    return identifiers(tree) | set(dir(builtins)) | set(keyword.kwlist) | set(keyword.softkwlist)


def _is_peek(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _PEEKING_NAMES
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _PEEKING_WITHOUT_ARGS
        and not node.args
    )


def peeks_at_locals(tree: ast.AST) -> bool:
    return any(_is_peek(node) for node in ast.walk(tree))


def reads_frames(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _FRAME_ATTRS:
            return True
        if isinstance(node, ast.alias) and (node.name in _FRAME_ATTRS or node.name.split(".")[0] in _FRAME_MODULES):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in _FRAME_MODULES:
            return True
    return False


def annotations(tree: ast.AST) -> Iterator[ast.AST]:
    """Annotation-like subtrees. Their source text can be observable, so no transform touches them."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation:
            yield node.annotation
        elif isinstance(node, FUNCTIONS) and node.returns:
            yield node.returns
        yield from getattr(node, "type_params", ())
        if type(node).__name__ == "TypeAlias":
            yield node


def _names_to_keep(tree: ast.AST) -> set[str]:
    keep: set[str] = set()
    for annotation in annotations(tree):
        keep |= identifiers(annotation)
        for node in ast.walk(annotation):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                keep.update(re.findall(r"\w+", node.value))
    for node in ast.walk(tree):
        # pandas' df.query("x > @limit") reads the caller's locals.
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            keep.update(re.findall(r"@(\w+)", node.value))
    return keep


class Scope:
    def __init__(self, kind: str, parent: Scope | None, node: ast.AST):
        self.kind, self.parent, self.node = kind, parent, node
        self.bound: dict[str, set[str]] = {}
        self.globals: set[str] = set()
        self.nonlocals: set[str] = set()
        self.renames: dict[str, str] = {}
        self.peeks = False

    @property
    def outermost(self) -> Scope:
        """The outermost function-like scope containing this one."""
        result = scope = self
        while scope.parent:
            scope = scope.parent
            if scope.kind in ("function", "comprehension"):
                result = scope
        return result


class _Analyzer(ast.NodeVisitor):
    def __init__(self, tree: ast.Module):
        self.module = self.scope = Scope("module", None, tree)
        self.scopes = [self.module]
        self.refs: list[tuple[Scope, str, Callable[[str], None]]] = []
        for statement in tree.body:
            self.visit(statement)

    # -- helpers

    def _bind(self, name: str, kind: str, setter: Callable[[str], None] | None = None) -> None:
        self._bind_in(self.scope, name, kind)
        if setter:
            self.refs.append((self.scope, name, setter))

    def _bind_in(self, scope: Scope, name: str, kind: str) -> None:
        if name in scope.globals:
            scope = self.module
        elif name in scope.nonlocals:
            return  # the function that owns it has its own binding
        scope.bound.setdefault(name, set()).add(kind)

    def _all(self, nodes) -> None:
        for node in nodes:
            if node is not None:
                self.visit(node)

    def _enter(self, kind: str, node: ast.AST) -> Scope:
        previous = self.scope
        self.scope = Scope(kind, previous, node)
        self.scopes.append(self.scope)
        return previous

    @staticmethod
    def _set(node: ast.AST, field: str) -> Callable[[str], None]:
        return lambda new: setattr(node, field, new)

    # -- scopes

    def _function(self, node) -> None:
        args = node.args
        self._all(getattr(node, "decorator_list", ()))
        self._all(args.defaults + args.kw_defaults)
        previous = self._enter("function", node)
        kind = "lambda" if isinstance(node, ast.Lambda) else "param"
        for arg in all_args(args):
            self._bind(arg.arg, kind)
        self._all([node.body] if isinstance(node, ast.Lambda) else node.body)
        self.scope = previous

    def visit_FunctionDef(self, node) -> None:
        self._bind(node.name, "def")
        self._function(node)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = _function

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._bind(node.name, "def")
        self._all(node.decorator_list + node.bases + node.keywords)
        previous = self._enter("class", node)
        self._all(node.body)
        self.scope = previous

    def _comprehension(self, node) -> None:
        self.visit(node.generators[0].iter)  # evaluated in the enclosing scope
        previous = self._enter("comprehension", node)
        for index, generator in enumerate(node.generators):
            self.visit(generator.target)
            if index:
                self.visit(generator.iter)
            self._all(generator.ifs)
        self._all([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt])
        self.scope = previous

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension

    # -- names

    def _mark_peek(self, node: ast.AST) -> None:
        if _is_peek(node):
            scope: Scope | None = self.scope
            while scope:
                scope.peeks = True
                scope = scope.parent

    def visit_Call(self, node: ast.Call) -> None:
        self._mark_peek(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self._mark_peek(node)
        if not isinstance(node.ctx, ast.Load):
            self._bind_in(self.scope, node.id, "var")
        self.refs.append((self.scope, node.id, self._set(node, "id")))

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        target = self.scope
        while target.kind == "comprehension" and target.parent:
            target = target.parent
        self._bind_in(target, node.target.id, "var")
        self.refs.append((self.scope, node.target.id, self._set(node.target, "id")))

    def visit_Global(self, node: ast.Global) -> None:
        self._declare(node, self.scope.globals)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self._declare(node, self.scope.nonlocals)

    def _declare(self, node, names: set[str]) -> None:
        names.update(node.names)
        for index, name in enumerate(node.names):
            self.refs.append((self.scope, name, lambda new, i=index: node.names.__setitem__(i, new)))

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._bind(node.name, "var", self._set(node, "name"))
        self.generic_visit(node)

    def visit_MatchAs(self, node) -> None:
        if node.name:
            self._bind(node.name, "var", self._set(node, "name"))
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest:
            self._bind(node.rest, "var", self._set(node, "rest"))
        self.generic_visit(node)

    def visit_Import(self, node) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            # `import a.b` binds `a`, which no alias can reproduce.
            fixed = (not alias.asname and "." in alias.name) or getattr(node, "module", None) == "__future__"
            self._bind(bound, "fixed" if fixed else "import", None if fixed else self._set(alias, "asname"))

    visit_ImportFrom = visit_Import

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._all([node.target, node.value])

    def visit_TypeAlias(self, node) -> None:
        self._bind(node.name.id, "fixed")

    # -- resolution

    def resolve(self, scope: Scope, name: str) -> Scope | None:
        current: Scope | None = scope
        while current:
            if current.kind != "class" or current is scope:
                if name in current.globals:
                    return self.module
                if name in current.bound:
                    return current
            current = current.parent
        return None


def all_args(args: ast.arguments) -> list[ast.arg]:
    extra = [arg for arg in (args.vararg, args.kwarg) if arg]
    return args.posonlyargs + args.args + args.kwonlyargs + extra


def has_docstring(node: ast.AST) -> bool:
    body = getattr(node, "body", None)
    return (
        isinstance(node, (*FUNCTIONS, ast.ClassDef, ast.Module))
        and bool(body)
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )


def rename(tree: ast.Module, rng: random.Random, *, local: bool, module: bool) -> None:
    """Rename function locals and/or private module-level names, in place."""
    if reads_frames(tree):
        return
    info = _Analyzer(tree)
    keep = _names_to_keep(tree)
    avoid = reserved_names(tree)

    if module:
        _choose_module_names(tree, info, keep, avoid, rng)
    if local:
        used_by_tree: dict[Scope, set[str]] = {}
        for scope in info.scopes:
            if scope.kind in ("module", "class") or scope.peeks:
                continue
            used = used_by_tree.setdefault(scope.outermost, set(avoid))
            for name, kinds in scope.bound.items():
                if name in keep or name.startswith("__") or not kinds <= {"var", "import", "param"}:
                    continue
                if "param" in kinds and _is_super_argument(scope.node, name):
                    continue
                scope.renames[name] = fresh_name(rng, used)

    renamed_params: dict[Scope, set[str]] = {}
    for scope, name, setter in info.refs:
        owner = info.resolve(scope, name)
        if owner and name in owner.renames:
            setter(owner.renames[name])
            if "param" in owner.bound[name]:
                renamed_params.setdefault(owner, set()).add(name)

    # Callers may pass parameters by keyword, so signatures stay as they are and the body rebinds each parameter.
    for scope, names in renamed_params.items():
        ordered = [arg.arg for arg in all_args(scope.node.args) if arg.arg in names]  # type: ignore[attr-defined]
        rebind = [f"{scope.renames[name]} = {name}" for name in ordered]
        body = scope.node.body  # type: ignore[attr-defined]
        start = int(has_docstring(scope.node))
        # `del` keeps object lifetimes the same as before.
        body[start:start] = ast.parse("\n".join([*rebind, "del " + ", ".join(ordered)])).body


def _is_super_argument(function: ast.AST, name: str) -> bool:
    """Zero-argument super() reads the first parameter's slot directly, so that slot must stay filled."""
    args = function.args  # type: ignore[attr-defined]
    positional = args.posonlyargs + args.args
    return (
        bool(positional)
        and positional[0].arg == name
        and any(isinstance(node, ast.Name) and node.id == "super" for node in ast.walk(function))
    )


def _choose_module_names(tree: ast.Module, info: _Analyzer, keep: set[str], avoid: set[str], rng) -> None:
    names = identifiers(tree)
    if "*" in names or names & {"globals", "vars", "dir"} or info.module.peeks or peeks_at_locals(tree):
        return
    # A class body that assigns a name reads the *global* of that name until the assignment runs.
    in_classes = {name for scope in info.scopes if scope.kind == "class" for name in scope.bound}
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for name, kinds in info.module.bound.items():
        private = name.startswith("_") and not name.startswith("__")
        if (
            kinds <= {"var", "import"}
            and ("import" in kinds or private)
            and name != "_"
            and not is_dunder(name)
            and name not in keep | in_classes | strings
        ):
            info.module.renames[name] = fresh_name(rng, avoid)

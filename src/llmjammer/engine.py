"""Turn Python source into equivalent, harder-to-read Python source."""

from __future__ import annotations

import ast
import io
import random
import re
import tokenize
import warnings
from collections.abc import Iterable

from llmjammer.transforms import AST_TRANSFORMS, LEVELS, TEXT_TRANSFORMS, TRANSFORMS

MARKER = "# llmjammer: jammed"
_SCRIPT_METADATA = re.compile(r"^# /// \w+$\n(?:^#(?: .*)?$\n)+?^# ///$", re.MULTILINE)


class JamError(Exception):
    """The source could not be jammed. The input is left as it was."""


def resolve_transforms(level: str, enable: Iterable[str] = (), disable: Iterable[str] = ()) -> set[str]:
    if level not in LEVELS:
        raise JamError(f"unknown level {level!r} (choose from {', '.join(LEVELS)})")
    enable, disable = set(enable), set(disable)
    if unknown := (enable | disable) - set(TRANSFORMS):
        raise JamError(f"unknown transform: {', '.join(sorted(unknown))} (see `llmjammer transforms`)")
    return (set(LEVELS[level]) | enable) - disable


def is_jammed(source: bytes) -> bool:
    return MARKER.encode() in (line.strip() for line in source.split(b"\n", 3)[:3])


def decode(source: bytes) -> str:
    """Decode the way Python does (BOM, coding cookie, universal newlines)."""
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
        return io.TextIOWrapper(io.BytesIO(source), encoding).read()
    except (SyntaxError, UnicodeDecodeError, LookupError) as error:
        raise JamError(f"cannot decode: {error}") from error


def jam_source(source: str, transforms: Iterable[str], seed: str = "") -> str:
    """Jam one module. The same source, transforms, seed and Python version always give the same output."""
    transforms = set(transforms)
    rng = random.Random(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            compile(source, "<source>", "exec", dont_inherit=True)
            tree = ast.parse(source)
        except (SyntaxError, ValueError) as error:
            raise JamError(f"not valid Python: {error}") from error
        try:
            for transform in AST_TRANSFORMS:
                if transform.name in transforms:
                    transform.run(tree, rng)
            ast.fix_missing_locations(tree)
            result = ast.unparse(tree) + "\n"
            expected = ast.dump(tree)
            _check(result, expected, "code generation")
            for transform in TEXT_TRANSFORMS:
                if transform.name in transforms:
                    result = transform.run(result, rng)
                    _check(result, expected, transform.name)
            result = _header(source) + result
            compile(result, "<jammed>", "exec", dont_inherit=True)
        except (SyntaxError, ValueError, RecursionError, tokenize.TokenError) as error:
            raise JamError(f"could not generate equivalent code: {error}") from error
    return result


def _check(source: str, expected: str, step: str) -> None:
    if ast.dump(ast.parse(source)) != expected:
        raise JamError(f"{step} did not round-trip")


def _header(source: str) -> str:
    """The marker, plus the comments that are functional: the shebang and inline script metadata (PEP 723)."""
    shebang = [source.split("\n", 1)[0]] if source.startswith("#!") else []
    return "\n".join([*shebang, MARKER, *_SCRIPT_METADATA.findall(source)]) + "\n"

"""The core promise: run the original and the jammed program, and compare everything they print."""

import ast
import functools
import subprocess
import sys
from pathlib import Path

import pytest

from llmjammer.engine import MARKER, JamError, decode, jam_source, resolve_transforms
from llmjammer.transforms import LEVELS, OPT_IN, TRANSFORMS

CORPUS = sorted((Path(__file__).parent / "corpus").glob("*.py"))
SAFE = [name for name in TRANSFORMS if name not in OPT_IN]


def run(path):
    result = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    return result.stdout


@functools.cache
def expected_output(path):
    return run(path)


@pytest.mark.parametrize("path", CORPUS, ids=lambda p: p.stem)
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("seed", range(4))
def test_levels_preserve_behaviour(path, level, seed, tmp_path):
    jammed = tmp_path / path.name
    jammed.write_text(jam_source(path.read_text("utf-8"), LEVELS[level], str(seed)), "utf-8")
    assert run(jammed) == expected_output(path)


@pytest.mark.parametrize("path", CORPUS, ids=lambda p: p.stem)
@pytest.mark.parametrize("name", [*SAFE, "rename-module-names"])
def test_each_transform_alone(path, name, tmp_path):
    (tmp_path / path.name).write_text(jam_source(path.read_text("utf-8"), [name]), "utf-8")
    assert run(tmp_path / path.name) == expected_output(path)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_each_transform_does_something(name):
    sources = [path.read_text("utf-8") for path in CORPUS]
    assert any(jam_source(source, [name]) != jam_source(source, []) for source in sources)


def test_jamming_twice_still_works(tmp_path):
    path = CORPUS[0]
    source = path.read_text("utf-8")
    for seed in "ab":
        source = jam_source(source, SAFE, seed)
    (tmp_path / path.name).write_text(source, "utf-8")
    assert run(tmp_path / path.name) == expected_output(path)


def jam(source, *names, seed=""):
    return jam_source(source, names, seed)


def names_in(source):
    return {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}


def test_output_is_deterministic():
    source = CORPUS[0].read_text("utf-8")
    assert jam_source(source, SAFE, "s") == jam_source(source, SAFE, "s")
    assert jam_source(source, SAFE, "s") != jam_source(source, SAFE, "t")


def test_locals_are_renamed_but_the_interface_is_not():
    source = "def area(width, height=2):\n    result = width * height\n    return result\n"
    jammed = jam(source, "rename-locals")
    assert "result" not in jammed
    assert "def area(width, height=2):" in jammed


def test_comments_are_dropped_but_functional_ones_survive():
    source = "#!/usr/bin/env python\n# secret plan\n# /// script\n# dependencies = ['x']\n# ///\nx = 1  # why\n"
    assert jam(source) == f"#!/usr/bin/env python\n{MARKER}\n# /// script\n# dependencies = ['x']\n# ///\nx = 1\n"


@pytest.mark.parametrize(
    "body",
    [
        "    secret = 1\n    return locals()",
        "    secret = 1\n    return eval('secret')",
        "    secret = 1\n    return vars()",
        "    secret = 1\n    def inner():\n        return secret, eval('secret')\n    return inner",
        "    secret = 1\n    return df.query('a > @secret')",
        "    secret = 1\n    return sys._getframe().f_locals",
        "    secret = int\n    def inner(a: secret): pass\n    return inner",
        "    secret = int\n    def inner(a: 'list[secret]'): pass\n    return inner",
    ],
)
def test_names_visible_to_introspection_are_kept(body):
    assert "secret" in names_in(jam(f"import sys\ndef f(df):\n{body}\n", "rename-locals"))


def test_encoded_literals_do_not_survive_as_text():
    assert "password" not in jam("x = 'the password is here'\n", *LEVELS["aggressive"])


def test_statically_read_metadata_is_untouched():
    assert "__version__ = '1.2.3'" in jam("__version__ = '1.2.3'\n__all__ = ['abc']\n", "encode-strings")


def test_shadowed_getattr_is_respected():
    source = "def getattr(*a):\n    return 1\nx = [].append\ny = getattr\n"
    assert ast.dump(ast.parse(jam(source, "indirect-attributes"))) == ast.dump(ast.parse(source))


def test_long_elif_chains_do_not_nest():
    chain = "def f(x):\n    if x == 0:\n        return 0\n"
    chain += "".join(f"    elif x == {i}:\n        return {i}\n" for i in range(1, 200))
    scope = {}
    exec(jam(chain + "    else:\n        return -1\n", *SAFE), scope)
    assert [scope["f"](i) for i in (0, 150, 999)] == [0, 150, -1]


def test_async_generator_accepts_dead_code():
    source = "async def f():\n    x = 1\n    yield x\n"
    for seed in range(20):
        jam(source, "dead-code", seed=str(seed))


def test_opt_in_transforms():
    assert "secret" not in jam('def f():\n    """secret"""\n', "strip-docstrings")
    source = "import json\n_limit = 3\ndef f():\n    return json.dumps(_limit)\n"
    jammed = jam(source, "rename-module-names")
    assert not {"json", "_limit"} & names_in(jammed)
    scope = {}
    exec(jammed, scope)
    assert scope["f"]() == "3"


def test_bad_input_is_an_error():
    for source in ("def f(:\n", "return 1\n", "x = '\0'\n"):
        with pytest.raises(JamError):
            jam(source)
    with pytest.raises(JamError):
        decode(b"\xff\xfe\x00")
    with pytest.raises(JamError, match="unknown transform"):
        resolve_transforms("light", ["nope"])


def test_other_encodings():
    assert decode("# coding: latin-1\nx = 'é'\r\n".encode("latin-1")) == "# coding: latin-1\nx = 'é'\n"
    assert decode("\ufeffx = 1\n".encode()) == "x = 1\n"

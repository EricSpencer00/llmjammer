"""Files, vault, CLI, verification and git integration."""

import json
import os
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from llmjammer import Config, JamError, Project
from llmjammer.cli import app
from llmjammer.engine import MARKER

SOURCE = b"# a comment\r\ndef double(value):\r\n    result = value * 2   # odd   spacing\r\n    return result\r\n"
TEST = "from calc import double\n\ndef test_double():\n    assert double(value=4) == 8\n"
PYTEST = f'"{sys.executable}" -m pytest -q -p no:cacheprovider'


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / ".jamconfig").write_text("{}")
    (tmp_path / "calc.py").write_bytes(SOURCE)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_calc.py").write_text(TEST)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def cli(*args, code=0):
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == code, result.output
    return result.output


def test_round_trip_is_byte_exact(project):
    assert "jammed 1 file(s), 1 excluded" in cli("jam")
    jammed = (project / "calc.py").read_bytes()
    assert MARKER.encode() in jammed and b"result" not in jammed
    assert (project / "tests" / "test_calc.py").read_text() == TEST
    assert "already jammed" in cli("jam")
    assert (project / "calc.py").read_bytes() == jammed
    cli("unjam")
    assert (project / "calc.py").read_bytes() == SOURCE


def test_unjam_refuses_to_guess(project):
    cli("jam")
    with open("calc.py", "a") as f:
        f.write("extra = 1\n")
    edited = (project / "calc.py").read_bytes()
    assert "no original in the vault" in cli("unjam", code=1)
    assert (project / "calc.py").read_bytes() == edited


def test_jam_is_all_or_nothing(project):
    (project / "broken.py").write_text("def f(:\n")
    assert "nothing was written" in cli("jam", code=1)
    assert (project / "calc.py").read_bytes() == SOURCE


def test_output_and_stdout_leave_the_source_alone(project):
    cli("jam", "calc.py", "-o", "out")
    jammed = (project / "out" / "calc.py").read_text()
    assert cli("jam", "calc.py", "--stdout") == jammed
    assert (project / "calc.py").read_bytes() == SOURCE
    assert not (project / ".llmjammer").exists()


@pytest.mark.parametrize(
    "path, excluded",
    [
        ("tests/test_a.py", True),
        ("pkg/tests/a.py", True),
        ("mytests/a.py", False),
        ("tests.py", False),
        ("setup.py", True),
        ("pkg/gen_a.py", True),
        ("pkg/one/a.py", True),
        ("other/pkg/a.py", False),
    ],
)
def test_exclusion_patterns(tmp_path, path, excluded):
    config = Config(exclude=["tests/", "setup.py", "gen_*.py", "pkg/one/*"])
    assert Project(tmp_path, config).is_excluded(path) is excluded


def test_virtualenvs_and_hidden_directories_are_skipped(project):
    for name in (".hidden", "node_modules", "custom-env"):
        (project / name).mkdir()
        (project / name / "a.py").write_text("x = 1\n")
    (project / "custom-env" / "pyvenv.cfg").touch()
    assert "jammed 1 file(s)" in cli("jam")


def test_config(tmp_path):
    path = tmp_path / ".jamconfig"
    old = {"exclude": [], "obfuscation_level": "light", "preserve_docstrings": False, "encryption_key": ""}
    path.write_text(json.dumps(old))
    assert Config.load(path) == Config(level="light", exclude=[])
    for bad in ("{", "[]", '{"levle": "light"}', '{"exclude": "tests/"}'):
        path.write_text(bad)
        with pytest.raises(JamError):
            Config.load(path)


def test_flags_override_config(project):
    (project / ".jamconfig").write_text('{"level": "light", "disable": ["dead-code"]}')
    assert " ^ " in cli("jam", "calc.py", "--stdout", "--enable", "encode-numbers")
    assert "unknown level" in cli("jam", "--level", "extreme", code=1)


def test_init_does_not_overwrite(project):
    assert "already exists" in cli("init", code=1)
    cli("init", "--force")
    assert Config.load(project / ".jamconfig") == Config()


# --- verify


def test_verify_accepts_equivalent_code(project):
    assert "Same tests pass" in cli("verify", "--test", PYTEST, "--level", "aggressive")
    assert (project / "calc.py").read_bytes() == SOURCE


def test_verify_catches_broken_code_and_blocks_jam(project):
    (project / "calc.py").write_text("import math as _math\n\ndef double(value):\n    return value * 2\n")
    (project / "tests" / "test_calc.py").write_text("import calc\n\ndef test_it():\n    assert calc._math\n")
    before = (project / "calc.py").read_bytes()
    output = cli("jam", "--enable", "rename-module-names", "--test", PYTEST, code=1)
    assert "fail on the jammed code" in output
    assert (project / "calc.py").read_bytes() == before


def test_verify_needs_a_passing_baseline(project):
    failing = f'"{sys.executable}" -c "raise SystemExit(1)"'
    assert "fail on the original code" in cli("verify", "--test", failing, code=1)


def test_verify_rejects_tests_that_never_run_the_code(project):
    assert "never run any" in cli("verify", "--test", f'"{sys.executable}" -c "pass"', code=1)


def test_verify_accepts_a_script(project):
    assert "Same tests pass" in cli("verify", "calc.py", "--test", f'"{sys.executable}" calc.py')


def test_verify_reports_files_the_tests_skip(project):
    (project / "unused.py").write_text("x = 1\n")
    assert "not checked: unused.py" in cli("verify", "--test", PYTEST)


# --- git


@pytest.fixture
def repo(project):
    env = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    for role in ("AUTHOR", "COMMITTER"):
        env |= {f"GIT_{role}_NAME": "t", f"GIT_{role}_EMAIL": "t@example.com"}

    def git(*args, cwd=project, ok=True):
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, env=os.environ | env)
        assert (result.returncode == 0) is ok, result.stderr.decode()
        return result.stdout

    git("init", "-q", "-b", "main")
    return git


def test_git_filter_commits_jammed_code_and_keeps_a_readable_tree(project, repo, tmp_path_factory):
    cli("git", "install")
    cli("git", "install")
    assert (project / ".gitattributes").read_text() == "*.py filter=llmjammer\n"
    repo("add", ".")
    repo("commit", "-qm", "one")

    committed = repo("show", "HEAD:calc.py")
    assert MARKER.encode() in committed and b"result" not in committed
    assert repo("show", "HEAD:tests/test_calc.py").decode() == TEST
    assert ".llmjammer" not in repo("ls-files").decode()
    assert (project / "calc.py").read_bytes() == SOURCE
    (project / "calc.py").touch()
    assert repo("status", "--porcelain") == b""

    # Checking out an old version restores the readable original.
    (project / "calc.py").write_text("def double(value):\n    return value + value\n")
    repo("commit", "-qam", "two")
    repo("checkout", "-q", "HEAD~1")
    assert (project / "calc.py").read_bytes() == SOURCE
    repo("checkout", "-q", "main")

    # Someone without the vault gets working, jammed code and a clean status.
    clone = tmp_path_factory.mktemp("clone") / "repo"
    repo("clone", "-q", str(project), str(clone))
    assert MARKER in (clone / "calc.py").read_text()
    subprocess.run([sys.executable, "-c", "import calc; assert calc.double(value=4) == 8"], cwd=clone, check=True)


def test_git_refuses_to_commit_what_cannot_be_jammed(project, repo):
    cli("git", "install")
    (project / "broken.py").write_text("def readable_secret(:\n")
    repo("add", "broken.py", ok=False)
    assert repo("ls-files") == b""


def test_git_uninstall(project, repo):
    cli("git", "install")
    cli("git", "uninstall")
    assert (project / ".gitattributes").read_text() == ""
    repo("add", "calc.py")
    assert repo("show", ":calc.py") == SOURCE


def test_git_install_refuses_alongside_old_hooks(project, repo):
    hook = project / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\n# LLMJammer pre-commit hook\n")
    assert "0.0.x" in cli("git", "install", code=1)
    assert hook.exists()

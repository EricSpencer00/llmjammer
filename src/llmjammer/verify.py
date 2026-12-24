"""Run a project's own tests against the original and the jammed code."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from llmjammer.engine import JamError
from llmjammer.project import VAULT_DIR, Project, is_virtualenv

_PATTERNS = shutil.ignore_patterns(".git", ".tox", ".nox", ".*_cache", "__pycache__", "node_modules", VAULT_DIR)


def _not_copied(directory: str, names: list[str]) -> set[str]:
    return _PATTERNS(directory, names) | {name for name in names if is_virtualenv(Path(directory, name))}


@dataclass
class Verdict:
    ok: bool
    message: str
    output: str = ""
    not_imported: list[str] = field(default_factory=list)


def _run(command: str, copy: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    # Import from the copy even when the project is also installed in editable mode.
    paths = [str(copy), str(copy / "src"), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
    # Bytecode files are the evidence of which modules the tests imported.
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.pop("PYTHONPYCACHEPREFIX", None)
    return subprocess.run(
        command, shell=True, cwd=copy, env=env, text=True, errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )  # fmt: skip


def _imported(path: Path) -> bool:
    return any((path.parent / "__pycache__").glob(f"{path.stem}.*.pyc"))


def verify(project: Project, targets: Iterable[Path], command: str) -> Verdict:
    """Both runs happen in temporary copies; the project itself is not modified."""
    planned, report = project.plan(targets)
    if report.failed:
        path, reason = report.failed[0]
        raise JamError(f"{path}: {reason}")
    if not planned:
        return Verdict(False, "Nothing to jam, so nothing to verify.")
    jammed = {project.relative(path): contents for path, (_, contents) in planned.items()}

    with tempfile.TemporaryDirectory(prefix="llmjammer-") as directory:

        def run(name: str, replacements: dict[str, bytes]) -> tuple[Path, subprocess.CompletedProcess[str]]:
            copy = Path(directory).resolve() / name
            shutil.copytree(project.root, copy, ignore=_not_copied, symlinks=True)
            for relative, contents in replacements.items():
                (copy / relative).write_bytes(contents)
            return copy, _run(command, copy)

        _, before = run("original", {})
        if before.returncode:
            return Verdict(False, "The tests fail on the original code, so they can't verify anything.", before.stdout)
        copy, after = run("jammed", jammed)
        if after.returncode:
            return Verdict(False, "The tests pass on the original code but fail on the jammed code.", after.stdout)

        not_imported = [relative for relative in jammed if not _imported(copy / relative)]
        if len(not_imported) == len(jammed):
            # Scripts leave no bytecode behind. If breaking every file changes nothing, the tests never ran them.
            broken = b"raise SystemExit('llmjammer: deliberately broken')\n"
            _, control = run("broken", dict.fromkeys(jammed, broken))
            if control.returncode == 0:
                return Verdict(False, "The tests pass, but they never run any of the jammed files.", after.stdout)
            if len(jammed) == 1:
                not_imported = []  # it runs as a script
    return Verdict(True, f"Same tests pass on the original and the jammed code ({len(jammed)} file(s)).",
                   after.stdout, not_imported)  # fmt: skip

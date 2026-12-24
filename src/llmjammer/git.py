"""Git integration through a clean/smudge filter: readable working tree, jammed commits."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from llmjammer.engine import JamError, is_jammed
from llmjammer.project import Project

ATTRIBUTE = "*.py filter=llmjammer"


def _git(root: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if check and result.returncode:
        raise JamError(result.stderr.strip() or f"git {args[0]} failed")
    return result.stdout.strip()


def _command() -> str:
    executable = shutil.which("llmjammer", path=str(Path(sys.executable).parent)) or shutil.which("llmjammer")
    if not executable:
        raise JamError("cannot find the llmjammer executable")
    return shlex.quote(Path(executable).as_posix())


def _attributes(root: Path) -> tuple[Path, list[str]]:
    path = root / ".gitattributes"
    return path, path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def old_hooks(root: Path) -> list[Path]:
    """Hooks written by llmjammer 0.0.x, which rewrite the working tree and would fight with the filter."""
    hooks = root / _git(root, "rev-parse", "--git-path", "hooks")
    names = ("pre-commit", "pre-push", "post-checkout", "post-merge", "post-rewrite")
    return [
        hooks / name
        for name in names
        if (hooks / name).is_file() and "# LLMJammer" in (hooks / name).read_text(errors="replace")
    ]


def install(root: Path) -> None:
    if hooks := old_hooks(root):
        listing = "\n  ".join(map(str, hooks))
        raise JamError(f"hooks from llmjammer 0.0.x are still installed; review and remove them first:\n  {listing}")
    command = _command()
    _git(root, "config", "--local", "filter.llmjammer.clean", f"{command} filter clean %f")
    _git(root, "config", "--local", "filter.llmjammer.smudge", f"{command} filter smudge %f")
    # Without this, git would commit the readable file whenever jamming fails.
    _git(root, "config", "--local", "filter.llmjammer.required", "true")
    path, lines = _attributes(root)
    if ATTRIBUTE not in lines:
        path.write_text("\n".join([*lines, ATTRIBUTE]) + "\n", encoding="utf-8")


def uninstall(root: Path) -> None:
    _git(root, "config", "--local", "--remove-section", "filter.llmjammer", check=False)
    path, lines = _attributes(root)
    if ATTRIBUTE in lines:
        lines.remove(ATTRIBUTE)
        path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def clean(project: Project, relative: str, contents: bytes) -> bytes:
    """Working tree -> repository."""
    if project.is_excluded(relative):
        return contents
    jammed = project.jam_bytes(contents, relative)
    if jammed != contents:
        project.vault.store(jammed, contents)
    return jammed


def smudge(project: Project, contents: bytes) -> bytes:
    """Repository -> working tree. Without the original (say, in someone else's clone) the file stays jammed."""
    return (project.vault.find(contents) if is_jammed(contents) else None) or contents

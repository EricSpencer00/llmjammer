"""Configuration, file selection, and the vault that makes jamming reversible."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

from llmjammer.engine import JamError, decode, is_jammed, jam_source, resolve_transforms

CONFIG_FILE = ".jamconfig"
VAULT_DIR = ".llmjammer"
DEFAULT_EXCLUDE = ["tests/", "docs/", "setup.py"]
SKIPPED_DIRS = {"__pycache__", "node_modules", "site-packages", "build", "dist"}
_LEGACY_KEYS = {"preserve_docstrings", "use_encryption", "encryption_key"}


@dataclass
class Config:
    level: str = "medium"
    enable: list[str] = field(default_factory=list)
    disable: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE))
    seed: str = ""

    @classmethod
    def load(cls, path: Path) -> Config:
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise JamError(f"{path} is not valid JSON: {error}") from error
        if not isinstance(data, dict):
            raise JamError(f"{path} must contain a JSON object")
        data = {key: value for key, value in data.items() if key not in _LEGACY_KEYS}
        if "obfuscation_level" in data:  # the 0.0.x spelling
            data.setdefault("level", data.pop("obfuscation_level"))
        for key, value in data.items():
            if key not in cls.__dataclass_fields__:
                raise JamError(f"{path}: unknown setting {key!r}")
            is_list = key in ("enable", "disable", "exclude")
            values = value if is_list and isinstance(value, list) else [value]
            valid = isinstance(value, list) == is_list and all(isinstance(v, str) for v in values)
            if not valid:
                raise JamError(f"{path}: {key!r} must be a {'list of strings' if is_list else 'string'}")
        return cls(**data)

    def dump(self) -> str:
        return json.dumps(self.__dict__, indent=2) + "\n"


def is_virtualenv(directory: Path) -> bool:
    return (directory / "pyvenv.cfg").exists()


def find_root(path: Path) -> Path:
    """The nearest directory at or above `path` that looks like a project, else the directory itself."""
    start = path.resolve()
    start = start if start.is_dir() else start.parent
    for directory in (start, *start.parents):
        if any((directory / name).exists() for name in (CONFIG_FILE, VAULT_DIR, ".git")):
            return directory
    return start


class Vault:
    """Original files, keyed by the hash of their jammed form. Local only: it ignores itself in git."""

    def __init__(self, root: Path):
        self.path = root / VAULT_DIR / "vault"

    @staticmethod
    def _key(jammed: bytes) -> str:
        return hashlib.sha256(jammed.replace(b"\r\n", b"\n")).hexdigest()

    def store(self, jammed: bytes, original: bytes) -> None:
        entry = self.path / self._key(jammed)
        if entry.exists() and entry.read_bytes() == original:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path.parent / ".gitignore").write_text("*\n", encoding="utf-8")
        temporary = entry.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_bytes(original)
        temporary.replace(entry)

    def find(self, jammed: bytes) -> bytes | None:
        entry = self.path / self._key(jammed)
        return entry.read_bytes() if entry.exists() else None


@dataclass
class Report:
    changed: list[Path] = field(default_factory=list)
    skipped: list[tuple[Path, str]] = field(default_factory=list)
    failed: list[tuple[Path, str]] = field(default_factory=list)


class Project:
    def __init__(self, root: Path | str = ".", config: Config | None = None):
        self.root = Path(root).resolve()
        self.config = config or Config.load(self.root / CONFIG_FILE)
        self.vault = Vault(self.root)

    # -- file selection

    def relative(self, path: Path) -> str:
        try:
            # Resolve the directory only, so a symlinked file is named by where the link is.
            return (path.parent.resolve() / path.name).relative_to(self.root).as_posix()
        except ValueError:
            raise JamError(f"{path} is outside the project at {self.root}") from None

    def is_excluded(self, relative: str) -> bool:
        parts = relative.split("/")
        for pattern in self.config.exclude:
            if pattern.endswith("/"):
                directory = pattern.strip("/")
                if f"/{directory}/" in "/" + "/".join(parts[:-1]) + "/":
                    return True
            elif fnmatch(relative, pattern) or fnmatch(parts[-1], pattern):
                return True
        return False

    def files(self, targets: Iterable[Path], report: Report) -> list[Path]:
        found: dict[Path, None] = {}
        for target in targets:
            if target.is_dir():
                for directory, subdirectories, names in os.walk(target):
                    subdirectories[:] = sorted(
                        name
                        for name in subdirectories
                        if name not in SKIPPED_DIRS
                        and not name.startswith(".")
                        and not is_virtualenv(Path(directory) / name)
                    )
                    found.update((Path(directory) / name, None) for name in sorted(names) if name.endswith(".py"))
            elif target.is_file():
                found[target] = None
            else:
                report.failed.append((target, "no such file or directory"))
        selected = []
        for path in found:
            if path.is_symlink():
                report.skipped.append((path, "symlink"))
            elif self.is_excluded(self.relative(path)):
                report.skipped.append((path, "excluded"))
            else:
                selected.append(path)
        return selected

    # -- operations

    def jam_bytes(self, original: bytes, relative: str) -> bytes:
        """Jam one file's contents. Already-jammed and blank input comes back unchanged."""
        if is_jammed(original) or not original.strip():
            return original
        transforms = resolve_transforms(self.config.level, self.config.enable, self.config.disable)
        # Seeding by path, not content, keeps the output deterministic, which git filters depend on.
        return jam_source(decode(original), transforms, f"{self.config.seed}:{relative}").encode("utf-8")

    def plan(self, targets: Iterable[Path]) -> tuple[dict[Path, tuple[bytes, bytes]], Report]:
        """Compute {path: (original, jammed)} without writing anything."""
        report = Report()
        planned = {}
        for path in self.files(targets, report):
            original = path.read_bytes()
            try:
                jammed = self.jam_bytes(original, self.relative(path))
            except JamError as error:
                report.failed.append((path, str(error)))
                continue
            if jammed == original:
                report.skipped.append((path, "already jammed" if original.strip() else "empty"))
            else:
                planned[path] = (original, jammed)
        return planned, report

    def jam(self, targets: Iterable[Path], output: Path | None = None) -> Report:
        """Jam in place, or into `output`. If any file fails, nothing is written."""
        planned, report = self.plan(targets)
        if report.failed:
            return report
        for path, (original, jammed) in planned.items():
            if output is None:
                self.vault.store(jammed, original)  # always before the original is overwritten
                path.write_bytes(jammed)
            else:
                destination = output / self.relative(path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(jammed)
            report.changed.append(path)
        return report

    def unjam(self, targets: Iterable[Path]) -> Report:
        """Restore originals, byte for byte, from the vault."""
        report = Report()
        for path in self.files(targets, report):
            jammed = path.read_bytes()
            if not is_jammed(jammed):
                report.skipped.append((path, "not jammed"))
            elif (original := self.vault.find(jammed)) is None:
                report.failed.append((path, "no original in the vault (edited since jamming, or jammed elsewhere)"))
            else:
                path.write_bytes(original)
                report.changed.append(path)
        return report

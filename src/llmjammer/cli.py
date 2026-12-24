"""Command line interface."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer

from llmjammer import __version__, git
from llmjammer.engine import JamError, resolve_transforms
from llmjammer.project import CONFIG_FILE, Config, Project, Report, find_root
from llmjammer.transforms import LEVELS, TRANSFORMS
from llmjammer.verify import verify as run_verification

app = typer.Typer(
    help="Obfuscate Python without changing what it does.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
git_app = typer.Typer(help="Commit jammed code while keeping a readable working tree.", no_args_is_help=True)
filter_app = typer.Typer()
app.add_typer(git_app, name="git")
app.add_typer(filter_app, name="filter", hidden=True)

Paths = Annotated[Optional[list[Path]], typer.Argument(help="Files or directories. Default: current directory.")]
ConfigFile = Annotated[Optional[Path], typer.Option("--config", "-c", help="Config file. Default: .jamconfig.")]
Level = Annotated[Optional[str], typer.Option("--level", "-l", help=f"One of: {', '.join(LEVELS)}.")]
Enable = Annotated[Optional[list[str]], typer.Option("--enable", help="Add a transform. Repeatable.")]
Disable = Annotated[Optional[list[str]], typer.Option("--disable", help="Remove a transform. Repeatable.")]


def _fail(message: str) -> typer.Exit:
    typer.secho(f"error: {message}", fg="red", err=True)
    return typer.Exit(1)


def _project(paths: list[Path], config_file=None, level=None, enable=None, disable=None) -> Project:
    root = find_root(paths[0])
    if config_file and not config_file.exists():
        raise JamError(f"{config_file} does not exist")
    config = Config.load(config_file or root / CONFIG_FILE)
    config.level = level or config.level
    # A flag wins over the opposite setting in the config file.
    config.disable = [name for name in config.disable if name not in (enable or [])] + (disable or [])
    config.enable = config.enable + (enable or [])
    resolve_transforms(config.level, config.enable, config.disable)
    return Project(root, config)


def _finish(report: Report, verb: str) -> None:
    for path, reason in report.skipped:
        if reason != "excluded":
            typer.echo(f"skipped {path}: {reason}")
    for path, reason in report.failed:
        typer.secho(f"failed  {path}: {reason}", fg="red", err=True)
    excluded = sum(reason == "excluded" for _, reason in report.skipped)
    typer.echo(f"{verb} {len(report.changed)} file(s)" + (f", {excluded} excluded" if excluded else ""))
    if report.failed:
        raise typer.Exit(1)


@app.callback(invoke_without_command=True)
def main(version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def jam(
    paths: Paths = None,
    level: Level = None,
    enable: Enable = None,
    disable: Disable = None,
    output: Annotated[Optional[Path], typer.Option("--output", "-o", help="Write jammed files here instead.")] = None,
    stdout: Annotated[bool, typer.Option("--stdout", help="Print the result; write nothing.")] = False,
    test: Annotated[Optional[str], typer.Option("--test", help="Only write if this command passes on a copy.")] = None,
    config: ConfigFile = None,
) -> None:
    """Obfuscate files. Originals go to .llmjammer/ so `unjam` can restore them."""
    targets = paths or [Path(".")]
    try:
        project = _project(targets, config, level, enable, disable)
        if test:
            _verify(project, targets, test)
        if stdout:
            planned, report = project.plan(targets)
            for _, jammed in planned.values():
                typer.echo(jammed.decode("utf-8"), nl=False)
            if report.failed:
                path, reason = report.failed[0]
                raise JamError(f"{path}: {reason}")
            return
        report = project.jam(targets, output)
    except (JamError, OSError) as error:
        raise _fail(str(error)) from error
    if report.failed:
        typer.secho("nothing was written:", fg="red", err=True)
    _finish(report, "jammed")


@app.command()
def unjam(paths: Paths = None) -> None:
    """Restore the exact original files from .llmjammer/."""
    targets = paths or [Path(".")]
    try:
        report = _project(targets).unjam(targets)
    except (JamError, OSError) as error:
        raise _fail(str(error)) from error
    _finish(report, "restored")


@app.command()
def verify(
    test: Annotated[str, typer.Option("--test", "-t", help="Test command, run from the project root.")],
    paths: Paths = None,
    level: Level = None,
    enable: Enable = None,
    disable: Disable = None,
    config: ConfigFile = None,
) -> None:
    """Run your tests on the original and the jammed code, in temporary copies."""
    targets = paths or [Path(".")]
    try:
        _verify(_project(targets, config, level, enable, disable), targets, test)
    except (JamError, OSError) as error:
        raise _fail(str(error)) from error


def _verify(project: Project, targets: list[Path], command: str) -> None:
    verdict = run_verification(project, targets, command)
    if not verdict.ok:
        typer.echo(verdict.output, err=True)
        raise _fail(verdict.message)
    typer.secho(verdict.message, fg="green")
    if verdict.not_imported:
        typer.secho("not imported by the tests, so not checked: " + ", ".join(verdict.not_imported), fg="yellow")


@app.command()
def transforms() -> None:
    """List the transforms and which level turns each one on."""
    for name, transform in TRANSFORMS.items():
        level = next((level for level, names in LEVELS.items() if name in names), "opt-in")
        typer.echo(f"{name:<21}{level:<12}{transform.summary}")


@app.command()
def init(force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False) -> None:
    """Write a default .jamconfig."""
    path = Path(CONFIG_FILE)
    if path.exists() and not force:
        raise _fail(f"{path} already exists (use --force to overwrite)")
    path.write_text(Config().dump(), encoding="utf-8")
    typer.echo(f"wrote {path}")


@git_app.command("install")
def git_install() -> None:
    """Set up the git filter in this repository."""
    try:
        root = Path(git._git(Path("."), "rev-parse", "--show-toplevel"))
        git.install(root)
    except JamError as error:
        raise _fail(str(error)) from error
    typer.echo("Installed. Python files are jammed as they are staged; your working tree stays readable.")
    typer.echo("Convert files that are already tracked:  git add --renormalize . && git commit")
    typer.echo("Earlier commits still contain the readable code. Back up .llmjammer/: it is not in git.")


@git_app.command("uninstall")
def git_uninstall() -> None:
    """Remove the git filter. Files already committed stay jammed until you commit them again."""
    try:
        git.uninstall(Path(git._git(Path("."), "rev-parse", "--show-toplevel")))
    except JamError as error:
        raise _fail(str(error)) from error
    typer.echo("Removed the filter. .llmjammer/ was left in place.")


def _filter(transform) -> None:
    # Git runs filters from the top of the working tree.
    try:
        result = transform(Project("."), sys.stdin.buffer.read())
    except (JamError, OSError) as error:
        raise _fail(str(error)) from error
    sys.stdout.buffer.write(result)


@filter_app.command("clean")
def filter_clean(path: str) -> None:
    _filter(lambda project, contents: git.clean(project, path, contents))


@filter_app.command("smudge")
def filter_smudge(path: str) -> None:
    _filter(lambda project, contents: git.smudge(project, contents))

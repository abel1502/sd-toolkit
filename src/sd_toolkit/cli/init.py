import typing
import pathlib
import json
import os
import shutil
import subprocess
import sys

from cyclopts import Parameter, Group, validators
from rich.markup import escape

from sd_toolkit.config import Config
from sd_toolkit.cli._common import console, error, warn


# Replaced with the name of the workspace in the names of the template's files and directories
_NAME_PLACEHOLDER = "{name}"

_SCRAPE_SCRIPT = pathlib.Path("scrape.ps1")
_VSCODE_SETTINGS = pathlib.Path(".vscode/settings.json")

_SEARCH_PATHS_KEY = "python-envs.workspaceSearchPaths"
_INTERPRETER_KEY = "python.defaultInterpreterPath"
_ENV_MANAGER_KEY = "python-envs.defaultEnvManager"
# The extension's own default, which is lost once the setting is specified
_DEFAULT_SEARCH_PATHS = [".venv", "*/.venv"]

_venv_group = Group("Virtual environment", validator=validators.MutuallyExclusive())


def _venv_python(venv: pathlib.Path) -> pathlib.Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _select_venv(explicit: pathlib.Path | None, infer: bool) -> pathlib.Path:
    venv = explicit
    if venv is None and not infer:
        venv = Config.get().workspace_venv
    if venv is None:
        if sys.prefix == sys.base_prefix:
            error("sdt isn't running from a virtual environment, give one explicitly with --venv")
        venv = pathlib.Path(sys.prefix)

    venv = venv.resolve()
    if not _venv_python(venv).is_file():
        error(f"{venv} is not a virtual environment")
    return venv


def _select_template_files(template: pathlib.Path, *, model: str | None, scrape: bool) -> list[pathlib.Path]:
    """The files of the template to copy as they are (so without the VS Code settings), relative to it"""

    if not template.is_dir():
        error(f"Workspace template {template} not found")

    models = sorted(path.name for path in template.iterdir() if path.is_dir() and not path.name.startswith("."))
    if model is not None and model not in models:
        error(f"The workspace template has no model {model!r}, only: {', '.join(models) or 'none'}")
    if scrape and not (template / _SCRAPE_SCRIPT).is_file():
        warn(f"The workspace template has no {_SCRAPE_SCRIPT}")

    skipped = {_VSCODE_SETTINGS}
    if not scrape:
        skipped.add(_SCRAPE_SCRIPT)

    files = sorted(path.relative_to(template) for path in template.rglob("*") if path.is_file())
    return [
        file for file in files
        if file not in skipped and (file.parts[0] == model or file.parts[0] not in models)
    ]


def _read_settings(path: pathlib.Path) -> dict[str, typing.Any]:
    try:
        settings = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        # VS Code itself also allows comments and trailing commas
        raise ValueError(f"{path} is not plain JSON: {e}") from e
    if not isinstance(settings, dict):
        raise ValueError(f"{path} is not a JSON object")
    return settings


def _venv_settings(workspace: pathlib.Path, venv: pathlib.Path) -> tuple[str, str]:
    """The search path and the interpreter path to put into the VS Code settings"""

    python = _venv_python(venv)
    if not workspace.is_relative_to(venv.parent):
        return venv.as_posix(), python.as_posix()

    # Relative, so that the workspaces can be moved together with the venv they share. Unlike the search paths, the
    # interpreter path isn't reliably resolved against the workspace on its own, hence the variable
    return (
        venv.relative_to(workspace, walk_up=True).as_posix(),
        f"${{workspaceFolder}}/{python.relative_to(workspace, walk_up=True).as_posix()}",
    )


def _write_settings(
    workspace: pathlib.Path,
    template: pathlib.Path,
    venv: pathlib.Path,
    *,
    replace_interpreter: bool,
) -> None:
    target = workspace / _VSCODE_SETTINGS
    source = template / _VSCODE_SETTINGS
    exists = target.exists()
    search_path, interpreter = _venv_settings(workspace, venv)

    try:
        original = _read_settings(target) if exists else _read_settings(source) if source.exists() else {}
    except ValueError as e:
        warn(f"{e}. Add the virtual environment by hand: {search_path!r} to {_SEARCH_PATHS_KEY!r}, "
             f"{interpreter!r} as {_INTERPRETER_KEY!r}, and '' as {_ENV_MANAGER_KEY!r}")
        return

    current = original.get(_INTERPRETER_KEY, interpreter)
    if exists and current != interpreter and not replace_interpreter:
        _print_file(_VSCODE_SETTINGS, "kept")
        warn(f"{_VSCODE_SETTINGS} already selects another interpreter ({current}), pass --venv or --infer-venv to "
             "replace it")
        return

    settings = dict(original)
    search_paths = settings.get(_SEARCH_PATHS_KEY, _DEFAULT_SEARCH_PATHS)
    if search_path not in search_paths:
        search_paths = [*search_paths, search_path]
    settings[_SEARCH_PATHS_KEY] = search_paths
    settings[_INTERPRETER_KEY] = interpreter
    # The interpreter is ignored if a manager is set, even in the user's own settings and to its default value. An empty
    # one overrides that. VS Code replaces it once an environment is selected by hand, so such a choice is respected
    if replace_interpreter or not exists:
        settings[_ENV_MANAGER_KEY] = ""
    else:
        settings.setdefault(_ENV_MANAGER_KEY, "")

    if exists and settings == original:
        _print_file(_VSCODE_SETTINGS, "kept")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(settings, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    _print_file(_VSCODE_SETTINGS, "updated" if exists else "created")
    console.print(f"    [dim]venv: {escape(str(venv))}[/]")


def _print_file(file: pathlib.Path, status: typing.Literal["created", "updated", "kept"]) -> None:
    match status:
        case "created":
            console.print(f"  [green]+[/] {escape(str(file))}")
        case "updated":
            console.print(f"  [yellow]~[/] {escape(str(file))} [dim](updated)[/]")
        case "kept":
            console.print(f"  [dim]= {escape(str(file))} (already exists)[/]")


def init(
    workspace: typing.Annotated[pathlib.Path, Parameter(validator=validators.Path(file_okay=False))],
    *,
    model: typing.Annotated[str | None, Parameter(alias="-m", negative_none="no-")] = "anima",
    scrape: bool = True,
    venv: typing.Annotated[
        pathlib.Path | None,
        Parameter(group=_venv_group, validator=validators.Path(exists=True, file_okay=False)),
    ] = None,
    infer_venv: typing.Annotated[bool, Parameter(group=_venv_group, negative="")] = False,
    open: typing.Annotated[bool, Parameter(negative="")] = False,
) -> None:
    """
    Create a LoRA workspace from the template, or add the missing parts to an existing one.

    The template is a directory (``workspace_template_path`` in the user configuration, by default
    ``~/.sd_toolkit/workspace_template``) laid out like a workspace. Its top-level directories are the models,
    everything else is shared by them. ``{name}`` in the names of its files stands for the name of the workspace.

    Existing files are never overwritten, except that the virtual environment is added to ``.vscode/settings.json``.

    Parameters
    ----------
    workspace
        The name of the workspace, i.e. the subdirectory of the current directory to create it in (or any other path).
    model
        The model to create a subdirectory for, one of those in the template.
    scrape
        Create ``scrape.ps1``.
    venv
        The virtual environment to use in VS Code. Defaults to ``workspace_venv`` from the user configuration, or
        the one sdt is running from if that isn't set.
    infer_venv
        Use the virtual environment sdt is running from, regardless of the user configuration.
    open
        Open the workspace in VS Code afterwards.
    """

    workspace = workspace.resolve()
    template = Config.get().workspace_template_path
    # Everything is checked before writing anything
    selected_venv = _select_venv(venv, infer_venv)
    files = _select_template_files(template, model=model, scrape=scrape)
    # Looked up explicitly, because on Windows it's a .cmd file, which wouldn't be found by its bare name
    vscode = shutil.which("code") if open else None
    if open and vscode is None:
        error("The VS Code command (code) isn't in PATH, can't use --open")

    console.print(f"[bold]{escape(workspace.name)}[/] [dim]→ {escape(str(workspace))}[/]")
    try:
        workspace.mkdir(parents=True, exist_ok=True)
        _write_settings(workspace, template, selected_venv, replace_interpreter=venv is not None or infer_venv)

        for file in files:
            target = pathlib.Path(str(file).replace(_NAME_PLACEHOLDER, workspace.name))
            if (workspace / target).exists():
                _print_file(target, "kept")
                continue
            (workspace / target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(template / file, workspace / target)
            _print_file(target, "created")

        if vscode is not None:
            # Not passed by path, since special characters (e.g. &) in the arguments of .cmd files aren't escaped
            subprocess.run([vscode, "."], cwd=workspace, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        error(str(e))


__all__ = [
    "init",
]

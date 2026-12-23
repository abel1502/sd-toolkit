import typing
import pathlib
import json
import os

import pytest

from sd_toolkit.config import Config
from sd_toolkit.cli.init import init


SEARCH_PATHS = "python-envs.workspaceSearchPaths"
INTERPRETER = "python.defaultInterpreterPath"
ENV_MANAGER = "python-envs.defaultEnvManager"
PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"


def make_file(path: pathlib.Path, content: str = "") -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def make_venv(path: pathlib.Path) -> pathlib.Path:
    make_file(path / PYTHON)
    return path


def list_files(directory: pathlib.Path) -> set[str]:
    return {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}


def read_settings(workspace: pathlib.Path) -> dict[str, typing.Any]:
    return json.loads((workspace / ".vscode/settings.json").read_text())


@pytest.fixture
def loras(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """
    The (current) directory with the workspaces and their shared venv, which is also the one in the user configuration.
    """
    
    template = tmp_path / "template"
    make_file(template / ".vscode/settings.json", json.dumps({SEARCH_PATHS: [".venv"], "other": 1}))
    make_file(template / "scrape.ps1", "template")
    make_file(template / "anima/{name}.ipynb")
    make_file(template / "sdxl/{name}.ipynb")
    
    venv = make_venv(tmp_path / "loras/.venv")
    
    class UserConfig(Config):
        workspace_template_path = template
        workspace_venv = venv
    
    monkeypatch.setattr(Config, "_cached_config", UserConfig())
    monkeypatch.chdir(tmp_path / "loras")
    return tmp_path / "loras"


def test_new_workspace(loras: pathlib.Path) -> None:
    init(pathlib.Path("foo"))
    
    assert list_files(loras / "foo") == {".vscode/settings.json", "scrape.ps1", "anima/foo.ipynb"}
    assert read_settings(loras / "foo") == {
        SEARCH_PATHS: [".venv", "../.venv"],
        "other": 1,
        INTERPRETER: f"${{workspaceFolder}}/../.venv/{PYTHON}",
        ENV_MANAGER: "",
    }


def test_env_manager_selected_by_hand_is_kept(loras: pathlib.Path) -> None:
    init(pathlib.Path("foo"))
    path = loras / "foo/.vscode/settings.json"
    path.write_text(json.dumps(read_settings(loras / "foo") | {ENV_MANAGER: "ms-python.python:venv"}))
    
    init(pathlib.Path("foo"))
    assert read_settings(loras / "foo")[ENV_MANAGER] == "ms-python.python:venv"
    
    init(pathlib.Path("foo"), venv=pathlib.Path(".venv"))
    assert read_settings(loras / "foo")[ENV_MANAGER] == ""


def test_existing_workspace_is_only_added_to(loras: pathlib.Path) -> None:
    init(pathlib.Path("foo"), scrape=False)
    assert not (loras / "foo/scrape.ps1").exists()
    
    make_file(loras / "foo/scrape.ps1", "mine")
    settings = (loras / "foo/.vscode/settings.json").read_text()
    init(pathlib.Path("foo"), model="sdxl")
    
    assert (loras / "foo/scrape.ps1").read_text() == "mine"
    assert (loras / "foo/.vscode/settings.json").read_text() == settings
    assert (loras / "foo/anima/foo.ipynb").exists()
    assert (loras / "foo/sdxl/foo.ipynb").exists()


def test_interpreter_only_replaced_explicitly(loras: pathlib.Path, tmp_path: pathlib.Path) -> None:
    other = make_venv(tmp_path / "elsewhere/other")
    init(pathlib.Path("foo"), venv=other)
    original = read_settings(loras / "foo")
    assert original[INTERPRETER] == (other / PYTHON).as_posix()
    
    init(pathlib.Path("foo"))
    assert read_settings(loras / "foo") == original
    
    init(pathlib.Path("foo"), venv=pathlib.Path(".venv"))
    assert read_settings(loras / "foo")[INTERPRETER] == f"${{workspaceFolder}}/../.venv/{PYTHON}"


def test_settings_with_comments_are_left_alone(loras: pathlib.Path) -> None:
    settings = make_file(loras / "foo/.vscode/settings.json", "{ // comment\n}")
    init(pathlib.Path("foo"))
    assert settings.read_text() == "{ // comment\n}"
    assert (loras / "foo/anima/foo.ipynb").exists()


def test_nothing_written_on_unknown_model(loras: pathlib.Path) -> None:
    with pytest.raises(SystemExit):
        init(pathlib.Path("foo"), model="flux")
    assert not (loras / "foo").exists()

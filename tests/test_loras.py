import json
import os
import pathlib

import pytest
from PIL import Image

from sd_toolkit.config import Config
from sd_toolkit.training import LoraFiles, ForgeServer, ForgeTemplate
from sd_toolkit.training.lora_metadata_files import make_metadata

from tests.conftest import make_image
from tests.training_fixtures import FakeForge, make_lora


@pytest.fixture
def run_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "run"
    for step in (1000, 500):
        make_lora(path / f"foo_{step:09d}.safetensors", "foo", step)
    # The final one, without a suffix
    make_lora(path / "foo.safetensors", "foo", 1500)
    return path


def _names(path: pathlib.Path) -> set[str]:
    return {file.name for file in path.iterdir()}


def test_from_directory(run_dir: pathlib.Path) -> None:
    make_lora(run_dir / "foobar_000000500.safetensors", "foobar", 500)
    (run_dir / "broken.safetensors").write_bytes(b"\xff")

    loras = LoraFiles.from_directory(run_dir, "foo")
    assert [lora.name for lora in loras] == ["foo_000000500", "foo_000001000", "foo"]
    assert [lora.step for lora in loras] == [500, 1000, 1500]
    assert {lora.base_name for lora in loras} == {"foo"}
    assert len(LoraFiles.from_directory(run_dir)) == 4

    assert [lora.step for lora in loras.select(steps=[1500, 500])] == [500, 1500]
    with pytest.raises(ValueError, match="501"):
        loras.select(steps=[501])


def test_write_metadata(run_dir: pathlib.Path) -> None:
    loras = LoraFiles.from_directory(run_dir)
    loras.write_metadata("trigger, other", "anima")
    path = run_dir / "foo_000000500.json"
    assert json.loads(path.read_text()) == {
        "description": "",
        "sd version": "anima",
        "activation text": "trigger, other",
        "preferred weight": 0,
        "notes": "",
    }
    info_path = run_dir / "foo_000000500.civitai.info"
    assert json.loads(info_path.read_text()) == {
        "name": "foo_000000500",
        "trainedWords": ["trigger", "other"],
        "baseModel": "anima",
        "abel_generated": True,
    }

    # Not overwritten if edited, unless asked to. The other file is still written
    path.write_text("{}")
    info_path.unlink()
    loras.write_metadata("trigger, other", "anima")
    assert path.read_text() == "{}" and info_path.exists()
    loras.write_metadata("trigger, other", "anima", overwrite=True)
    assert path.read_text() != "{}"

    # Groups of tags are kept whole
    assert make_metadata("foo", ["b, a", "c,"], "sdxl")[".json"]["activation text"] == "b, a, c"


# One name being a prefix of the other must work both ways
@pytest.mark.parametrize("new_name", ["bar", "foo_v2", "fo"])
def test_rename(run_dir: pathlib.Path, new_name: str) -> None:
    loras = LoraFiles.from_directory(run_dir).write_metadata("trigger", "anima")
    hashes = [lora.weights_hash for lora in loras]
    renamed = loras.rename(new_name)

    stems = [f"{new_name}_000000500", f"{new_name}_000001000", new_name]
    assert [lora.name for lora in renamed] == stems
    assert _names(run_dir) == {f"{stem}{suffix}" for stem in stems for suffix in (".safetensors", ".json", ".civitai.info")}
    assert json.loads((run_dir / f"{new_name}.civitai.info").read_text())["name"] == new_name

    reloaded = LoraFiles.from_directory(run_dir, new_name)
    assert list(reloaded) == list(renamed)
    assert {lora.metadata["ss_output_name"] for lora in reloaded} == {new_name}
    assert [lora.weights_hash for lora in reloaded] == hashes
    assert [lora.step for lora in reloaded] == [500, 1000, 1500]

    # Nothing changes the second time
    before = {file: file.read_bytes() for file in run_dir.iterdir()}
    assert list(reloaded.rename(new_name)) == list(renamed)
    assert {file: file.read_bytes() for file in run_dir.iterdir()} == before


def test_rename_interrupted(run_dir: pathlib.Path) -> None:
    # The file was renamed, but its contents weren't updated
    (run_dir / "foo_000000500.safetensors").rename(run_dir / "foo_v2_000000500.safetensors")
    LoraFiles.from_directory(run_dir).rename("foo_v2", old_name="foo")
    assert _names(run_dir) == {f"foo_v2{suffix}.safetensors" for suffix in ("_000000500", "_000001000", "")}


def test_rename_conflict(run_dir: pathlib.Path) -> None:
    make_lora(run_dir / "bar_000001000.safetensors", "bar", 1000)
    before = _names(run_dir)
    with pytest.raises(FileExistsError):
        LoraFiles.from_directory(run_dir, "foo").rename("bar")
    assert _names(run_dir) == before


def test_deploy(run_dir: pathlib.Path, tmp_path: pathlib.Path) -> None:
    dest = tmp_path / "deployed"
    make_lora(dest / "unrelated.safetensors", "unrelated", 1)
    loras = LoraFiles.from_directory(run_dir).write_metadata("trigger", "anima")

    assert len(loras.deploy(dest)) == 3
    assert _names(dest) == _names(run_dir) | {"unrelated.safetensors"}

    # Edited after deploying
    edited = dest / "foo_000001000.json"
    edited.write_text("{}")
    os.utime(edited, (4e9, 4e9))
    # The same name, but not the same LoRA
    make_lora(dest / "foo.safetensors", "foo", 1500, data=b"\0" * 8)

    deployed = loras.deploy(dest, only=[1000], prune=True)
    assert [lora.name for lora in deployed] == ["foo_000001000"]
    assert edited.read_text() == "{}"
    assert {file.name for file in dest.glob("*.safetensors")} == {
        "unrelated.safetensors", "foo_000001000.safetensors", "foo.safetensors",
    }
    assert not (dest / "foo_000000500.json").exists()

    loras.deploy(dest, only=[1000], overwrite=True)
    assert edited.read_text() != "{}"
    # The originals are intact
    assert len(LoraFiles.from_directory(run_dir)) == 3


def test_generate_previews(run_dir: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lora_dir = tmp_path / "forge"
    fake = FakeForge(lora_dir=lora_dir)
    monkeypatch.setattr(Config, "forge_staging_dir", lora_dir / "staging")
    template = ForgeTemplate("a prompt <lora:{lora}:0.8>", parameters="Steps: 5, Sampler: Euler, Seed: 1")
    loras = LoraFiles.from_directory(run_dir)
    make_image(run_dir / "foo_000000500.png")

    with fake.serve() as config:
        forge = ForgeServer(config)
        loras.generate_previews(template, forge=forge)
        # Made by hand, so it's kept
        assert len(fake.payloads) == 2
        assert not any(lora_dir.rglob("*.safetensors"))

        with Image.open(run_dir / "foo_000001000.preview.png") as image:
            assert image.info["parameters"].startswith("a prompt <lora:foo_000001000:0.8>\n")
        assert len(loras.previews()) == 3
        assert "foo_000001000" in loras._repr_html_()

        # Renaming doesn't make them outdated
        loras = loras.rename("bar")
        with Image.open(run_dir / "bar.preview.png") as image:
            assert "<lora:bar:0.8>" in image.info["parameters"] and '"bar: 0123456789ab"' in image.info["parameters"]
        loras.generate_previews(template, forge=forge)
        assert len(fake.payloads) == 2

        # But a different template or different weights do
        make_lora(run_dir / "bar.safetensors", "bar", 1500, data=b"\1" * 8)
        LoraFiles.from_directory(run_dir).generate_previews(template, forge=forge)
        assert len(fake.payloads) == 3
        template.options["seed"] = 5
        LoraFiles.from_directory(run_dir).generate_previews(template, forge=forge, overwrite=True)
        assert len(fake.payloads) == 6


def test_forge_loras(run_dir: pathlib.Path, tmp_path: pathlib.Path) -> None:
    lora_dir = tmp_path / "forge"
    fake = FakeForge(lora_dir=lora_dir)
    loras = LoraFiles.from_directory(run_dir)
    with fake.serve() as config:
        forge = ForgeServer(config)

        # Forge has them already, so the staging directory (which isn't configured) isn't needed
        loras.deploy(lora_dir / "deployed")
        with forge.with_loras(loras):
            assert len(list(lora_dir.rglob("*.safetensors"))) == 3

        # The same name, but not the same LoRA
        make_lora(lora_dir / "deployed" / "foo.safetensors", "foo", 1500, data=b"\0" * 8)
        with pytest.raises(FileExistsError, match="'foo'"):
            with forge.with_loras(loras):
                pass
        make_lora(tmp_path / "other" / "foo.safetensors", "foo", 1500)
        with pytest.raises(ValueError, match="same name"):
            with forge.with_loras(loras + LoraFiles.from_directory(tmp_path / "other")):
                pass

        make_lora(tmp_path / "other" / "new.safetensors", "new", 1)
        others = LoraFiles.from_directory(tmp_path / "other", "new")
        with pytest.raises(RuntimeError, match="--lora-dirs"):
            with forge.with_loras(others, staging_dir=tmp_path / "elsewhere"):
                pass
        assert not any((tmp_path / "elsewhere").iterdir())

        with forge.with_loras(others, staging_dir=lora_dir):
            forge.generate(ForgeTemplate("<lora:{lora}:1>"), lora="new")
            fake.ignore_loras = True
            with pytest.raises(RuntimeError, match="failed to load"):
                forge.generate(ForgeTemplate("<lora:{lora}:1>"), lora="new")
        assert {path.name for path in lora_dir.iterdir()} == {"deployed"}

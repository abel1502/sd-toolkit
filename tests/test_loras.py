import json
import os
import pathlib
import typing

import pytest
from PIL import Image

from sd_toolkit.config import Config
from sd_toolkit.training import LoraFiles, LoraPreview, LoraPreviewLine, LoraPreviews, ForgeServer, ForgeTemplate, Prompt
from sd_toolkit.training.lora_metadata_files import make_metadata
from sd_toolkit.training.lora_previews import PreviewCache

from tests.conftest import make_image, same_pixels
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


def test_deploy_relative(run_dir: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Not the user's one, which overrides this
    monkeypatch.setattr(Config, "_cached_config", Config())
    monkeypatch.setattr(Config, "lora_deploy_dir", tmp_path / "loras")
    loras = LoraFiles.from_directory(run_dir)
    for dest, expected in {"characters/foo": "characters/foo", ".": ""}.items():
        assert all(lora.path.parent == tmp_path / "loras" / expected for lora in loras.deploy(dest))
        assert _names(run_dir) <= _names(tmp_path / "loras" / expected)


def test_generate_previews(run_dir: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lora_dir = tmp_path / "forge"
    fake = FakeForge(lora_dir=lora_dir)
    # Not the user's one, which overrides this
    monkeypatch.setattr(Config, "_cached_config", Config())
    monkeypatch.setattr(Config, "forge_staging_dir", lora_dir / "staging")
    monkeypatch.chdir(tmp_path)
    prompt = Prompt("a prompt")
    template = ForgeTemplate(prompt, parameters="Steps: 5, Sampler: Euler, Seed: 1", lora_weight=0.8)
    loras = LoraFiles.from_directory(run_dir)
    before = _names(run_dir)

    with fake.serve() as config:
        forge = ForgeServer(config)
        line = loras.generate_previews(template, forge=forge)
        assert len(fake.payloads) == 3
        assert not any(lora_dir.rglob("*.safetensors"))
        assert _names(run_dir) == before
        assert [preview.path.stem for preview in line] == [lora.name for lora in loras]
        assert all(preview.path.is_relative_to(tmp_path / ".lora_previews") for preview in line)
        with Image.open(line[1].path) as image:
            assert image.info["parameters"].startswith("a prompt <lora:foo_000001000:0.8>\n")

        # Only the missing ones are generated
        assert loras.generate_previews(template, forge=forge) == line
        assert loras[:1].generate_previews(template, forge=forge) + loras[1:].generate_previews(template, forge=forge) == line
        assert len(fake.payloads) == 3
        # Just a prompt, like for the training
        loras[:1].generate_previews(prompt, forge=forge)
        assert fake.payloads.pop()["prompt"] == "a prompt <lora:foo_000000500:1>"

        # The name doesn't matter, but it's updated
        renamed = loras.rename("bar")
        renamed_line = renamed.generate_previews(template, forge=forge)
        assert len(fake.payloads) == 3
        with Image.open(renamed_line[2].path) as image:
            assert "<lora:bar:0.8>" in image.info["parameters"] and '"bar: 0123456789ab"' in image.info["parameters"]
        with pytest.raises(FileNotFoundError, match="renamed"):
            line.place()

        # A different template or different weights do
        make_lora(run_dir / "bar.safetensors", "bar", 1500, data=b"\1" * 8)
        loras = LoraFiles.from_directory(run_dir)
        loras.generate_previews(template, forge=forge)
        assert len(fake.payloads) == 4
        prompt.seed = 5
        assert renamed_line[0].template.prompt.seed is None
        old = loras.generate_previews(template, forge=forge)[0].path.read_bytes()
        assert len(fake.payloads) == 7

        assert loras.generate_previews(template, forge=forge, regenerate=True)[0].path.read_bytes() != old
        assert len(fake.payloads) == 10


@pytest.fixture
def previews(run_dir: pathlib.Path, tmp_path: pathlib.Path) -> LoraPreviews:
    """
    Of 3 LoRAs and 2 prompts, with images of different sizes.
    """

    cache = PreviewCache(tmp_path / "cache")
    result = LoraPreviews()
    for row, size in enumerate([(40, 60), (60, 30)]):
        line: list[LoraPreview] = []
        for column, lora in enumerate(LoraFiles.from_directory(run_dir)):
            preview = LoraPreview.in_cache(cache, lora, ForgeTemplate(Prompt(f"prompt {row}")))
            cache.write(preview.fingerprint, lora.name, Image.new("RGB", size, (50 * column, 100 * row, 200)), "")
            line.append(preview)
        result["ab"[row]] = LoraPreviewLine(line)
    return result


def test_select_previews(previews: LoraPreviews) -> None:
    assert list(previews) == ["a", "b"] and len(previews.loras) == 3
    first, second = previews["a"], previews["b"]
    assert list(previews.select(names=["b", "a"])) == ["b", "a"]
    with pytest.raises(KeyError):
        previews.select(names=["c"])
    # The empty lines are dropped
    assert previews.select(images=second.images()[1:]) == {"b": second[1:]}
    assert previews.select(loras=previews.loras[:1]) == {"a": first[:1], "b": second[:1]}
    assert previews.select(lambda preview: preview.lora.step == 500) == {"a": first[:1], "b": second[:1]}

    assert first[:2] + first[1:] == first
    with pytest.raises(ValueError, match="several previews of the same LoRA.*foo_000001000"):
        first[:2] + second[1:]
    # The same line under several names
    previews["c"] = first
    assert len(previews.images()) == 6


def test_place_previews(run_dir: pathlib.Path, previews: LoraPreviews) -> None:
    make_image(run_dir / "foo_000000500.png")
    with pytest.raises(ValueError, match="several"):
        previews.place()

    loras = previews["b"].place()
    path = run_dir / "foo.preview.png"
    assert path.read_bytes() == previews["b"][2].path.read_bytes()
    assert len(loras.previews()) == 3 and "foo_000001000" in loras._repr_html_()
    # Made by hand, so it's kept
    assert loras[0].preview_path == run_dir / "foo_000000500.png"

    # Not touched if it's the same
    os.utime(path, (1, 1))
    previews["b"].place(overwrite=True)
    assert path.stat().st_mtime == 1
    assert loras[0].preview_path == run_dir / "foo_000000500.preview.png"
    # Chosen one by one
    chosen = previews.select(images=[previews.images()[2]])
    assert chosen.place() == chosen.loras == loras[2:]
    assert path.read_bytes() == previews["a"][2].path.read_bytes()


def test_preview_grid(previews: LoraPreviews, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    grid = previews.grid()
    # The gaps are of 8 pixels
    assert grid.size == (8 + 3 * (60 + 8), 8 + 60 + 8 + 30 + 8)
    for idx in range(6):
        row, column = divmod(idx, 3)
        assert grid.getpixel((38 + column * 68, (38, 91)[row])) == (50 * column, 100 * row, 200)

    # Not all of the combinations
    grid = LoraPreviews({"x": previews["b"][:1], "y": previews["a"][:2]}).grid()
    assert grid.size == (8 + 2 * 68, 114)
    assert grid.getpixel((38 + 68, 23)) == (255, 255, 255)

    path = tmp_path / "exported" / "grid.webp"
    previews.save_grid(path)
    LoraPreviews({"a": previews["a"]}).save_grid(path)
    with Image.open(path) as image:
        assert image.format == "WEBP" and image.size == (8 + 3 * (40 + 8), 76)
    monkeypatch.setattr("sd_toolkit.training.lora_previews._WEBP_MAX_SIDE", 100)
    with pytest.raises(ValueError, match="only supports"):
        previews.save_grid(path)
    previews.save_grid(path, max_side=100)
    with Image.open(path) as image:
        assert max(image.size) == 100

    # Regardless of the format, and only if it's larger
    path = path.with_suffix(".png")
    for limits, size in [
        (dict(max_side=106), (106, 57)),
        (dict(max_pixels=212 * 114 // 4), (106, 57)),
        (dict(max_side=106, max_pixels=10**6), (106, 57)),
        (dict(max_side=212, max_pixels=212 * 114), (212, 114)),
    ]:
        previews.save_grid(path, **limits)
        with Image.open(path) as image:
            assert image.size == size

    with pytest.raises(ValueError, match="no previews"):
        LoraPreviews().grid()


def test_grid_captions(previews: LoraPreviews) -> None:
    plain = previews.grid()

    def added(**kwargs: typing.Any) -> tuple[int, int]:
        grid = previews.grid(**kwargs)
        # The images are intact, only moved
        size = (grid.width - plain.width, grid.height - plain.height)
        assert same_pixels(grid.crop((size[0] + 8, size[1] + 8, grid.width, grid.height)), plain.crop((8, 8, *plain.size)))
        return size

    for columns in (True, lambda lora: f"step {lora.step}"):
        width, height = added(column_captions=columns)
        assert width == 0 and height > 0

    width, height = added(row_captions=["a", "b"])
    assert width > 0 and height == 0
    for rows in (True, {"b": "B"}, lambda name: "B" if name == "b" else None):
        assert added(row_captions=rows)[0] > 0
    assert added(row_captions={}) == added(column_captions=lambda lora: "") == (0, 0)
    assert min(added(column_captions=True, row_captions=True)) > 0

    with pytest.raises(ValueError, match="1 row captions for 2"):
        previews.grid(row_captions=["a"])
    with pytest.raises(ValueError, match="no lines"):
        previews.grid(row_captions={"c": "c"})


def test_preview_widget(previews: LoraPreviews) -> None:
    widget = previews.preview(grid=True)
    assert widget.grid and widget.image_count == 6
    widget.go_to(4)
    info = {item.key: item.value for item in widget.image_info}
    assert info["LoRA"] == "foo_000001000" and info["Step"] == "1000"
    assert info["Name"] == "b" and info["Prompt"] == "prompt 1"
    assert previews["a"].preview().image_count == 3

    previews["a"].place()
    assert previews.loras.preview().image_count == 3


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
            forge.generate(ForgeTemplate(Prompt("a")), lora="new")
            fake.ignore_loras = True
            with pytest.raises(RuntimeError, match="failed to load"):
                forge.generate(ForgeTemplate(Prompt("a")), lora="new")
        assert {path.name for path in lora_dir.iterdir()} == {"deployed"}

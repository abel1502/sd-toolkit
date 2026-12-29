"""
Managing trained LoRAs: all the checkpoints of a training run (or of several) at once, along with their sidecar files
(the metadata and the previews).
"""

import typing
import pathlib
import base64
import functools
import html
import io
import json
import os
import re
import shutil

from attrs import define, field
from loguru import logger
from PIL import Image

from sd_toolkit.config import Config
from sd_toolkit.image import TaggedImage
from sd_toolkit.tags import Tags, TagsLike
from sd_toolkit.training.lora_file import read_safetensors_metadata, write_safetensors_with_metadata, hash_safetensors_data
from sd_toolkit.training.lora_metadata_files import BaseModel, CIVITAI_INFO_SUFFIX, JSON_SUFFIX, write_metadata_for
from sd_toolkit.training.lora_previews import (
    PREVIEW_SUFFIX,
    FINGERPRINT_KEY,
    read_png_text,
    copy_png_renamed,
    PreviewCache,
    LoraPreview,
    LoraPreviewLine,
)
from sd_toolkit.training.prompt import Prompt
if typing.TYPE_CHECKING:
    from sd_toolkit.training.forge import ForgeServer, ForgeTemplate
    from sd_toolkit.widgets import PreviewWidget


_PREVIEW_SUFFIXES: typing.Final[tuple[str, ...]] = tuple(
    f"{prefix}.{ext}" for prefix in (".preview", "") for ext in ("png", "jpg", "jpeg", "webp")
)
SIDECAR_SUFFIXES: typing.Final[tuple[str, ...]] = (CIVITAI_INFO_SUFFIX, JSON_SUFFIX, *_PREVIEW_SUFFIXES)
"""
What follows the stem of the LoRA in the names of the files that belong to it.
"""


def _suffix_after(stem: str, name: str) -> str | None:
    """
    What follows the name of the model in the stem of a file (e.g. `_000001000`), or `None` if it's of another model.
    """

    match = re.fullmatch(rf"{re.escape(name)}((?:[\W_].*)?)", stem)
    return match[1] if match is not None else None


def check_lora_name(name: str) -> None:
    if not name or re.search(r'[<>:"/\\|?*]', name):
        raise ValueError(f"Invalid name: {name!r}")


@define(frozen=True)
class LoraFile:
    """
    A LoRA file, usually one of the checkpoints of a training run. The files next to it with the same stem (see
    `SIDECAR_SUFFIXES`) are treated as a part of it.
    """

    path: pathlib.Path

    @functools.cached_property
    def metadata(self) -> dict[str, str]:
        """
        The metadata embedded into the file by the trainer.
        """

        return read_safetensors_metadata(self.path)

    @property
    def name(self) -> str:
        """
        The name of the file without the extension, which is how Forge refers to it.
        """

        return self.path.stem

    def _training_info(self, aitk_key: str, kohya_key: str) -> int | None:
        try:
            info = json.loads(self.metadata.get("training_info", "{}"))
            value = info.get(aitk_key, self.metadata.get(kohya_key))
            return int(value) if value is not None else None
        except (ValueError, TypeError, AttributeError):
            return None

    @property
    def step(self) -> int | None:
        """
        The training step it was saved at, if known.
        """

        return self._training_info("step", "ss_steps")

    @property
    def epoch(self) -> int | None:
        return self._training_info("epoch", "ss_epoch")

    @property
    def base_name(self) -> str:
        """
        The name of the model, common for all of its checkpoints (i.e. `name` without the step).
        """

        output_name = self.metadata.get("ss_output_name")
        if output_name and _suffix_after(self.name, output_name) is not None:
            return output_name
        # Renamed by hand, or without metadata
        return re.sub(r"[-_]\D{0,5}\d{3,}$", "", self.name)

    @functools.cached_property
    def weights_hash(self) -> str:
        """
        Identifies the contents of the file, regardless of its metadata.
        """

        return hash_safetensors_data(self.path)

    def sidecar(self, suffix: str) -> pathlib.Path:
        return self.path.with_name(self.name + suffix)

    def sidecars(self) -> list[pathlib.Path]:
        """
        The existing files that belong to this one.
        """

        return [path for suffix in SIDECAR_SUFFIXES if (path := self.sidecar(suffix)).is_file()]

    @property
    def preview_path(self) -> pathlib.Path | None:
        return next((path for suffix in _PREVIEW_SUFFIXES if (path := self.sidecar(suffix)).is_file()), None)

    def preview_fingerprint(self) -> str | None:
        """
        What the preview was generated from, or `None` if there's no preview, or it wasn't made by
        `LoraFiles.generate_previews`.
        """

        path = self.sidecar(PREVIEW_SUFFIX)
        return read_png_text(path).get(FINGERPRINT_KEY) if path.is_file() else None

    def _thumbnail(self, size: int) -> str | None:
        path = self.preview_path
        if path is None:
            return None
        with Image.open(path) as image:
            image.thumbnail((size, size))
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, "JPEG", quality=85)
        return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"


type LoraPred = typing.Callable[[LoraFile], bool]


@define(frozen=True, repr=False)
class LoraFiles(typing.Sequence[LoraFile]):
    """
    The checkpoints of a LoRA (e.g. `AITKRun.loras`), in the order of their steps. Those of several training runs
    can be put together with `+`, to handle all the variants of a LoRA at once.

    The methods can be safely called again (e.g. when re-running a notebook): what's already done is skipped.
    """

    _files: tuple[LoraFile, ...] = field(factory=tuple, converter=tuple)

    @classmethod
    def from_directory(cls, path: pathlib.Path | str, name: str | None = None) -> LoraFiles:
        """
        :param name: Only take the checkpoints of the model with this name (see `LoraFile.base_name`).
        """

        files: list[LoraFile] = []
        for file in pathlib.Path(path).glob("*.safetensors"):
            if name is not None and _suffix_after(file.stem, name) is None:
                continue
            lora = LoraFile(file)
            try:
                lora.metadata
            except Exception as e:
                # E.g. it's still being saved
                logger.warning(f"Skipping {file}, which can't be read: {type(e).__name__}: {e}")
                continue
            if name is None or lora.base_name == name:
                files.append(lora)

        # Note: Without a known step, it's likely the final one, since those are often saved without a suffix
        files.sort(key=lambda lora: (lora.base_name, lora.step is None, lora.step or 0, lora.name))
        return cls(files)

    @typing.overload
    def __getitem__(self, index: int) -> LoraFile:
        ...

    @typing.overload
    def __getitem__(self, index: slice) -> LoraFiles:
        ...

    def __getitem__(self, index: int | slice) -> LoraFile | LoraFiles:
        return LoraFiles(self._files[index]) if isinstance(index, slice) else self._files[index]

    def __len__(self) -> int:
        return len(self._files)

    def __add__(self, other: LoraFiles) -> LoraFiles:
        if not isinstance(other, LoraFiles):
            return NotImplemented
        return LoraFiles(dict.fromkeys((*self._files, *other._files)))

    def select(
        self,
        where: LoraPred | None = None,
        *,
        steps: typing.Collection[int] | None = None,
        previews: typing.Iterable[TaggedImage] | None = None,
    ) -> LoraFiles:
        """
        Picks some of the checkpoints: the ones matching all of the given conditions.

        :param steps: The steps to keep. Each must be present.
        :param previews: Keep the ones these previews are of, e.g. `SelectionWidget(loras.previews(), ...).selected()`.
            For the previews that weren't placed next to the files, see `LoraPreviewLine.select`.
        """

        result = list(self._files)
        if steps is not None:
            if missing := set(steps) - {lora.step for lora in result}:
                raise ValueError(f"No checkpoints with steps {sorted(missing)} (only {[lora.step for lora in result]})")
            result = [lora for lora in result if lora.step in steps]
        if previews is not None:
            paths = {image.path for image in previews}
            result = [lora for lora in result if lora.preview_path in paths]
        if where is not None:
            result = [lora for lora in result if where(lora)]
        return LoraFiles(result)

    def write_metadata(self, triggers: TagsLike, base_model: BaseModel, *, overwrite: bool = False) -> LoraFiles:
        """
        Writes the metadata files used by Forge and its extensions (see `write_metadata_for`).

        :param overwrite: Replace the existing files that are different. Otherwise, they're left alone with a warning.
        """

        for lora in self:
            write_metadata_for(lora.path, triggers, base_model, overwrite=overwrite)
        return self

    def generate_previews(
        self,
        template: ForgeTemplate | Prompt,
        *,
        forge: ForgeServer | None = None,
        cache_dir: pathlib.Path | str = ".lora_previews",
        regenerate: bool = False,
        progressbar: typing.Callable[[list[LoraPreview]], typing.Iterable[LoraPreview]] = lambda x: x,
    ) -> LoraPreviewLine:
        """
        Generates a preview with each checkpoint in Forge. The LoRAs don't have to be deployed there (see
        `ForgeServer.with_loras`). To compare several prompts, put the results into `LoraPreviews`.

        The previews are only saved in the cache, and the ones already generated from the same template and the same
        weights are taken from it. To put them next to the files, use `LoraPreviewLine.place`.

        :param template: What to generate, usually `ForgeTemplate.from_image`, or a prompt, e.g. the same as the one used
            for the samples during the training (`TrainingConfig.sample_prompts`).
        :param forge: Defaults to the one from the user configuration.
        :param cache_dir: Where the previews are saved. By default, a directory in the current one. It's never cleaned
            up automatically, but it's safe to delete.
        :param regenerate: Don't use the cached previews. E.g. if something that isn't in the template has changed,
            like the model chosen in Forge.
        :param progressbar: Wraps the list of the previews to generate (e.g. `tqdm`).
        """

        from sd_toolkit.training.forge import ForgeServer, ForgeTemplate

        # Copied, since it can be changed later
        template = ForgeTemplate(template.clone()) if isinstance(template, Prompt) else template.clone()
        cache = PreviewCache(cache_dir)
        previews = LoraPreviewLine(LoraPreview.in_cache(cache, lora, template) for lora in self)

        # By the fingerprint, so that nothing is generated twice
        todo: dict[str, LoraPreview] = {}
        for preview in previews:
            if regenerate or not cache.fetch(preview.fingerprint, preview.lora.name):
                todo.setdefault(preview.fingerprint, preview)
        if not todo:
            return previews

        if forge is None:
            forge = ForgeServer()

        with forge.with_loras(dict.fromkeys(preview.lora for preview in todo.values())):
            for preview in progressbar(list(todo.values())):
                image, infotext = forge.generate(preview.template, lora=preview.lora.name)
                cache.write(preview.fingerprint, preview.lora.name, image, infotext)
                logger.info(f"Generated a preview of {preview.lora.name}")

        # The same weights may be there under several names
        for preview in previews:
            cache.fetch(preview.fingerprint, preview.lora.name)
        return previews

    def previews(self) -> list[TaggedImage]:
        """
        The existing previews next to the files, e.g. for choosing the best checkpoints in a `SelectionWidget` (see
        `select`). For the ones that were only generated, see `LoraPreviewLine.images`.
        """

        return [TaggedImage(path, Tags()) for lora in self if (path := lora.preview_path) is not None]

    def preview(self, *, grid: bool = False) -> PreviewWidget:
        """
        Shows the existing previews next to the files. For the ones that were only generated, see
        `LoraPreviewLine.preview`.

        :param grid: Whether to start in the grid view.
        """

        from sd_toolkit.widgets import PreviewWidget

        return PreviewWidget(self.previews(), grid=grid)

    def rename(self, new_name: str, *, old_name: str | None = None) -> LoraFiles:
        """
        Renames the model: replaces the common part of the names of all the checkpoints and their sidecar files (the
        steps are kept), as well as the mentions of the name in their metadata and previews.

        Don't rename the checkpoints of a run that's still in progress, since the trainer won't find them. Remember to
        change the name in the training config too.

        :param old_name: The current name of the model. By default, it's inferred (see `LoraFile.base_name`).
        :returns: The renamed files.
        """

        check_lora_name(new_name)

        targets: dict[LoraFile, LoraFile] = {}
        old_names: dict[LoraFile, str] = {}
        for lora in self:
            old = old_name if old_name is not None else lora.base_name
            # If interrupted halfway, the file may have been renamed already. One name may be a prefix of the other
            for name in sorted((old, new_name), key=len, reverse=True):
                if (suffix := _suffix_after(lora.name, name)) is not None:
                    break
            else:
                raise ValueError(f"{lora.name} doesn't start with {old!r}, pass its current name as `old_name`")
            targets[lora] = LoraFile(lora.path.with_name(f"{new_name}{suffix}{lora.path.suffix}"))
            old_names[lora] = old

        moves = [
            (source, target.path.with_name(target.name + source.name.removeprefix(lora.name)))
            for lora, target in targets.items()
            if lora.path != target.path
            for source in (*lora.sidecars(), lora.path)
        ]
        destinations = [target for _, target in moves]
        # Note: On a case-insensitive filesystem, a file that only changes its case "exists" already
        existing = [target for source, target in moves if target.exists() and not target.samefile(source)]
        if existing or len(set(destinations)) != len(destinations):
            raise FileExistsError(f"Can't rename, some of the files already exist: {existing or destinations}")

        done: list[tuple[pathlib.Path, pathlib.Path]] = []
        try:
            for source, target in moves:
                source.rename(target)
                done.append((source, target))
        except OSError:
            for source, target in reversed(done):
                target.rename(source)
            raise

        for lora, target in targets.items():
            self._rename_contents(target, old_names[lora], lora.name, new_name)
        return LoraFiles(targets.values())

    @staticmethod
    def _rename_contents(lora: LoraFile, old_base: str, old_stem: str, new_base: str) -> None:
        # Forge uses `ss_output_name` as an alias of the LoRA. `name` is in the default metadata of ai-toolkit
        changes = {key: new_base for key in ("ss_output_name", "name") if lora.metadata.get(key) == old_base}
        if changes and old_base != new_base:
            write_safetensors_with_metadata(lora.path, lora.path, lora.metadata | changes)
            # The cached one is outdated now
            lora.metadata.update(changes)

        info_path = lora.sidecar(CIVITAI_INFO_SUFFIX)
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if info.get("name") == old_stem != lora.name:
                info["name"] = lora.name
                info_path.write_text(json.dumps(info, indent=4), encoding="utf-8")

        for suffix in _PREVIEW_SUFFIXES:
            path = lora.sidecar(suffix)
            if not suffix.endswith(".png") or not path.is_file() or old_stem == lora.name:
                continue
            copy_png_renamed(path, path, old_stem, lora.name)

    def deploy(
        self,
        dest: pathlib.Path | str,
        *,
        only: LoraFiles | typing.Collection[int] | LoraPred | None = None,
        prune: bool = False,
        overwrite: bool = False,
    ) -> LoraFiles:
        """
        Copies the checkpoints with their sidecar files into another directory, e.g. where Forge looks for them. The
        files that are already there and are newer (e.g. the metadata was edited in Forge) are left alone.

        E.g. `loras.deploy("characters")` to try all of them out, and then
        `loras.deploy("characters", only=[1500, 2000], prune=True)` to only leave the best ones.

        :param dest: The directory. If it's relative, it's inside of `Config.lora_deploy_dir` (so `"."` is that directory
            itself).
        :param only: Which ones to deploy: some of these files (see `select`), their steps, or a predicate.
        :param prune: Remove the rest of these checkpoints (i.e. the ones not in `only`) from `dest`, if they're there.
            Other files are never removed, including those with the same name but different weights.
        :param overwrite: Replace the newer files too.
        :returns: The deployed files.
        """

        dest = pathlib.Path(dest)
        if not dest.is_absolute():
            dest = Config.get().lora_deploy_dir / dest

        chosen: LoraFiles
        match only:
            case None:
                chosen = self
            case LoraFiles():
                chosen = only
                if extra := set(chosen) - set(self):
                    raise ValueError(f"Not among these files: {sorted(lora.name for lora in extra)}")
            case _ if callable(only):
                chosen = self.select(only)
            case _:
                chosen = self.select(steps=only)

        names = [lora.path.name for lora in self]
        if len(set(names)) != len(names):
            raise ValueError("Some of the files have the same name, so they can't be deployed into the same directory")
        if any(lora.path.parent.resolve() == dest.resolve() for lora in self):
            raise ValueError(f"The files are already in {dest}")

        dest.mkdir(parents=True, exist_ok=True)
        for lora in chosen:
            for source in (lora.path, *lora.sidecars()):
                _copy_newer(source, dest / source.name, overwrite=overwrite)

        if prune:
            for lora in self:
                deployed = LoraFile(dest / lora.path.name)
                if lora in chosen or not deployed.path.is_file():
                    continue
                if deployed.weights_hash != lora.weights_hash:
                    logger.warning(f"Not removing {deployed.path}, its weights are different")
                    continue
                for path in (deployed.path, *deployed.sidecars()):
                    path.unlink()
                logger.info(f"Removed {deployed.name} from {dest}")

        return LoraFiles(LoraFile(dest / lora.path.name) for lora in chosen)

    def __repr__(self) -> str:
        return f"<LoraFiles: {', '.join(lora.name for lora in self) or 'empty'}>"

    def _repr_html_(self) -> str:
        cards: list[str] = []
        for lora in self:
            thumbnail = lora._thumbnail(256)
            image = (
                f'<img src="{thumbnail}" style="max-width:100%;max-height:100%;object-fit:contain">'
                if thumbnail is not None else '<span style="opacity:.6">no preview</span>'
            )
            has_metadata = lora.sidecar(JSON_SUFFIX).is_file() or lora.sidecar(CIVITAI_INFO_SUFFIX).is_file()
            step = f"step {lora.step}" if lora.step is not None else "unknown step"
            cards.append(
                '<div style="width:200px">'
                f'<div style="height:200px;display:grid;place-items:center;background:#8882;border-radius:6px">{image}</div>'
                f'<div style="overflow-wrap:anywhere;font-weight:600">{html.escape(lora.name)}</div>'
                f'<div style="opacity:.75">{step}{"" if has_metadata else ", no metadata"}</div>'
                "</div>"
            )
        return f'<div style="display:flex;flex-wrap:wrap;gap:12px">{"".join(cards) or "No LoRAs"}</div>'


def _copy_newer(source: pathlib.Path, target: pathlib.Path, *, overwrite: bool) -> None:
    source_stat = source.stat()
    if target.exists():
        target_stat = target.stat()
        if target_stat.st_mtime_ns == source_stat.st_mtime_ns and target_stat.st_size == source_stat.st_size:
            return
        if target_stat.st_mtime_ns > source_stat.st_mtime_ns and not overwrite:
            logger.warning(f"Keeping {target}, which is newer than the source. Pass overwrite=True to replace it")
            return

    # Under a temporary name first, so that an interrupted copy isn't mistaken for a newer file
    tmp = target.with_name(target.name + ".tmp")
    try:
        shutil.copyfile(source, tmp)
        # Not `shutil.copy2`, which would also copy the attributes and the permissions
        os.utime(tmp, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


__all__ = [
    "PREVIEW_SUFFIX",
    "SIDECAR_SUFFIXES",
    "check_lora_name",
    "LoraFile",
    "LoraPred",
    "LoraFiles",
]

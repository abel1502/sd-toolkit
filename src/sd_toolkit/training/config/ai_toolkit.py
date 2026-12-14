import typing
import pathlib
import copy
import functools
import operator
import json
import re

import attrs
from attrs import define, field
from loguru import logger
import yaml

from sd_toolkit.tags import Tag, Tags, tag_category
from sd_toolkit.image import TaggedImage
from sd_toolkit.masks import Mask
from sd_toolkit.config import Config
from sd_toolkit.training.prompt import Prompt
from sd_toolkit.training.config.base import TrainedModel, config_accessor, TrainingConfig


MANIFEST_FORMAT: typing.Final[str] = "sdt-manifest"
MANIFEST_VERSION: typing.Final[int] = 1

_MANIFEST_SKIPPED_CATEGORIES: typing.Final[frozenset[str]] = frozenset({"general", "unknown"})


def write_manifest(
    dataset: typing.Iterable[TaggedImage],
    dest: pathlib.Path | str,
    *,
    weight: typing.Callable[[TaggedImage], float] | None = None,
    mask: typing.Callable[[TaggedImage], pathlib.Path | str | None] | None = None,
    with_categories: bool = True,
    relative: bool = True,
    overwrite: bool = False,
) -> None:
    """
    Writes a dataset manifest of the sd-toolkit-compat extension of ai-toolkit: a single JSON file with the paths of
    the images (which are referenced in place) and their tags. See `sdt_compat/manifest.py` in the extension for the
    format.

    :param weight: Computes the sampling weight of an image (within its group, see the extension's `balance` option).
    :param mask: Gives the path of an image's loss mask (white areas get the full loss, black ones the dataset's
        `mask_min_value` of it), or `None` for no mask (the full loss everywhere). See `AIToolkitConfig.mask_file`.
    :param with_categories: Whether to include the tags' categories (`tag_category`), for the `{category: ...}`
        patterns. They're stored by the tag name, so if a name has different categories in different places, the
        first one is used (with a warning).
    :param relative: Whether to write the image and mask paths relative to the manifest, where possible.
    """

    dest = pathlib.Path(dest).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"{dest} already exists and overwrite is not specified")

    def path_str(path: pathlib.Path) -> str:
        if relative:
            try:
                return path.relative_to(dest.parent, walk_up=True).as_posix()
            except ValueError:
                pass  # On another drive
        return path.as_posix()

    categories: dict[str, str] = {}
    conflicts: dict[str, set[str]] = {}
    images: dict[str, typing.Any] = {}
    for image in dataset:
        path = pathlib.Path(image.path).resolve()

        if with_categories:
            for tag in image.tags:
                category = tag_category.of(tag)
                if category in _MANIFEST_SKIPPED_CATEGORIES:
                    continue
                previous = categories.setdefault(tag.tag, category)
                if previous != category:
                    conflicts.setdefault(tag.tag, {previous}).add(category)

        key = path_str(path)

        spec: typing.Any = image.tags.to_hierarchical_str(trailing_comma=False)
        extra: dict[str, typing.Any] = {}
        if weight is not None:
            extra["weight"] = float(weight(image))
        if mask is not None and (mask_path := mask(image)) is not None:
            mask_path = pathlib.Path(mask_path).resolve()
            if not mask_path.is_file():
                raise FileNotFoundError(f"The mask of {path} doesn't exist: {mask_path}")
            extra["mask"] = path_str(mask_path)
        if extra:
            spec = {"tags": spec, **extra}

        if key in images:
            raise ValueError(f"Duplicate image path {key}")
        images[key] = spec

    for tag, tag_categories in conflicts.items():
        logger.warning(
            f"Tag {tag!r} has conflicting categories {sorted(tag_categories)}, using {categories[tag]!r} in the manifest"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as f:
        # Note: The same layout as the extension's own `write_manifest`. One image per line: compact, yet still
        # readable and diffable
        f.write(f'{{\n"format": "{MANIFEST_FORMAT}",\n"version": {MANIFEST_VERSION},\n')
        f.write(f'"categories": {json.dumps(dict(sorted(categories.items())), ensure_ascii=False)},\n')
        f.write('"images": {\n')
        f.write(",\n".join(
            f"{json.dumps(key, ensure_ascii=False)}: {json.dumps(spec, ensure_ascii=False)}"
            for key, spec in images.items()
        ))
        f.write("\n}\n}\n")


class _YamlLoader(yaml.SafeLoader):
    """
    PyYAML follows YAML 1.1, where floats need a dot (`1e-4` is a string). The same fix as ai-toolkit's own loader
    (`toolkit/config.py`), so that the presets are read the same way.
    """


_YamlLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:
        [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+][0-9]+)?
        |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."),
)


def _to_plain(value: typing.Any) -> typing.Any:
    # benedict wraps nested dicts on access, and yaml.safe_dump only accepts the exact built-in types
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


def _tag_pattern(tag: Tag) -> str:
    # A plain string is a literal tag name (matched anywhere in the hierarchy), unless it contains `::` or starts with
    # a quote: then it's in the captions' syntax, which is also what's needed for an exact path
    if tag.is_flat() and "::" not in tag.tag and not tag.tag.startswith('"'):
        return tag.tag
    return tag.to_hierarchical_str()


def _sample_item(prompt: Prompt) -> dict[str, typing.Any]:
    pos = prompt.pos.to_str()
    neg = prompt.neg.to_str()
    for text in (pos, neg):
        # ai-toolkit splits the prompts by "--" anywhere (for the inline options, like `--n`), with no way to escape it
        if "--" in text:
            raise ValueError(f"ai-toolkit's sample prompts can't contain '--': {text!r}")
    if prompt.sampler is not None:
        logger.warning(f"ai-toolkit uses the same sampler for all the samples, ignoring {prompt.sampler=}")
    if prompt.kohya_extra:
        logger.warning(f"Ignoring the sd-scripts options in ai-toolkit's sample prompts: {prompt.kohya_extra}")

    # Note: ai-toolkit doesn't parse the weighting syntax, so nothing is escaped
    item: dict[str, typing.Any] = dict(
        prompt=pos,
        neg=neg,
        width=prompt.width,
        height=prompt.height,
        seed=prompt.seed,
        sample_steps=prompt.steps,
        guidance_scale=prompt.cfg_scale,
    )
    # The rest default to the values in `sample`
    return {key: value for key, value in item.items() if value is not None}


@define()
class AIToolkitConfig(TrainingConfig):
    """
    A config for [ai-toolkit](https://github.com/ostris/ai-toolkit) with the sd-toolkit-compat extension (a YAML job
    file, run with `python run.py <file>` or imported into the UI). The dataset is written out as a manifest
    referencing the images in place (see `write_manifest`), and the protected tags and the sample prompts go into the
    config itself.

    The presets are job files with a single `sdt_trainer` process with a single dataset. The paths and the name are
    filled in from code.

    Masks of the dataset can be used as loss masks (see `mask_tags`): the masked (white) areas get the full loss, the
    rest `mask_min_value` of it (or the other way around, with `invert_mask`).
    """

    PRESET_SUBDIR: typing.ClassVar[str] = "ai_toolkit"
    PRESET_SUFFIX: typing.ClassVar[str] = ".yaml"

    image_weight: typing.Callable[[TaggedImage], float] | None = field(default=None, kw_only=True)
    """
    The sampling weights of the images in the manifest (see `write_manifest`).
    """
    mask_tags: Tags | None = field(default=None, converter=attrs.converters.optional(Tags.cast), kw_only=True)
    """
    The loss masks: the masks of each image tagged exactly this (see `Dataset.masks_of`). An image with several of
    them gets their union, an image with none is trained on fully. `None` means no masks.
    """
    mask_select: typing.Callable[[Mask], bool] | None = field(default=None, kw_only=True)
    """
    Picks the loss masks instead of `mask_tags`.
    """

    @classmethod
    def _read_config_file(cls, path: pathlib.Path) -> dict[str, typing.Any]:
        with path.open("r", encoding="utf-8") as f:
            return yaml.load(f, Loader=_YamlLoader)

    def _apply_model(self, model: TrainedModel, cfg: Config) -> None:
        match model:
            case "anima":
                # Note: `model.name_or_path` (the configs and the tokenizers, for the components missing here) comes
                # from the preset
                self.raw["config.process[0].model.arch"] = "anima_single_file"
                model_paths = dict(transformer=cfg.anima_model, vae=cfg.anima_vae, text_encoder=cfg.anima_te)
                self.raw["config.process[0].model.model_paths"] = {
                    key: path.as_posix() for key, path in model_paths.items() if path is not None
                }

    def set_steps(self, desired_steps: int) -> None:
        self.steps = desired_steps

    def select_directory(self, path: pathlib.Path | str) -> None:
        path = pathlib.Path(path).resolve()

        self.config_path = path / "config.yaml"
        self.manifest_path = (path / "manifest.json").as_posix()
        # The outputs go into a subdirectory named after the job
        self.output_dir = (path / "run").as_posix()

    def build(self) -> dict[str, typing.Any]:
        """
        The contents of the config file: `raw` with the protected tags and the sample prompts filled in.
        """

        result = copy.deepcopy(self.raw)
        result["config.process[0].datasets[0].sdt.protected_tags"] = [_tag_pattern(tag) for tag in self.protected_tags]
        result["config.process[0].sample.samples"] = [_sample_item(prompt) for prompt in self.sample_prompts]
        return _to_plain(result)

    def _mask_selector(self) -> typing.Callable[[Mask], bool] | None:
        if self.mask_select is not None:
            if self.mask_tags is not None:
                raise ValueError("Only one of `mask_tags` and `mask_select` can be specified")
            return self.mask_select
        if self.mask_tags is not None:
            mask_tags = self.mask_tags
            return lambda mask: mask.tags.same_paths(mask_tags)
        return None

    def mask_file(self, image: TaggedImage) -> pathlib.Path | None:
        """
        The file of the loss mask of an image (see `mask_tags`), or `None` if it has none. The union of several masks
        is saved to the dataset's mask store.
        """

        select = self._mask_selector()
        if select is None:
            return None

        masks = [mask for mask in self.dataset.masks_of(image) if select(mask)]
        if not masks:
            return None
        if len(masks) == 1:
            return masks[0].path

        # Note: The masks of a dataset are always in its store, so there is one. The store is content-addressed, so
        # rewriting the manifest doesn't duplicate the file
        store = masks[0].store
        assert store is not None
        union = functools.reduce(operator.add, masks)
        return store.path_of(store.put(union.image))

    def write_files(self, *, dataset: bool = True, config: bool = True) -> None:
        if dataset:
            write_manifest(
                self.dataset,
                self.manifest_path,
                weight=self.image_weight,
                mask=self.mask_file if self._mask_selector() is not None else None,
                overwrite=True,
            )
        if config:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with self.config_path.open("w", encoding="utf-8", newline="\n") as f:
                yaml.safe_dump(self.build(), f, sort_keys=False, allow_unicode=True)

    @config_accessor("config.name")
    def name(self) -> str:
        ...

    @config_accessor("config.process[0].train.steps")
    def steps(self) -> int:
        ...

    @config_accessor("config.process[0].train.batch_size")
    def batch_size(self) -> int:
        ...

    @config_accessor("config.process[0].train.lr")
    def lr(self) -> float:
        ...

    @config_accessor("config.process[0].network.linear")
    def dim(self) -> int:
        ...

    @config_accessor("config.process[0].network.linear_alpha")
    def alpha(self) -> float:
        ...

    @config_accessor("config.process[0].save.save_every")
    def save_every(self) -> int:
        """
        In steps.
        """

    @config_accessor("config.process[0].sample.sample_every")
    def sample_every(self) -> int:
        """
        In steps.
        """

    @config_accessor("config.process[0].datasets[0].resolution")
    def resolution(self) -> list[int]:
        """
        The resolutions to train at (the images are bucketed at each).
        """

    @config_accessor("config.process[0].datasets[0].caption_dropout_rate")
    def caption_dropout(self) -> float:
        """
        The chance of dropping the whole caption.
        """

    @config_accessor("config.process[0].datasets[0].mask_min_value")
    def mask_min_value(self) -> float:
        """
        The fraction of the loss the unmasked (black) areas of the loss masks get, between 0 and 1.
        """

    @config_accessor("config.process[0].datasets[0].invert_mask")
    def invert_mask(self) -> bool:
        """
        Swaps the roles of the masked and the unmasked areas of the loss masks.
        """

    @config_accessor("config.process[0].datasets[0].sdt.tag_dropout")
    def tag_dropout(self) -> float:
        ...

    @config_accessor("config.process[0].datasets[0].sdt.shuffle")
    def shuffle_tags(self) -> bool:
        ...

    @config_accessor("config.process[0].datasets[0].dataset_path")
    def manifest_path(self) -> str:
        ...

    # Note: used to be `training_folder`, but that's handled weirdly
    @config_accessor("config.process[0].save_path")
    def output_dir(self) -> str:
        ...


__all__ = [
    "MANIFEST_FORMAT",
    "MANIFEST_VERSION",
    "write_manifest",
    "AIToolkitConfig",
]

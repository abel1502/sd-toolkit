import typing
import pathlib
import copy
import functools
import operator
import collections
import json
import re
import fnmatch

import attrs
from attrs import define, field
from loguru import logger
from xxhash import xxh3_128_hexdigest
import yaml

from sd_toolkit.tags import TagLike, Tag, TagCategory, TagsLike, Tags, tag_category
from sd_toolkit.image import TaggedImage
from sd_toolkit.masks import Mask
from sd_toolkit.config import Config
from sd_toolkit.training.prompt import strip_weighting, Prompt
from sd_toolkit.training.config.base import TrainedModel, config_accessor, TrainingConfig


MANIFEST_FORMAT: typing.Final[str] = "sdt-manifest"
MANIFEST_VERSION: typing.Final[int] = 1

_MANIFEST_SKIPPED_CATEGORIES: typing.Final[frozenset[str]] = frozenset({"general", "unknown"})


type _ManifestImages = dict[pathlib.Path, str | dict[str, typing.Any]]
"""
The entries of a manifest, with absolute paths (including the ones of the masks).
"""


def _common_directory(paths: typing.Iterable[pathlib.Path]) -> pathlib.Path | None:
    """
    The directory that has all of the files, apart from the ones on other drives than the first one.
    """

    result: pathlib.Path | None = None
    for path in paths:
        if result is None:
            result = path.parent
        elif path.anchor == result.anchor:
            while not path.is_relative_to(result):
                result = result.parent
    return result


def _dump_manifest(
    categories: typing.Mapping[str, str],
    images: _ManifestImages,
    path_str: typing.Callable[[pathlib.Path], str],
    base_path: pathlib.Path | None = None,
) -> str:
    def dump(value: typing.Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    def dump_spec(spec: str | dict[str, typing.Any]) -> str:
        if isinstance(spec, dict) and "mask" in spec:
            spec = spec | {"mask": path_str(spec["mask"])}
        return dump(spec)

    # Note: The same layout as the extension's own `write_manifest`. One image per line: compact, yet still readable and
    # diffable
    base_path_line = f'"base_path": {dump(base_path.as_posix())},\n' if base_path is not None else ""
    lines = ",\n".join(f"{dump(path_str(path))}: {dump_spec(spec)}" for path, spec in images.items())
    return (
        f'{{\n"format": "{MANIFEST_FORMAT}",\n"version": {MANIFEST_VERSION},\n{base_path_line}'
        f'"categories": {dump(dict(sorted(categories.items())))},\n'
        f'"images": {{\n{lines}\n}}\n}}\n'
    )


def _render_manifest(categories: typing.Mapping[str, str], images: _ManifestImages) -> str:
    masks = [spec["mask"] for spec in images.values() if isinstance(spec, dict) and "mask" in spec]
    base_path = _common_directory([*images, *masks])

    def path_str(path: pathlib.Path) -> str:
        assert base_path is not None
        return (path.relative_to(base_path) if path.is_relative_to(base_path) else path).as_posix()

    return _dump_manifest(categories, images, path_str, base_path)


def _read_manifest(path: pathlib.Path) -> tuple[dict[str, str], _ManifestImages]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest["format"], manifest["version"]) != (MANIFEST_FORMAT, MANIFEST_VERSION):
        raise ValueError(f"Unknown manifest format: {manifest['format']!r}, version {manifest['version']!r}")

    base_path = path.resolve().parent / manifest.get("base_path", ".")
    images: _ManifestImages = {}
    for image_path, spec in manifest["images"].items():
        if isinstance(spec, dict) and "mask" in spec:
            spec = spec | {"mask": (base_path / spec["mask"]).resolve()}
        images[(base_path / image_path).resolve()] = spec
    return manifest["categories"], images


def hash_manifest(path: pathlib.Path | str) -> str:
    return xxh3_128_hexdigest(pathlib.Path(path).read_bytes())


def hash_legacy_manifest(path: pathlib.Path | str) -> str:
    """
    What `hash_manifest` would be if the manifest was written before they had a `base_path` (then the paths were relative
    to the manifest), for recognizing the trainings launched back then.
    """

    path = pathlib.Path(path)
    root = path.resolve().parent

    def path_str(path: pathlib.Path) -> str:
        try:
            return path.relative_to(root, walk_up=True).as_posix()
        except ValueError:
            # On another drive
            return path.as_posix()

    return xxh3_128_hexdigest(_dump_manifest(*_read_manifest(path), path_str).encode())


def move_manifest(source: pathlib.Path, dest: pathlib.Path) -> None:
    """
    Moves a manifest, updating it if it was written before they had a `base_path`. The result is the same as if it was
    written there in the first place.
    """

    # Under a temporary name first, so that an interrupted write isn't mistaken for the whole manifest
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(_render_manifest(*_read_manifest(source)), encoding="utf-8", newline="\n")
    tmp.replace(dest)
    source.unlink()


def write_manifest(
    dataset: typing.Iterable[TaggedImage],
    dest: pathlib.Path | str,
    *,
    weight: typing.Callable[[TaggedImage], float] | None = None,
    mask: typing.Callable[[TaggedImage], pathlib.Path | str | None] | None = None,
    with_categories: bool = True,
    overwrite: bool = False,
) -> None:
    """
    Writes a dataset manifest of the sd-toolkit-compat extension of ai-toolkit: a single JSON file with the paths of
    the images (which are referenced in place) and their tags. The paths are relative to its `base_path`, which is the
    absolute path of the directory they're all in, so the manifest itself can be moved freely. See `sdt_compat/manifest.py` in the extension for the
    format.

    :param weight: Computes the sampling weight of an image (within its group, see the extension's `balance` option).
    :param mask: Gives the path of an image's loss mask (white areas get the full loss, black ones the dataset's
        `mask_min_value` of it), or `None` for no mask (the full loss everywhere). See `AIToolkitConfig.mask_file`.
    :param with_categories: Whether to include the tags' categories (`tag_category`), for the `{category: ...}`
        patterns. They're stored by the tag name, so if a name has different categories in different places, the
        first one is used (with a warning).
    """

    dest = pathlib.Path(dest).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"{dest} already exists and overwrite is not specified")

    categories: dict[str, str] = {}
    conflicts: dict[str, set[str]] = {}
    images: _ManifestImages = {}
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

        spec: typing.Any = image.tags.to_hierarchical_str(trailing_comma=False)
        extra: dict[str, typing.Any] = {}
        if weight is not None:
            extra["weight"] = float(weight(image))
        if mask is not None and (mask_path := mask(image)) is not None:
            mask_path = pathlib.Path(mask_path).resolve()
            if not mask_path.is_file():
                raise FileNotFoundError(f"The mask of {path} doesn't exist: {mask_path}")
            extra["mask"] = mask_path
        if extra:
            spec = {"tags": spec, **extra}

        if path in images:
            raise ValueError(f"Duplicate image path {path}")
        images[path] = spec

    for tag, tag_categories in conflicts.items():
        logger.warning(
            f"Tag {tag!r} has conflicting categories {sorted(tag_categories)}, using {categories[tag]!r} in the manifest"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(_render_manifest(categories, images), encoding="utf-8", newline="\n")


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


def read_config(path: pathlib.Path) -> dict[str, typing.Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.load(f, Loader=_YamlLoader)


def write_config(path: pathlib.Path, config: dict[str, typing.Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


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
    # Note: ai-toolkit doesn't parse the weighting syntax, so nothing is escaped, and the weights are dropped
    pos = prompt.pos.to_str(convert_raw=strip_weighting)
    neg = prompt.neg.to_str(convert_raw=strip_weighting)
    for text in (pos, neg):
        # ai-toolkit splits the prompts by "--" anywhere (for the inline options, like `--n`), with no way to escape it
        if "--" in text:
            raise ValueError(f"ai-toolkit's sample prompts can't contain '--': {text!r}")
    if prompt.sampler is not None:
        logger.warning(f"ai-toolkit uses the same sampler for all the samples, ignoring {prompt.sampler=}")
    if prompt.kohya_extra:
        logger.warning(f"Ignoring the sd-scripts options in ai-toolkit's sample prompts: {prompt.kohya_extra}")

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


def _norm(name: str) -> str:
    # The extension treats underscores and spaces as equivalent everywhere
    return name.replace("_", " ")


@define(frozen=True)
class AITKTagPattern:
    """
    A special tag pattern of the sd-toolkit-compat extension, matching tags by their name or their category. The
    literal patterns are just tags (see `AITKTagPatternLike`).
    """

    kind: typing.Literal["re", "glob", "category"]
    value: str

    @classmethod
    def regex(cls, pattern: str) -> AITKTagPattern:
        """
        The tags whose name the regex fully matches.
        """

        re.compile(pattern)  # Validation
        return cls("re", pattern)

    @classmethod
    def glob(cls, pattern: str) -> AITKTagPattern:
        return cls("glob", pattern)

    @classmethod
    def category(cls, category: TagCategory) -> AITKTagPattern:
        """
        The tags of this category (see `tag_category`, and the `categories` of `write_manifest`).
        """

        return cls("category", category)

    def matches(self, tag: Tag) -> bool:
        match self.kind:
            case "re":
                return bool(re.fullmatch(self.value, tag.tag) or re.fullmatch(self.value, _norm(tag.tag)))
            case "glob":
                return fnmatch.fnmatchcase(_norm(tag.tag), _norm(self.value))
            case "category":
                return tag_category.of(tag) == self.value
            case _:
                typing.assert_never(self.kind)

    def to_config(self) -> dict[str, str]:
        return {self.kind: self.value}


type AITKTagPatternLike = AITKTagPattern | TagLike
"""
A special pattern, or a literal tag: a flat tag matches the tags of this name anywhere in the hierarchy, and a nested
one the tag with exactly this path. Strings follow the extension's rule: a tag name, unless it contains `::` or
starts with a quote, in which case it's in the captions' syntax (`"a::b"` is a path, `'"a::b"'` a tag name).
"""


def _cast_pattern(pattern: AITKTagPatternLike) -> AITKTagPattern | Tag:
    if isinstance(pattern, str):
        stripped = pattern.strip()
        if "::" in stripped or stripped.startswith('"'):
            tags = list(Tags.parse_hierarchical(stripped))
            if len(tags) != 1:
                raise ValueError(f"Expected a single tag or a tag path, got {pattern!r}")
            return tags[0]
        return Tag(stripped)
    if isinstance(pattern, AITKTagPattern):
        return pattern
    return Tag.cast(pattern)


def _cast_patterns(patterns: AITKTagPatternLike | typing.Iterable[AITKTagPatternLike]) -> list[AITKTagPattern | Tag]:
    # Note: A tuple is a tag path, not a collection of patterns
    if isinstance(patterns, (AITKTagPattern, Tag, str, tuple)):
        patterns = [patterns]
    return [_cast_pattern(pattern) for pattern in patterns]


def _pattern_matches(pattern: AITKTagPattern | Tag, tag: Tag) -> bool:
    if isinstance(pattern, AITKTagPattern):
        return pattern.matches(tag)
    if pattern.is_flat():
        return _norm(tag.tag) == _norm(pattern.tag)
    return tuple(map(_norm, tag.path)) == tuple(map(_norm, pattern.path))


def _pattern_config(pattern: AITKTagPattern | Tag) -> str | dict[str, str]:
    return pattern.to_config() if isinstance(pattern, AITKTagPattern) else _tag_pattern(pattern)


def _tags_config(tags: Tags) -> str:
    # Note: The extension reads these with its `Tags.parse`, which only picks the hierarchical syntax (the one that
    # quotes) if there are braces or `::`, and the plain one has no quoting
    if all(tag.is_flat() for tag in tags):
        return tags.to_plain(trailing_comma=False)
    return tags.to_hierarchical_str(trailing_comma=False)


@define()
class AITKTrigger:
    """
    A trigger of a `Concept`, with its own `preserve_as`.
    """

    match: AITKTagPattern | Tag = field(converter=_cast_pattern)
    preserve_as: Tags | None = field(default=None, converter=attrs.converters.optional(Tags.cast))
    """
    Overrides the concept's `Concept.preserve_as` for this trigger.
    """

    def to_config(self) -> str | dict[str, typing.Any]:
        if self.preserve_as is None:
            return _pattern_config(self.match)
        return {"match": _pattern_config(self.match), "preserve_as": _tags_config(self.preserve_as)}


def _cast_triggers(triggers: AITKTrigger | AITKTagPatternLike | typing.Iterable[AITKTrigger | AITKTagPatternLike]) -> list[AITKTrigger]:
    if isinstance(triggers, (AITKTrigger, AITKTagPattern, Tag, str, tuple)):
        triggers = [triggers]
    return [trigger if isinstance(trigger, AITKTrigger) else AITKTrigger(trigger) for trigger in triggers]


@define()
class AITKConcept:
    """
    Something the LoRA teaches (a character, an outfit, a style...), for the sd-toolkit-compat extension: one or more
    triggers (tags or patterns), and the tags describing it (traits). See the extension's README for the details,
    notably on Differential Output Preservation (`AIToolkitConfig.diff_output_preservation`), which is what concepts
    are mostly for.

    E.g. `Concept("miku", "hatsune miku", traits=["aqua hair", "twintails"])`,
    `Concept("style", TagPattern.category("artist"))`.
    """

    name: str
    triggers: list[AITKTrigger] = field(converter=_cast_triggers)
    """
    The concept is present in a caption if any of them is. A single trigger or pattern can be passed as is.
    """
    traits: list[AITKTagPattern | Tag] = field(factory=list, converter=_cast_patterns)
    """
    Matched by name anywhere in the caption (as subtags of the triggers or not). See `infer_traits`.
    """
    preserve_as: Tags = field(factory=Tags, converter=Tags.cast)
    """
    What the triggers become in the preservation caption. Empty drops them (their subtags move up a level).
    """
    protect_triggers: bool = True
    protect_traits: bool = False
    """
    Protect the traits in the captions where the concept is present.
    """
    trait_dropout: float | None = None
    """
    The dropout rate of the traits in the captions where the concept is present (overriding the general rules).
    """
    preserve_traits: bool = True
    """
    Keep the traits in the preservation caption, rather than dropping them along with the triggers.
    """

    def __attrs_post_init__(self) -> None:
        if not self.triggers:
            raise ValueError(f"Concept {self.name!r} has no triggers")
        if self.protect_traits and self.trait_dropout is not None:
            raise ValueError(f"Concept {self.name!r}: protect_traits and trait_dropout are mutually exclusive")

    def is_trigger(self, tag: Tag) -> bool:
        return any(_pattern_matches(trigger.match, tag) for trigger in self.triggers)

    def is_trait(self, tag: Tag) -> bool:
        return any(_pattern_matches(trait, tag) for trait in self.traits)

    def present_in(self, tags: Tags) -> bool:
        return any(self.is_trigger(tag) for tag in tags)

    def infer_traits(self, dataset: typing.Iterable[TaggedImage], *, min_share: float = 0.25) -> list[Tag]:
        """
        Suggests traits: the subtags of the triggers (in the hierarchical captions) that are in at least `min_share`
        of the images where the concept is present, most frequent first. Other than the triggers and the current
        traits. E.g. `concept.traits += concept.infer_traits(dataset)`.
        """

        counts = collections.Counter[str]()
        names: dict[str, str] = {}
        present = 0
        for image in dataset:
            triggers = [tag for tag in image.tags if self.is_trigger(tag)]
            if not triggers:
                continue
            present += 1

            image_traits: set[str] = set()
            for tag in image.tags:
                if self.is_trigger(tag) or self.is_trait(tag):
                    continue
                if any(tag.is_child_of(trigger) and tag.path != trigger.path for trigger in triggers):
                    image_traits.add(key := _norm(tag.tag))
                    names.setdefault(key, tag.tag)
            counts.update(image_traits)

        return [Tag(names[key]) for key, count in counts.most_common() if count >= min_share * present]

    def to_config(self) -> dict[str, typing.Any]:
        result: dict[str, typing.Any] = dict(
            name=self.name,
            triggers=[trigger.to_config() for trigger in self.triggers],
        )
        # The defaults are left out, for readability
        if self.traits:
            result["traits"] = [_pattern_config(trait) for trait in self.traits]
        if self.preserve_as:
            result["preserve_as"] = _tags_config(self.preserve_as)
        if not self.protect_triggers:
            result["protect_triggers"] = False
        if self.protect_traits:
            result["protect_traits"] = True
        if self.trait_dropout is not None:
            result["trait_dropout"] = self.trait_dropout
        if not self.preserve_traits:
            result["preserve_traits"] = False
        return result


@define(frozen=True)
class AITKPaths:
    """
    The files of a training.
    """

    config: pathlib.Path
    manifest: pathlib.Path
    output: pathlib.Path

    @property
    def latent_cache(self) -> pathlib.Path:
        """
        Made by the extension next to the manifest, if `cache_latents_to_disk` is on.
        """

        return self.manifest.parent / "_latent_cache"

    @classmethod
    def in_directory(cls, path: pathlib.Path | str) -> AITKPaths:
        path = pathlib.Path(path).resolve()
        # The outputs go into a subdirectory
        return cls(config=path / "config.yaml", manifest=path / "manifest.json", output=path / "run")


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

    What the LoRA teaches can be described with `concepts` (generalizing the single trigger), e.g. for DOP.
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
    concepts: list[AITKConcept] = field(factory=list, kw_only=True)
    """
    Written to the process-level `sdt.concepts` (unless empty, which leaves the preset's).
    """

    @classmethod
    def _read_config_file(cls, path: pathlib.Path) -> dict[str, typing.Any]:
        return read_config(path)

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
        paths = AITKPaths.in_directory(path)
        self.config_path = paths.config
        self.manifest_path = paths.manifest.as_posix()
        self.output_dir = paths.output.as_posix()

    def build(self) -> dict[str, typing.Any]:
        """
        The contents of the config file: `raw` with the protected tags and the sample prompts filled in. Unless the
        preset says otherwise, the loss log is turned on (see `AITKRun.metrics`).
        """

        result = copy.deepcopy(self.raw)
        if self.concepts:
            result["config.process[0].sdt.concepts"] = self._concepts_config()
        result["config.process[0].datasets[0].sdt.protected_tags"] = [_tag_pattern(tag) for tag in self.protected_tags]
        result["config.process[0].sample.samples"] = [_sample_item(prompt) for prompt in self.sample_prompts]
        logging = {"log_every": 1, "use_ui_logger": True} | (result.get("config.process[0].logging") or {})
        if logging.get("use_wandb"):
            # Only one of them is used, and this one has priority
            logging["use_ui_logger"] = False
        result["config.process[0].logging"] = logging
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

    def _concepts_config(self) -> list[dict[str, typing.Any]]:
        names = [concept.name for concept in self.concepts]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate concept names: {names}")

        for concept in self.concepts:
            if not any(concept.present_in(image.tags) for image in self.dataset):
                logger.warning(f"The triggers of concept {concept.name!r} aren't in any of the captions")

        return [concept.to_config() for concept in self.concepts]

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
            write_config(self.config_path, self.build())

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

    @config_accessor("config.process[0].train.diff_output_preservation")
    def diff_output_preservation(self) -> bool:
        """
        Differential Output Preservation: also trains the LoRA to leave the captions without the triggers alone
        (with the triggers replaced as described by the `concepts`).
        """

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
    @config_accessor("config.process[0].save_root")
    def output_dir(self) -> str:
        ...


__all__ = [
    "MANIFEST_FORMAT",
    "MANIFEST_VERSION",
    "hash_manifest",
    "hash_legacy_manifest",
    "move_manifest",
    "write_manifest",
    "read_config",
    "write_config",
    "AITKTagPattern",
    "AITKTagPatternLike",
    "AITKTrigger",
    "AITKConcept",
    "AITKPaths",
    "AIToolkitConfig",
]

import typing
import pathlib
import abc
import copy
import re

from attrs import define, field
from benedict import benedict

from sd_toolkit.tags import Tags, TagsLike
from sd_toolkit.dataset import Dataset
from sd_toolkit.config import Config
from sd_toolkit.training.prompt import Prompt


type TrainedModel = typing.Literal["anima"]
"""
The base models supported for training.
"""
type LoraType = typing.Literal["character", "style", "concept"]


def check_model(model: str) -> None:
    if model not in typing.get_args(TrainedModel.__value__):
        raise ValueError(f"Unknown model {model!r} (expected one of {typing.get_args(TrainedModel.__value__)})")


def check_lora_type(lora_type: str) -> None:
    if lora_type not in typing.get_args(LoraType.__value__):
        raise ValueError(f"Unknown LoRA type {lora_type!r} (expected one of {typing.get_args(LoraType.__value__)})")


def config_accessor[T](
    keypath: str,
) -> typing.Callable[[typing.Callable[[typing.Any], T]], property]:
    """
    Makes a property reading and writing `TrainingConfig.raw[keypath]` (a benedict keypath, e.g. `"a.b[0].c"`). The
    decorated function is only there for its name and type annotation.
    """

    return lambda f: property(
        lambda self: self.raw[keypath],
        lambda self, value: self.raw.set(keypath, value),
        doc=f.__doc__,
    )


@define()
class TrainingConfig(abc.ABC):
    """
    The configuration of a LoRA training run for some trainer (see the subclasses). It's made from a preset (a config
    file of the trainer, in `Config.training_config_presets_path / PRESET_SUBDIR`), with the parts that differ between
    runs (the paths, the name, the length...) filled in from code. The common parameters are exposed as properties,
    the rest can be changed in `raw`.

    Usage: `from_preset`, then tweak as needed, then `select_directory` and `write_files`.
    """

    PRESET_SUBDIR: typing.ClassVar[str]
    PRESET_SUFFIX: typing.ClassVar[str]

    dataset: Dataset
    raw: benedict = field(converter=benedict)
    """
    The contents of the trainer's config file, apart from what's filled in when writing it (which depends on the
    trainer).
    """
    protected_tags: Tags
    sample_prompts: list[Prompt]
    config_path: pathlib.Path | None = None

    @classmethod
    def from_preset(
        cls,
        name: str,
        dataset: Dataset,
        preset_name: str,
        trigger: str,
        *,
        model: TrainedModel,
        lora_type: LoraType,
        extra_protected: TagsLike = "",
        sample_prompts: list[Prompt] | None = None,
        desired_steps: int = 2000,
        **kwargs: typing.Any,
    ) -> typing.Self:
        """
        :param preset_name: The name of a config file in `Config.training_config_presets_path / PRESET_SUBDIR`
            (without the extension).
        :param model: The base model (its paths are taken from `Config`).
        :param lora_type: What the LoRA is for.
        :param sample_prompts: Defaults to the one made by `Config.make_sample_prompt`. To tweak it, make it with
            the same function first, e.g.
            `[Config.get().make_sample_prompt(model, lora_type, trigger).apply(lambda p: p.pos.add("extra", "outdoors"))]`.
        :param desired_steps: See `set_steps`.
        :param kwargs: The subclass's own fields (e.g. `AIToolkitConfig.mask_tags`).
        """

        check_model(model)
        check_lora_type(lora_type)

        cfg = Config.get()

        assert not re.search(r"[\/\\]|\.\.", preset_name)
        presets_path = cfg.training_config_presets_path
        if presets_path is None:
            raise RuntimeError("Config.training_config_presets_path is not set")
        preset_file = presets_path / cls.PRESET_SUBDIR / f"{preset_name}{cls.PRESET_SUFFIX}"

        if not preset_file.exists():
            raise RuntimeError(f"Preset {preset_file} not found")

        if sample_prompts is None:
            sample_prompts = [cfg.make_sample_prompt(model, lora_type, trigger)]

        result = cls(
            dataset=dataset,
            raw=cls._read_config_file(preset_file),
            protected_tags=Tags.cast(trigger).add(extra_protected),
            sample_prompts=sample_prompts,
            **kwargs,
        )

        result._apply_model(model, cfg)
        result.name = name
        result.set_steps(desired_steps)

        return result

    def clone(self, *, clone_dataset: bool = False) -> typing.Self:
        """
        Returns an independent copy of this config. The paths stay the same, so call `select_directory` on the copy
        before writing it, unless it's meant to overwrite the original's files.

        :param clone_dataset: Whether to clone the dataset too. If `False`, it's shared with the original (so changes
            to it will reflect on both configs).
        """

        dataset = self.dataset.clone() if clone_dataset else self.dataset
        # Note: The memo makes deepcopy use this dataset instead of copying it by itself
        return copy.deepcopy(self, {id(self.dataset): dataset})

    @classmethod
    @abc.abstractmethod
    def _read_config_file(cls, path: pathlib.Path) -> dict[str, typing.Any]:
        ...

    @abc.abstractmethod
    def _apply_model(self, model: TrainedModel, cfg: Config) -> None:
        """
        Sets the paths of the base model (and whatever else is specific to it).
        """

    @abc.abstractmethod
    def set_steps(self, desired_steps: int) -> None:
        """
        Sets the length of the training to (about) this many steps.
        """

    @abc.abstractmethod
    def select_directory(self, path: pathlib.Path | str) -> None:
        """
        Sets the paths of all the files of the run (the config, the dataset, the outputs...) to be in this directory.
        """

    @abc.abstractmethod
    def write_files(self, *, dataset: bool = True, config: bool = True) -> None:
        """
        Writes out the files of the run (after `select_directory`), overwriting them.

        :param dataset: The dataset, in whatever form the trainer takes it.
        :param config: The config file (and the others it refers to).
        """

    # Note: The common parameters, implemented by the subclasses with `config_accessor` (or as regular properties)

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """
        The name of the output LoRA.
        """

    @name.setter
    @abc.abstractmethod
    def name(self, value: str) -> None:
        ...

    @property
    @abc.abstractmethod
    def batch_size(self) -> int:
        ...

    @batch_size.setter
    @abc.abstractmethod
    def batch_size(self, value: int) -> None:
        ...

    @property
    @abc.abstractmethod
    def dim(self) -> int:
        """
        The network's rank.
        """

    @dim.setter
    @abc.abstractmethod
    def dim(self, value: int) -> None:
        ...

    @property
    @abc.abstractmethod
    def alpha(self) -> float:
        ...

    @alpha.setter
    @abc.abstractmethod
    def alpha(self, value: float) -> None:
        ...

    @property
    @abc.abstractmethod
    def tag_dropout(self) -> float:
        """
        The chance of dropping each (unprotected) tag from a caption.
        """

    @tag_dropout.setter
    @abc.abstractmethod
    def tag_dropout(self, value: float) -> None:
        ...

    @property
    @abc.abstractmethod
    def shuffle_tags(self) -> bool:
        ...

    @shuffle_tags.setter
    @abc.abstractmethod
    def shuffle_tags(self, value: bool) -> None:
        ...


__all__ = [
    "TrainedModel",
    "LoraType",
    "check_model",
    "check_lora_type",
    "config_accessor",
    "TrainingConfig",
]

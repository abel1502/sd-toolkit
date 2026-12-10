import typing
import pathlib
import math

from attrs import define
from loguru import logger
import tomlkit

from sd_toolkit.config import Config
from sd_toolkit.training.config.base import TrainedModel, config_accessor, TrainingConfig
from sd_toolkit.naming_strategy import FlatNaming


@define()
class LoraEasyTrainingConfig(TrainingConfig):
    """
    A config for [LoRA_Easy_Training_Scripts](https://github.com/derrian-distro/LoRA_Easy_Training_Scripts) (a TOML
    file, as saved by its UI). The dataset is written out as a directory of images and captions.
    """

    PRESET_SUBDIR: typing.ClassVar[str] = "lora_easy_training_scripts"
    PRESET_SUFFIX: typing.ClassVar[str] = ".toml"

    @classmethod
    def _read_config_file(cls, path: pathlib.Path) -> dict[str, typing.Any]:
        with path.open("rb") as f:
            # TODO: Perhaps preserve the original object for the formatting?
            return tomlkit.load(f).value

    def _apply_model(self, model: TrainedModel, cfg: Config) -> None:
        match model:
            case "anima":
                self.raw["general_args.args.pretrained_model_name_or_path"] = cfg.anima_model.as_posix()
                self.raw["anima_args.args.pretrained_model_name_or_path"] = cfg.anima_model.as_posix()
                if cfg.anima_te is not None:
                    self.raw["anima_args.args.qwen3"] = cfg.anima_te.as_posix()
                if cfg.anima_vae is not None:
                    self.raw["anima_args.args.vae"] = cfg.anima_vae.as_posix()

    def set_steps(self, desired_steps: int) -> None:
        """
        Sets `num_repeats` so that the training (of `epochs` epochs) takes at least this many steps.
        """

        dataset_size = len(self.dataset)
        epochs = self.epochs
        batch_size = self.batch_size

        num_repeats = max(1, math.ceil((desired_steps * batch_size) / (dataset_size * epochs)))
        actual_steps = math.ceil(dataset_size * epochs * num_repeats / batch_size)

        logger.info(f"Inferred {num_repeats=}, resulting in {actual_steps} steps at epoch {epochs}")
        self.num_repeats = num_repeats

    # TODO: accept run_subname or something?
    def select_directory(self, path: pathlib.Path | str) -> None:
        path = pathlib.Path(path).resolve()

        self.config_path = path / "config.toml"
        self.image_dir = (path / "dataset").as_posix()
        self.protected_tags_file = (path / "protected_tags.txt").as_posix()
        self.sample_prompts_file = (path / "sample_prompts.txt").as_posix()
        self.output_dir = self.tag_file_location = self.save_toml_location = (path / "run").as_posix()
        self.logging_dir = (path / "run/log").as_posix()

    # TODO: Support non-overwrite?
    def write_files(
        self,
        *,
        dataset: bool = True,
        config: bool = True,
        protected_tags: bool = True,
        sample_prompts: bool = True,
    ) -> None:
        if dataset:
            self.dataset.write_raw(self.image_dir, naming_strategy=FlatNaming(), overwrite=True)
        if config:
            with self.config_path.open("w", encoding="utf-8", newline="\n") as f:
                tomlkit.dump(self.raw, f)
        if protected_tags:
            pathlib.Path(self.protected_tags_file).write_text(self.protected_tags.to_plain(trailing_comma=False), encoding="utf-8")
        if sample_prompts:
            pathlib.Path(self.sample_prompts_file).write_text(
                "\n".join(prompt.to_kohya() for prompt in self.sample_prompts),
                encoding="utf-8",
            )

    @config_accessor("saving_args.args.output_name")
    def name(self) -> str:
        ...

    @config_accessor("general_args.args.max_train_epochs")
    def epochs(self) -> int:
        ...

    @config_accessor("subsets[0].num_repeats")
    def num_repeats(self) -> int:
        ...

    @config_accessor("subsets[0].caption_tag_dropout_rate")
    def tag_dropout(self) -> float:
        ...

    @config_accessor("subsets[0].shuffle_caption")
    def shuffle_tags(self) -> bool:
        ...

    @config_accessor("network_args.args.network_dim")
    def dim(self) -> int:
        ...

    @config_accessor("network_args.args.network_alpha")
    def alpha(self) -> float:
        ...

    @config_accessor("general_args.dataset_args.batch_size")
    def batch_size(self) -> int:
        ...

    @config_accessor("general_args.dataset_args.resolution")
    def resolution(self) -> int:
        ...

    @config_accessor("subsets[0].image_dir")
    def image_dir(self) -> str:
        ...

    @config_accessor("general_args.args.protected_tags_file")
    def protected_tags_file(self) -> str:
        ...

    @config_accessor("sample_args.args.sample_prompts")
    def sample_prompts_file(self) -> str:
        ...

    @config_accessor("saving_args.args.output_dir")
    def output_dir(self) -> str:
        ...

    @config_accessor("saving_args.args.tag_file_location")
    def tag_file_location(self) -> str:
        ...

    @config_accessor("saving_args.args.save_toml_location")
    def save_toml_location(self) -> str:
        ...

    @config_accessor("logging_args.args.logging_dir")
    def logging_dir(self) -> str:
        ...


__all__ = [
    "LoraEasyTrainingConfig",
]

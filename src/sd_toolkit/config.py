import typing
import pathlib
import importlib
import importlib.util
import inspect
import datetime

import platformdirs
from loguru import logger
from PIL import Image

from sd_toolkit.servers import ServerConfig
if typing.TYPE_CHECKING:
    from sd_toolkit.tag_database import DanbooruTagDatabase
    from sd_toolkit.training import Prompt, TrainedModel, LoraType
    from sd_toolkit.training.lora_file import TagFilter


class Config:
    """
    This class should be extended by the user in ~/.sd_toolkit/config.py in order to specify the confidential configuration for sd_toolkit.
    """
    
    CONFIG_DIR = pathlib.Path("~/.sd_toolkit").expanduser()
    CONFIG_FILE = CONFIG_DIR / "config.py"
    
    _cached_config: typing.ClassVar[Config | None] = None
    
    @staticmethod
    def get() -> Config:
        if Config._cached_config is None:
            Config.reload()
        
        return Config._cached_config
    
    @staticmethod
    def reload() -> None:
        if not Config.CONFIG_FILE.exists():
            logger.info(f"User configuration file {Config.CONFIG_FILE} not found. Using a dummy default config.")
            Config._cached_config = Config()
            Config._cached_config._apply()
            return
        
        spec = importlib.util.spec_from_file_location("<sd_toolkit user config>", Config.CONFIG_FILE)
        module = importlib.util.module_from_spec(spec)
        
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            raise RuntimeError(f"Failed to load user configuration file {Config.CONFIG_FILE}") from e
        
        if not hasattr(module, "UserConfig"):
            raise RuntimeError(f"User configuration file {Config.CONFIG_FILE} does not define a UserConfig class")
        
        UserConfig: typing.Type[Config] = module.UserConfig
        if not issubclass(UserConfig, Config):
            raise RuntimeError(f"UserConfig class defined in {Config.CONFIG_FILE} is not a subclass of Config")
        
        Config._cached_config = UserConfig()
        Config._cached_config._apply()
    
    def _apply(self) -> None:
        # Global settings of the libraries
        
        # Note: PIL only warns about images above the limit, and refuses the ones above twice the limit
        limit = self.max_image_pixels
        Image.MAX_IMAGE_PIXELS = None if limit is None else limit // 2
    
    def __init__(self) -> None:
        pass
    
    def _fail(self, target: str | None = None) -> typing.NoReturn:
        if target is None:
            target = inspect.currentframe().f_back.f_code.co_name
        
        raise ValueError(f"{target!r} is not defined in the user configuration file ({Config.CONFIG_FILE})")
    
    @property
    def bdtm_ai_api_location(self) -> pathlib.Path:
        self._fail()
    
    @property
    def anima_model(self) -> pathlib.Path:
        self._fail()
    
    @property
    def anima_vae(self) -> pathlib.Path | None:
        self._fail()
    
    @property
    def anima_te(self) -> pathlib.Path | None:
        self._fail()
    
    @property
    def training_config_presets_path(self) -> pathlib.Path | None:
        """
        The presets of `TrainingConfig.from_preset`, in a subdirectory per trainer (e.g.
        `lora_easy_training_scripts/anima_lora_1.toml`, `ai_toolkit/anima_lora_1.yaml`).
        """

        return self.CONFIG_DIR / "presets"
    
    @property
    def workspace_template_path(self) -> pathlib.Path:
        """
        The template `sdt init` creates LoRA workspaces from (see its help for the layout).
        """

        return self.CONFIG_DIR / "workspace_template"

    @property
    def workspace_venv(self) -> pathlib.Path | None:
        """
        The virtual environment `sdt init` sets up the workspaces with when none is given. `None` means the one
        `sdt` is running from.
        """

        return None

    def make_sample_prompt(self, model: TrainedModel, lora_type: LoraType, trigger: str) -> Prompt:
        """
        The default sample prompt used when training a LoRA. Further chunks can be added to the result (see
        `PromptChunks`), but it's recommended to keep the names of these: `"quality"` and `"trigger"` in `pos`,
        `"quality"` in `neg`.
        
        :param model: The base model.
        :param lora_type: What the LoRA is for.
        :param trigger: The trigger tag(s). Note that it's escaped as needed (see `Prompt.to_kohya`).
        """
        
        # Imported here because `sd_toolkit.training` imports this module
        from sd_toolkit.training import Prompt, check_model, check_lora_type
        
        check_model(model)
        check_lora_type(lora_type)
        
        return Prompt(
            pos=dict(quality="masterpiece, best quality", trigger=trigger),
            neg=dict(quality="lowres, worst quality, low quality"),
            width=1024,
            height=1024,
            seed=123,
            steps=32,
            cfg_scale=4.0,
        )
    
    @property
    def ai_toolkit_server(self) -> ServerConfig:
        """
        The UI server of ai-toolkit, used by `AITKServer` to run the training jobs, e.g.
        `ServerConfig("http://127.0.0.1:8675")`. See `ServerConfig` for how to have it started automatically. If it's
        protected with `AI_TOOLKIT_AUTH`, that's the `auth`.
        """

        self._fail()

    @property
    def forge_server(self) -> ServerConfig:
        """
        The Forge (or a compatible) web UI, used by `ForgeServer` to generate the previews of LoRAs. It must be started
        with `--api`, on the same machine. E.g. `ServerConfig("http://127.0.0.1:7860")`.
        """

        self._fail()

    @property
    def forge_staging_dir(self) -> pathlib.Path:
        """
        Where the LoRAs that Forge can't see are temporarily put to generate their previews. It must be one of the
        directories Forge looks for LoRAs in, or inside of one (more can be added with its `--lora-dirs` argument).
        Preferably on the same drive as the trainings, since then the files don't have to be copied.
        """

        self._fail()

    @property
    def lora_deploy_dir(self) -> pathlib.Path:
        """
        The directory that the relative paths given to `LoraFiles.deploy` are inside of.
        """

        self._fail()

    @property
    def lora_prune_tags_filter(self) -> TagFilter:
        """
        The tags `sdt lora prune-tags` keeps when no selection is given on the command line,
        e.g. `TagFilter(["@*"], mode="glob", keep=True)`.
        """

        self._fail()

    @property
    def huggingface_token(self) -> str | None:
        """
        The Hugging Face access token, used e.g. by `sdt lora publish-hf` (needs write access). `None` means the
        token huggingface_hub finds on its own (the `HF_TOKEN` environment variable, or `hf auth login`).
        """

        return None

    @property
    def huggingface_lora_repo(self) -> str:
        """
        The Hugging Face repository `sdt lora publish-hf` uploads to when none is given, e.g. `"username/loras"`.
        """

        self._fail()

    # TODO: Support loading the database from Hugging Face (by default), and upload ours there (built from an assortment of available datasets)
    @property
    def danbooru_tag_database(self) -> DanbooruTagDatabase:
        """
        The knowledge about danbooru tags (categories, aliases, series...), used e.g. by `Tags.infer_categories`.
        Typically `DanbooruTagDatabase(self.CONFIG_DIR / "data" / "danbooru_tag_database.parquet")`, cached (with
        `functools.cached_property`), so that the file is only loaded once.
        """
        
        self._fail()
    
    @property
    def video_preview_size_limit(self) -> int | None:
        """
        Videos larger than this (in bytes) aren't sent to the widgets unless requested (by pressing play):
        only their first frame is shown until then. `None` means no limit. Defaults to 32MB
        """
        
        return 32 << 20
    
    @property
    def thumbnail_cache_dir(self) -> pathlib.Path | None:
        """
        Where the widgets cache the thumbnails of the grid view (see `ThumbnailCache`). `None` disables the
        on-disk cache. Defaults to a directory in the user cache directory of the OS.
        """
        
        return platformdirs.user_cache_path("sd_toolkit", appauthor=False) / "thumbnails"
    
    @property
    def thumbnail_cache_max_age(self) -> datetime.timedelta | None:
        """
        Cached thumbnails that weren't used for this long are removed automatically. `None` means never.
        Defaults to 60 days.
        """
        
        return datetime.timedelta(days=60)
    
    @property
    def thumbnail_cache_max_size(self) -> int | None:
        """
        The least recently used thumbnails are removed automatically to keep the cache under this size (in bytes).
        `None` means no limit. Defaults to 1GB.
        """
        
        return 1 << 30
    
    @property
    def max_image_pixels(self) -> int | None:
        """
        Images with more pixels than this are refused (as potential decompression bombs). `None` means no limit.
        Defaults to 2^30 (e.g. 32768×32768), much more than PIL's own default.
        """
        
        return 1 << 30
    
    @property
    def image_viewer_command(self) -> list[str] | None:
        """
        The command used to open images for viewing (the path is appended as the last argument).
        `None` means the OS default viewer.
        """
        
        return None
    
    @property
    def image_editor_command(self) -> list[str] | None:
        """
        The command used to open images for editing (the path is appended as the last argument),
        e.g. `[r"C:\\Program Files\\Krita (x64)\\bin\\krita.exe"]`. `None` means the OS default editor.
        """
        
        return None


__all__ = [
    "Config",
]

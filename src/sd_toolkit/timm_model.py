"""
Loading and running `timm` models (e.g. for embeddings and autotagging). Requires the `torch` extra, which
is only imported when a model is loaded.

Loaded models are shared: all the users of a model on the same device (e.g. a WD tagger used both by
`ClassifierAutotagger` and by a `TimmEmbedding`) use the same weights, kept by `TimmModel`. See
`TimmModel.loaded_models` for what's loaded, and `TimmModel.unload_model` and `TimmModel.unload_all` for
freeing the memory: models are loaded again automatically when they're needed.

Models that `timm` can't load by itself (e.g. with another architecture, or weights in another format) can be
registered with `TimmModel.register`, and are then used like the others.
"""

import typing
import gc

from attrs import define, field
from PIL import Image
from loguru import logger
if typing.TYPE_CHECKING:
    # Note: Only imported for the annotations, since torch is an optional dependency
    import torch


def resolve_device(device: str | None) -> torch.device:
    """
    :param device: A PyTorch device string such as `"cuda"` or `"cpu"`. `None` selects CUDA if it's available.
    """
    
    import torch
    
    result = torch.device(device if device is not None else "cuda" if torch.cuda.is_available() else "cpu")
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return result


def pad_to_square(image: Image.Image, color: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    side = max(image.size)
    result = Image.new("RGB", (side, side), color)
    result.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return result


def empty_cuda_cache() -> None:
    """
    Releases the cached GPU memory (call after dropping the references to the models).
    """
    
    import torch
    
    # Note: In case the models are only referenced by garbage cycles, which would keep their memory allocated
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@define
class TimmOutput:
    embeddings: torch.Tensor
    """
    The pooled features, before the classification head. `(batch, features)`, float32.
    """
    logits: torch.Tensor
    """
    The outputs of the classification head. `(batch, classes)`, float32.
    """


@define(eq=False, repr=False)
class _Weights:
    model: torch.nn.Module
    data_config: dict[str, typing.Any]
    device: torch.device
    pad_color: tuple[int, int, int]


@define(frozen=True)
class LoadedModel:
    """
    A model loaded by `TimmModel` (see `TimmModel.loaded_models`).
    """
    
    name: str
    device: str
    size: int
    """
    The size of the weights, in bytes.
    """
    
    def __repr__(self) -> str:
        return f"<{self.name} on {self.device}, {self.size / 2**20:,.0f} MiB>"


@define(eq=False, repr=False)
class TimmModel:
    """
    A model with its preprocessing. Get one with `load`.
    
    The weights themselves are kept in a registry shared by all the instances (see the module documentation),
    and loaded again when needed after being unloaded.
    """
    
    REPO_ID_WD_CANARY: typing.ClassVar[str] = "ashen-sensored/wd-eva02-tagger-2026-canary"
    REPO_ID_WD_V3: typing.ClassVar[str] = "SmilingWolf/wd-eva02-large-tagger-v3"
    
    _loaded: typing.ClassVar[dict[tuple[str, str], _Weights]] = {}
    """
    By model name and device.
    """
    _creators: typing.ClassVar[dict[str, typing.Callable[[], torch.nn.Module]]] = {}
    
    name: str
    device: torch.device
    pad: bool
    """
    Whether the images are padded to squares (with white, unless the model has a `pad_color`, see `register`)
    before the model's own preprocessing. Otherwise the preprocessing usually crops the center, dropping the
    edges of tall or wide images.
    """
    bgr: bool
    """
    Whether the model expects BGR inputs (the WD taggers do).
    """
    _transform: typing.Callable[[Image.Image], torch.Tensor] | None = field(default=None, init=False)
    
    @classmethod
    def load(
        cls,
        name: str,
        *,
        device: str | None = None,
        pad: bool = True,
        bgr: bool = False,
    ) -> TimmModel:
        """
        Loads the model, unless it's already loaded on the same device.
        
        :param name: A `timm` model name, e.g. `"vit_base_patch14_reg4_dinov2.lvd142m"` or
            `"hf_hub:SmilingWolf/wd-eva02-large-tagger-v3"` (optionally with `@revision`).
        :param device: See `resolve_device`.
        """
        
        result = cls(name=name, device=resolve_device(device), pad=pad, bgr=bgr)
        result._weights()
        return result
    
    @classmethod
    def register(cls, name: str, create: typing.Callable[[], torch.nn.Module]) -> None:
        """
        Makes `load` use `create` for the model `name`, instead of `timm.create_model(name, pretrained=True)`.
        
        :param create: Returns the model with its weights, which must be like `timm`'s: with `forward_features`
            and `forward_head(features, pre_logits=...)`, and a `pretrained_cfg` for the preprocessing (see
            `timm.data.resolve_model_data_config`). It may also have a `pad_color` (RGB, see `pad`).
        """
        
        cls._creators[name] = create
    
    @classmethod
    def loaded_models(cls) -> list[LoadedModel]:
        return [
            LoadedModel(
                name=name,
                device=device,
                size=sum(tensor.numel() * tensor.element_size() for tensor in (*weights.model.parameters(), *weights.model.buffers())),
            )
            for (name, device), weights in cls._loaded.items()
        ]
    
    @classmethod
    def unload_model(cls, name: str, device: str | None = None) -> None:
        """
        Frees the memory of the model (on `device`, or on all the devices). It's loaded again when needed.
        """
        
        keys = [key for key in cls._loaded if key[0] == name and (device is None or key[1] == str(resolve_device(device)))]
        for key in keys:
            del cls._loaded[key]
        if keys:
            empty_cuda_cache()
    
    @classmethod
    def unload_all(cls) -> None:
        cls._loaded.clear()
        empty_cuda_cache()
    
    def _weights(self) -> _Weights:
        key = (self.name, str(self.device))
        weights = self._loaded.get(key)
        if weights is None:
            import timm
            import timm.data
            # Registers the creators of the built-in taggers, since `sd_toolkit` loads it lazily
            import sd_toolkit.autotag.classifier
            
            logger.info(f"Loading {self.name!r} on {self.device}")
            create = self._creators.get(self.name)
            model = (create() if create is not None else timm.create_model(self.name, pretrained=True)).eval().to(self.device)
            weights = _Weights(
                model=model,
                data_config=timm.data.resolve_model_data_config(model),
                device=self.device,
                pad_color=tuple(getattr(model, "pad_color", (255, 255, 255))),
            )
            self._loaded[key] = weights
        return weights
    
    @property
    def model(self) -> torch.nn.Module:
        """
        Note: Don't keep a reference to it, so that unloading frees its memory.
        """
        
        return self._weights().model
    
    @property
    def transform(self) -> typing.Callable[[Image.Image], torch.Tensor]:
        if self._transform is None:
            import timm.data
            
            data_config = dict(self._weights().data_config)
            if self.pad:
                # Note: The images are squares already, so they're only resized
                data_config["crop_pct"] = 1.0
            self._transform = timm.data.create_transform(**data_config, is_training=False)
        return self._transform
    
    def prepare(self, image: Image.Image) -> torch.Tensor:
        """
        :param image: An RGB image.
        :returns: The model's input for the image, `(channels, height, width)`.
        """
        
        tensor = self.transform(pad_to_square(image, self._weights().pad_color) if self.pad else image)
        return tensor[[2, 1, 0]] if self.bgr else tensor
    
    def run(self, images: list[Image.Image], *, amp_dtype: torch.dtype | None = None) -> TimmOutput:
        """
        :param images: RGB images.
        :param amp_dtype: If specified, runs under autocast with this dtype (CUDA only).
        """
        
        import torch
        
        model = self.model
        batch = torch.stack([self.prepare(image) for image in images]).to(self.device)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None and self.device.type == "cuda",
        ):
            features = model.forward_features(batch)
            embeddings = model.forward_head(features, pre_logits=True)
            logits = model.forward_head(features)
        
        return TimmOutput(embeddings=embeddings.float(), logits=logits.float())


__all__ = [
    "resolve_device",
    "pad_to_square",
    "empty_cuda_cache",
    "TimmOutput",
    "LoadedModel",
    "TimmModel",
]

"""
Loading and running `timm` models (e.g. for embeddings and autotagging). Requires the `torch` extra, which
is only imported when a model is loaded.
"""

import typing

from attrs import define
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
class TimmModel:
    """
    A loaded model, with its preprocessing.
    """
    
    name: str
    model: torch.nn.Module
    transform: typing.Callable[[Image.Image], torch.Tensor]
    device: torch.device
    pad: bool
    """
    Whether the images are padded to squares (with white) before the model's own preprocessing. Otherwise
    the preprocessing usually crops the center, dropping the edges of tall or wide images.
    """
    bgr: bool
    """
    Whether the model expects BGR inputs (the WD taggers do).
    """
    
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
        :param name: A `timm` model name, e.g. `"vit_base_patch14_reg4_dinov2.lvd142m"` or
            `"hf_hub:SmilingWolf/wd-eva02-large-tagger-v3"` (optionally with `@revision`).
        :param device: See `resolve_device`.
        """
        
        import timm
        import timm.data
        
        resolved = resolve_device(device)
        logger.info(f"Loading {name!r} on {resolved}")
        
        model = timm.create_model(name, pretrained=True).eval().to(resolved)
        data_config = timm.data.resolve_model_data_config(model)
        if pad:
            # Note: The images are squares already, so they're only resized
            data_config["crop_pct"] = 1.0
        transform = timm.data.create_transform(**data_config, is_training=False)
        
        return cls(name=name, model=model, transform=transform, device=resolved, pad=pad, bgr=bgr)
    
    def prepare(self, image: Image.Image) -> torch.Tensor:
        """
        :param image: An RGB image.
        :returns: The model's input for the image, `(channels, height, width)`.
        """
        
        tensor = self.transform(pad_to_square(image) if self.pad else image)
        return tensor[[2, 1, 0]] if self.bgr else tensor
    
    def run(self, images: list[Image.Image], *, amp_dtype: torch.dtype | None = None) -> TimmOutput:
        """
        :param images: RGB images.
        :param amp_dtype: If specified, runs under autocast with this dtype (CUDA only).
        """
        
        import torch
        
        batch = torch.stack([self.prepare(image) for image in images]).to(self.device)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None and self.device.type == "cuda",
        ):
            features = self.model.forward_features(batch)
            embeddings = self.model.forward_head(features, pre_logits=True)
            logits = self.model.forward_head(features)
        
        return TimmOutput(embeddings=embeddings.float(), logits=logits.float())


__all__ = [
    "resolve_device",
    "pad_to_square",
    "empty_cuda_cache",
    "TimmOutput",
    "TimmModel",
]

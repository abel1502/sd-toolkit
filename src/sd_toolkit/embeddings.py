"""
Image embeddings computed by neural networks, as features (see `features.Feature`). Unlike the hashes,
embeddings capture the content of the images, so they can find related images (e.g. a sketch and the finished
work), and serve as inputs for predictions (e.g. of tags).

Requires the `torch` extra.
"""

import typing

import numpy as np
from attrs import define, field, setters

from sd_toolkit.features import Feature, ImageSource, Metric
from sd_toolkit.timm_model import TimmModel


@define(eq=False)
class TimmEmbedding(Feature):
    """
    The pooled features (before the classification head) of a `timm` model, e.g. `"vit_base_patch14_reg4_dinov2.lvd142m"`
    or `"hf_hub:SmilingWolf/wd-eva02-large-tagger-v3"`. See the constructors for the recommended models.
    
    The model is loaded lazily on first use, and stays loaded until `unload` (see `timm_model`).
    """
    
    metric: typing.ClassVar[Metric] = "cosine"
    # Note: Half the size, and the precision is plenty for comparisons
    dtype: typing.ClassVar[type[np.generic]] = np.float16
    
    # Note: The fields the values depend on (and so the name) are frozen, the rest only affect how they're computed
    model_name: str = field(on_setattr=setters.frozen)
    pad_to_square: bool = field(default=True, on_setattr=setters.frozen)
    """
    See `TimmModel.pad`.
    """
    bgr: bool = field(default=False, on_setattr=setters.frozen)
    """
    See `TimmModel.bgr`.
    """
    device: str | None = None
    """
    See `timm_model.resolve_device`. Takes effect when the model is (re)loaded.
    """
    use_amp: bool = True
    """
    Whether to use bfloat16 autocast on CUDA.
    """
    batch_size: int = 32  # type: ignore[assignment]
    _model: TimmModel | None = field(default=None, init=False, repr=False)
    
    @classmethod
    def dinov2(cls, size: typing.Literal["small", "base", "large", "giant"] = "base", **kwargs: typing.Any) -> TimmEmbedding:
        """
        DINOv2 (with registers): self-supervised, so it captures what the images look like (composition, shapes)
        rather than what they depict. On digital art, this tends to group unrelated images with similar compositions
        (see `similarity.DEFAULT_CRITERIA`).
        """
        
        return cls(f"vit_{size}_patch14_reg4_dinov2.lvd142m", **kwargs)
    
    @classmethod
    def dinov3(cls, size: typing.Literal["small", "base", "large", "huge_plus"] = "base", **kwargs: typing.Any) -> TimmEmbedding:
        """
        DINOv3: the successor of DINOv2, trained on much more data.
        """
        
        return cls(f"vit_{size}_patch16_dinov3.lvd1689m", **kwargs)
    
    @classmethod
    def wd_tagger(cls, repo_id: str = TimmModel.REPO_ID_WD_V3, **kwargs: typing.Any) -> TimmEmbedding:
        """
        A WD tagger (see `ClassifierAutotagger`): trained to predict Danbooru tags, so it captures what the images depict
        (characters, clothing, poses, style).
        """
        
        return cls(f"hf_hub:{repo_id}", bgr=True, **kwargs)
    
    @property
    @typing.override
    def name(self) -> str:
        return f"timm_{self.model_name}{"_pad" if self.pad_to_square else ""}{"_bgr" if self.bgr else ""}"
    
    @property
    @typing.override
    def label(self) -> str:
        return self.model_name.removeprefix("hf_hub:")
    
    @property
    def model(self) -> TimmModel:
        if self._model is None:
            self._model = TimmModel.load(self.model_name, device=self.device, pad=self.pad_to_square, bgr=self.bgr)
        return self._model
    
    @typing.override
    def unload(self) -> None:
        """
        Frees the memory of the model (also for its other users, e.g. a `ClassifierAutotagger` with the same model,
        see `timm_model`). It's loaded again when needed.
        """
        
        if self._model is not None:
            TimmModel.unload_model(self._model.name, str(self._model.device))
            self._model = None
    
    @typing.override
    def compute_batch(self, sources: list[ImageSource]) -> list[np.ndarray | None]:
        import torch
        
        output = self.model.run([source.frame for source in sources], amp_dtype=torch.bfloat16 if self.use_amp else None)
        return list(output.embeddings.cpu().numpy())


__all__ = [
    "TimmEmbedding",
]

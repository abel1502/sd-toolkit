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
from sd_toolkit.timm_model import TimmModel, TimmOutput


@define(eq=False)
class _TimmFeature(Feature):
    """
    An output of a `timm` model (see `TimmModel.run`). The features of the same model (with the same preprocessing)
    are computed together, from a single run (see `Feature.joint_key`).
    
    The model is loaded lazily on first use, and stays loaded until `unload` (see `timm_model`).
    """
    
    # Note: Half the size, and the precision is plenty for both comparisons and predictions
    dtype: typing.ClassVar[type[np.generic]] = np.float16
    
    _NAME_PREFIX: typing.ClassVar[str]
    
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
    max_frame_size: int | None = field(default=None, kw_only=True, on_setattr=setters.frozen)
    """
    The size of the frame the model is run on (see `Feature.frame_size`), for models with inputs larger than
    `ImageSource.FRAME_SIZE` (e.g. PixAI's tagger, at 1008px). `None` means `ImageSource.FRAME_SIZE`.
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
    
    @property
    @typing.override
    def name(self) -> str:
        suffix = f"{"_pad" if self.pad_to_square else ""}{"_bgr" if self.bgr else ""}"
        if self.max_frame_size is not None:
            suffix += f"_f{self.max_frame_size}"
        return f"{self._NAME_PREFIX}{self.model_name}{suffix}"
    
    @property
    @typing.override
    def frame_size(self) -> int:
        return self.max_frame_size if self.max_frame_size is not None else ImageSource.FRAME_SIZE
    
    @property
    @typing.override
    def joint_key(self) -> typing.Hashable | None:
        return ("timm", self.model_name, self.pad_to_square, self.bgr, self.frame_size)
    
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
    
    def _select(self, output: TimmOutput) -> list[np.ndarray | None]:
        raise NotImplementedError
    
    def _run(self, sources: list[ImageSource]) -> TimmOutput:
        import torch
        
        return self.model.run([source.frame_of(self.frame_size) for source in sources], amp_dtype=torch.bfloat16 if self.use_amp else None)
    
    @typing.override
    def compute_batch(self, sources: list[ImageSource]) -> list[np.ndarray | None]:
        return self._select(self._run(sources))
    
    @typing.override
    def compute_joint(self, features: list[Feature], sources: list[ImageSource]) -> dict[Feature, list[np.ndarray | None]]:
        output = self._run(sources)
        return {feature: typing.cast(_TimmFeature, feature)._select(output) for feature in features}


@define(eq=False)
class TimmEmbedding(_TimmFeature):
    """
    The pooled features (before the classification head) of a `timm` model, e.g. `"vit_base_patch14_reg4_dinov2.lvd142m"`
    or `"hf_hub:SmilingWolf/wd-eva02-large-tagger-v3"`. See the constructors for the recommended models.
    """
    
    metric: typing.ClassVar[Metric] = "cosine"
    _NAME_PREFIX: typing.ClassVar[str] = "timm_"
    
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
    def label(self) -> str:
        return self.model_name.removeprefix("hf_hub:")
    
    @typing.override
    def _select(self, output: TimmOutput) -> list[np.ndarray | None]:
        return list(output.embeddings.cpu().numpy())


@define(eq=False)
class TimmLogits(_TimmFeature):
    """
    The outputs of a `timm` model's classification head, e.g. the logits of a tagger's tags (see
    `classifier.TimmTagger.logits_feature`). Computed along with the `TimmEmbedding` of the same model, if both are
    needed.
    """
    
    # Note: Not meant for comparisons
    metric: typing.ClassVar[Metric] = "euclidean"
    _NAME_PREFIX: typing.ClassVar[str] = "timm_logits_"
    
    @property
    @typing.override
    def label(self) -> str:
        return f"{self.model_name.removeprefix("hf_hub:")} logits"
    
    @typing.override
    def _select(self, output: TimmOutput) -> list[np.ndarray | None]:
        return list(output.logits.cpu().numpy())


__all__ = [
    "TimmEmbedding",
    "TimmLogits",
]

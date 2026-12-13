"""
Autotagging with multi-label classifiers trained on Danbooru tags (WD, danbooru-tagger-v1, PixAI, Camie), see
`ClassifierAutotagger.MODELS`. Requires the `torch` extra.

The models other than Camie (ONNX) are run by `TimmModel`, so they can also be used as embeddings (see
`TimmEmbedding`), and are unloaded with the other `timm` models.
"""

import typing
import functools
import json
from abc import ABC, abstractmethod

import numpy as np
if typing.TYPE_CHECKING:
    import pandas as pd
    import torch
    import onnxruntime
from attrs import define, field, frozen, validators
from frozendict import frozendict
from PIL import Image
from loguru import logger

from sd_toolkit.dataset import TaggedImage
from sd_toolkit.tags import Tag, Tags, TagCategory, tag_category, tag_confidence, tag_origin
from sd_toolkit.autotag.autotagger import Autotagger, AutotaggerConfig
from sd_toolkit.timm_model import TimmModel, empty_cuda_cache, resolve_device
from sd_toolkit.embeddings import TimmEmbedding, TimmLogits


type LabelCategory = typing.Literal["general", "character", "copyright", "artist", "meta", "year", "rating"]
"""
The categories of the models' outputs. The ratings (e.g. `general` or `explicit`) aren't tags, see
`ClassifierPredictions.ratings`.
"""

_TAG_CATEGORIES: typing.Final[dict[str, TagCategory]] = dict(year="meta")
"""
The `tag_category` of the categories that aren't Danbooru's.
"""

_RATINGS: typing.Final[dict[str, str]] = {
    f"{prefix}{name[:length]}": name
    for name in ("general", "sensitive", "questionable", "explicit")
    for prefix, length in (("rating:", 1), ("rating_", None))
}
"""
The other models' names of the ratings, which are WD's (`general`, `sensitive`, `questionable` and `explicit`).
"""

# Danbooru's category IDs, as used in the `selected_tags.csv` of the WD taggers
_DANBOORU_CATEGORIES: typing.Final[dict[int, LabelCategory]] = {0: "general", 1: "artist", 3: "copyright", 4: "character", 5: "meta", 9: "rating"}


@frozen
class TaggerLabels:
    """
    What a model's outputs are.
    """
    
    names: tuple[str, ...]
    categories: tuple[LabelCategory, ...]
    thresholds: frozendict[LabelCategory, float]
    """
    The default thresholds by category (see `ClassifierAutotaggerConfig.thresholds`).
    """
    
    def __attrs_post_init__(self) -> None:
        if len(self.names) != len(self.categories):
            raise ValueError("Expected a category for each tag")


@functools.cache
def _labels(model: TaggerModel) -> TaggerLabels:
    return model._load_labels()


class TaggerModel(ABC):
    """
    A model and how to run it. The instances are only descriptions (and hashable): the weights are loaded on the
    first prediction, and shared by the equal instances.
    """
    
    @property
    def labels(self) -> TaggerLabels:
        return _labels(self)
    
    @abstractmethod
    def _load_labels(self) -> TaggerLabels:
        ...
    
    @abstractmethod
    def probabilities(self, images: list[Image.Image], *, device: torch.device, use_amp: bool) -> np.ndarray:
        """
        :param images: RGB images.
        :returns: `(images, labels)`.
        """
    
    @abstractmethod
    def unload(self, device: torch.device | None = None) -> None:
        """
        Frees the memory of the model (on `device`, or on all the devices).
        """


def _download(repo_id: str, filename: str, revision: str | None) -> str:
    from huggingface_hub import hf_hub_download
    
    return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)


@frozen
class TimmTagger(TaggerModel):
    """
    A model run by `TimmModel`, with its tags in a WD-style `selected_tags.csv` (in the output order, with
    Danbooru's category IDs).
    """
    
    model_name: str
    """
    See `TimmModel.load`.
    """
    labels_repo_id: str
    labels_revision: str | None = None
    default_thresholds: frozendict[LabelCategory, float] = frozendict()
    bgr: bool = True
    """
    See `TimmModel.bgr`.
    """
    amp_dtype: typing.Literal["float16", "bfloat16"] = "float16"
    max_frame_size: int | None = None
    """
    For the features of the model (see `logits_feature`): the size of the frame it's run on, for models with inputs
    larger than `ImageSource.FRAME_SIZE`. `None` means `ImageSource.FRAME_SIZE`.
    """
    
    @classmethod
    def wd(cls, repo_id: str, revision: str | None = None, **kwargs: typing.Any) -> TimmTagger:
        """
        A WD tagger (or one in the same format) from the Hugging Face hub.
        """
        
        return cls(
            model_name=f"hf_hub:{repo_id}" + (f"@{revision}" if revision is not None else ""),
            labels_repo_id=repo_id,
            labels_revision=revision,
            **kwargs,
        )
    
    @typing.override
    def _load_labels(self) -> TaggerLabels:
        # Note: The rows are in the output order. The `tag_id` column has Danbooru's tag IDs, not output indexes
        import pandas as pd
        
        frame = pd.read_csv(_download(self.labels_repo_id, "selected_tags.csv", self.labels_revision), usecols=["name", "category"])
        return TaggerLabels(
            names=tuple(frame["name"]),
            categories=tuple(_DANBOORU_CATEGORIES[int(category)] for category in frame["category"]),
            thresholds=self.default_thresholds,
        )
    
    def logits_feature(self, **kwargs: typing.Any) -> TimmLogits:
        """
        The logits of all the model's labels, as a feature, so that they can be kept in a `FeatureStore` (e.g. for
        `TagCorrector`). Computed along with `embedding_feature`, if both are needed.
        
        :param kwargs: The other fields of `TimmLogits` (e.g. `device`).
        """
        
        return TimmLogits(self.model_name, pad_to_square=True, bgr=self.bgr, max_frame_size=self.max_frame_size, **kwargs)
    
    def embedding_feature(self, **kwargs: typing.Any) -> TimmEmbedding:
        """
        The model's embedding (see `TimmEmbedding`), from the same run as `logits_feature`.
        """
        
        return TimmEmbedding(self.model_name, pad_to_square=True, bgr=self.bgr, max_frame_size=self.max_frame_size, **kwargs)
    
    def _model(self, device: torch.device) -> TimmModel:
        return TimmModel.load(self.model_name, device=str(device), pad=True, bgr=self.bgr)
    
    @typing.override
    def probabilities(self, images: list[Image.Image], *, device: torch.device, use_amp: bool) -> np.ndarray:
        import torch
        
        if use_amp and device.type != "cuda":
            raise ValueError("use_amp=True requires a CUDA device")
        logits = self._model(device).run(images, amp_dtype=getattr(torch, self.amp_dtype) if use_amp else None).logits
        if logits.shape != (len(images), len(self.labels.names)):
            raise RuntimeError(f"Unexpected model output shape: {tuple(logits.shape)}")
        # Note: Multi-label classification, so sigmoid rather than softmax
        return torch.sigmoid(logits).cpu().numpy()
    
    @typing.override
    def unload(self, device: torch.device | None = None) -> None:
        TimmModel.unload_model(self.model_name, None if device is None else str(device))


DANBOORU_TAGGER_V1_REPO_ID: typing.Final[str] = "Redstonexs/danbooru-tagger-v1"
_DANBOORU_TAGGER_V1_REVISION: typing.Final[str] = "bb6ca90f95ed7bf5691cfe9ef899b0082fd11986"


def _create_danbooru_tagger_v1() -> torch.nn.Module:
    """
    danbooru-tagger-v1 is a fine-tuned WD v3 (EVA02-L, with the same preprocessing) with another head, whose
    weights are a PyTorch checkpoint.
    """
    
    import timm
    import torch
    
    # Note: `weights_only` keeps it from running code (the checkpoint only has tensors and the tag list)
    checkpoint = torch.load(
        _download(DANBOORU_TAGGER_V1_REPO_ID, "weights.fp16.pt", _DANBOORU_TAGGER_V1_REVISION),
        map_location="cpu",
        weights_only=True,
    )
    # Note: WD's configuration, for the architecture and the preprocessing (without its weights)
    model = timm.create_model(f"hf_hub:{TimmModel.REPO_ID_WD_V3}", pretrained=False, num_classes=len(checkpoint["tags"]))
    model.load_state_dict({key: value.float() for key, value in checkpoint["model"].items()})
    return model


TimmModel.register(f"hf_hub:{DANBOORU_TAGGER_V1_REPO_ID}", _create_danbooru_tagger_v1)


PIXAI_TAGGER_REPO_ID: typing.Final[str] = "pixai-labs/pixai-tagger-v1.0"
# Note: The model's code comes from the repository (`trust_remote_code`), so it's pinned to a reviewed revision
_PIXAI_TAGGER_REVISION: typing.Final[str] = "9fe10addf9326e292da8a85a98ea74cd91b41771"
_PIXAI_CATEGORIES: typing.Final[dict[str, LabelCategory]] = dict(style="artist")


def _create_pixai_tagger() -> torch.nn.Module:
    """
    PixAI's tagger is a `transformers` model with its own code. It's adapted to `timm`'s interface, so that
    `TimmModel` can run it.
    """
    
    import torch
    from transformers import AutoModel
    
    class PixAITagger(torch.nn.Module):
        # Note: Its preprocessing pads with 0 after the normalization, i.e. gray
        pad_color = (127, 127, 127)
        
        def __init__(self, model: torch.nn.Module) -> None:
            super().__init__()
            self.model = model
            # Note: The attention pooling has position embeddings, so the input size is fixed
            size = model.config.img_size
            self.pretrained_cfg = dict(
                input_size=(3, size, size), interpolation="bilinear", crop_pct=1.0, crop_mode="center",
                mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
            )
            self.num_classes = model.config.num_classes
        
        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            return self.model.forward_feature(x)[-1]
        
        def forward_head(self, features: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
            pooled = self.model.head_pool(features.flatten(2).permute(0, 2, 1))
            return pooled if pre_logits else self.model.head(pooled)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.forward_head(self.forward_features(x))
    
    model = AutoModel.from_pretrained(PIXAI_TAGGER_REPO_ID, revision=_PIXAI_TAGGER_REVISION, trust_remote_code=True)
    return PixAITagger(model)


TimmModel.register(f"hf_hub:{PIXAI_TAGGER_REPO_ID}", _create_pixai_tagger)


@frozen
class PixAITagger(TimmTagger):
    """
    PixAI's tagger, whose tags are in its configuration. Also has the artists (as "style"), copyrights and meta tags.
    """
    
    model_name: str = f"hf_hub:{PIXAI_TAGGER_REPO_ID}"
    labels_repo_id: str = PIXAI_TAGGER_REPO_ID
    labels_revision: str | None = _PIXAI_TAGGER_REVISION
    bgr: bool = False
    amp_dtype: typing.Literal["float16", "bfloat16"] = "bfloat16"
    # Note: Its input is 1008px
    max_frame_size: int | None = 1024
    
    @typing.override
    def _load_labels(self) -> TaggerLabels:
        with open(_download(self.labels_repo_id, "config.json", self.labels_revision), encoding="utf-8") as file:
            config = json.load(file)
        # Note: The outputs are grouped by category, in the order of `tags_split`
        categories = [_PIXAI_CATEGORIES.get(category, category) for category, count in config["tags_split"] for _ in range(count)]
        thresholds = {_PIXAI_CATEGORIES.get(category, category): value for category, value in config["category_best_threshold"].items()}
        return TaggerLabels(
            names=tuple(_RATINGS.get(name, name) for name in config["tags"]),
            categories=tuple(categories),
            thresholds=frozendict(thresholds | self.default_thresholds),
        )


CAMIE_TAGGER_REPO_ID: typing.Final[str] = "Camais03/camie-tagger-v2"
_CAMIE_TAGGER_REVISION: typing.Final[str] = "7d40c1b85b86ab4f607b2caf26b1b50c99db743e"


@frozen
class CamieTagger(TaggerModel):
    """
    Camie Tagger (ONNX, run by `onnxruntime`): 70k tags, including artists, copyrights and years.
    """
    
    repo_id: str = CAMIE_TAGGER_REPO_ID
    revision: str | None = _CAMIE_TAGGER_REVISION
    default_thresholds: frozendict[LabelCategory, float] = frozendict()
    
    SIZE: typing.ClassVar[int] = 512
    # Note: About ImageNet's mean, which the padding is in its preprocessing
    PAD_COLOR: typing.ClassVar[tuple[int, int, int]] = (124, 116, 104)
    # The micro-F1 optimum of its validation results, for all the categories
    THRESHOLD: typing.ClassVar[float] = 0.614
    
    _sessions: typing.ClassVar[dict[tuple[CamieTagger, str], onnxruntime.InferenceSession]] = {}
    
    @typing.override
    def _load_labels(self) -> TaggerLabels:
        with open(_download(self.repo_id, "camie-tagger-v2-metadata.json", self.revision), encoding="utf-8") as file:
            mapping = json.load(file)["dataset_info"]["tag_mapping"]
        names = [mapping["idx_to_tag"][str(index)] for index in range(len(mapping["idx_to_tag"]))]
        return TaggerLabels(
            names=tuple(_RATINGS.get(name, name) for name in names),
            categories=tuple(mapping["tag_to_category"][name] for name in names),  # Note: Before the renaming
            thresholds=frozendict(dict.fromkeys(typing.get_args(LabelCategory.__value__), self.THRESHOLD) | self.default_thresholds),
        )
    
    def _session(self, device: torch.device) -> onnxruntime.InferenceSession:
        key = (self, str(device))
        session = self._sessions.get(key)
        if session is None:
            # Note: Imported first, so that onnxruntime uses its CUDA libraries
            import torch  # noqa: F401
            import onnxruntime
            
            logger.info(f"Loading {self.repo_id!r} on {device}")
            providers: list[typing.Any] = ["CPUExecutionProvider"]
            if device.type == "cuda":
                providers.insert(0, ("CUDAExecutionProvider", dict(device_id=device.index or 0)))
            options = onnxruntime.SessionOptions()
            # Note: Only the errors, it warns about unimportant things (e.g. that some operations are on the CPU)
            options.log_severity_level = 3
            session = onnxruntime.InferenceSession(
                _download(self.repo_id, "camie-tagger-v2.onnx", self.revision), options, providers=providers,
            )
            self._sessions[key] = session
        return session
    
    def _prepare(self, image: Image.Image) -> np.ndarray:
        scale = self.SIZE / max(image.size)
        resized = image.resize((max(round(image.width * scale), 1), max(round(image.height * scale), 1)), Image.Resampling.LANCZOS)
        padded = Image.new("RGB", (self.SIZE, self.SIZE), self.PAD_COLOR)
        padded.paste(resized, ((self.SIZE - resized.width) // 2, (self.SIZE - resized.height) // 2))
        array = (np.asarray(padded, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return array.transpose(2, 0, 1)
    
    @typing.override
    def probabilities(self, images: list[Image.Image], *, device: torch.device, use_amp: bool) -> np.ndarray:
        session = self._session(device)
        input_name = session.get_inputs()[0].name
        outputs = [output.name for output in session.get_outputs()]
        # Note: The refined predictions are the final ones (the initial ones are before its tag cross-attention)
        output = "refined_predictions" if "refined_predictions" in outputs else outputs[min(1, len(outputs) - 1)]
        logits = session.run([output], {input_name: np.stack([self._prepare(image) for image in images])})[0]
        if logits.shape != (len(images), len(self.labels.names)):
            raise RuntimeError(f"Unexpected model output shape: {tuple(logits.shape)}")
        return 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    
    @typing.override
    def unload(self, device: torch.device | None = None) -> None:
        keys = [key for key in self._sessions if key[0] == self and (device is None or key[1] == str(device))]
        for key in keys:
            del self._sessions[key]
        if keys:
            empty_cuda_cache()


@frozen
class EnsembleTagger(TaggerModel):
    """
    The weighted mean of the probabilities of several models, for each tag among the models that have it (the
    models' tag names must be the same, e.g. Danbooru's).
    """
    
    members: tuple[tuple[TaggerModel, float], ...] = field(validator=validators.min_len(1))
    default_thresholds: frozendict[LabelCategory, float] = frozendict()
    """
    In addition to the first model's.
    """
    
    calibration: tuple[float, ...] | None = field(default=None)
    """
    If given, the threshold that suits each member best (e.g. 0.15 for PixAI and 0.8 for danbooru-tagger-v1, which are
    calibrated very differently). Their logits are then shifted so that these thresholds map to 0.5 before being
    averaged, so 0.5 is the natural threshold of the result.
    """
    
    @calibration.validator
    def _check_calibration(self, attribute, value: tuple[float, ...] | None) -> None:
        if value is not None and len(value) != len(self.members):
            raise ValueError(f"Expected a calibration threshold for each of the {len(self.members)} members, got {len(value)}")
    
    @typing.override
    def _load_labels(self) -> TaggerLabels:
        categories: dict[str, LabelCategory] = {}
        for model, _ in self.members:
            for name, category in zip(model.labels.names, model.labels.categories):
                categories.setdefault(name, category)
        return TaggerLabels(
            names=tuple(categories),
            categories=tuple(categories.values()),
            thresholds=frozendict(self.members[0][0].labels.thresholds | self.default_thresholds),
        )
    
    @functools.cached_property
    def _indexes(self) -> list[np.ndarray]:
        index = {name: position for position, name in enumerate(self.labels.names)}
        return [np.array([index[name] for name in model.labels.names]) for model, _ in self.members]
    
    @typing.override
    def probabilities(self, images: list[Image.Image], *, device: torch.device, use_amp: bool) -> np.ndarray:
        def logit(p: np.ndarray) -> np.ndarray:
            p = np.clip(p, 1e-6, 1 - 1e-6)
            return np.log(p / (1 - p))
        
        total = np.zeros((len(images), len(self.labels.names)))
        weights = np.zeros(len(self.labels.names))
        for i, ((model, weight), indexes) in enumerate(zip(self.members, self._indexes)):
            probabilities = model.probabilities(images, device=device, use_amp=use_amp)
            if self.calibration is not None:
                probabilities = logit(probabilities) - logit(np.array(self.calibration[i]))
            total[:, indexes] += weight * probabilities
            weights[indexes] += weight
        result = total / weights
        if self.calibration is not None:
            result = 1 / (1 + np.exp(-result))
        return result
    
    @typing.override
    def unload(self, device: torch.device | None = None) -> None:
        for model, _ in self.members:
            model.unload(device)


_DEFAULT_CATEGORIES: typing.Final[frozenset[LabelCategory]] = frozenset({"general", "character", "copyright", "artist"})


@define(kw_only=True)
class ClassifierAutotaggerConfig(AutotaggerConfig):
    model: str | TaggerModel = "pixai_danbooru_v1_wd_v3"
    """
    One of `ClassifierAutotagger.MODELS`, or a model of its own (e.g. `TimmTagger.wd("<repo>")`).
    """
    
    threshold: float | None = field(default=None, validator=validators.optional([validators.ge(0.0), validators.le(1.0)]))
    """
    The threshold for all the categories (except those of `thresholds`). Defaults to the model's, which depend on
    the category (see `TaggerLabels.thresholds`), or else 0.5.
    """
    
    thresholds: dict[LabelCategory, float] = field(factory=dict)
    """
    The thresholds of some categories, e.g. `{"character": 0.8}`.
    """
    
    categories: frozenset[LabelCategory] = _DEFAULT_CATEGORIES
    """
    The categories to make tags of. The models without some of them (e.g. WD has no artists) just don't produce
    their tags. Note: Most meta tags are about the file or the post rather than the image (e.g. `highres`), and the
    years are a guess.
    """
    
    device: str | None = None
    """
    See `timm_model.resolve_device`.
    """
    
    use_amp: bool = False
    """
    Whether to use CUDA autocast (for the `torch` models).
    """
    
    @property
    def tagger_model(self) -> TaggerModel:
        if isinstance(self.model, str):
            if self.model not in ClassifierAutotagger.MODELS:
                raise ValueError(f"Unknown model {self.model!r}, expected one of {list(ClassifierAutotagger.MODELS)}")
            return ClassifierAutotagger.MODELS[self.model]
        return self.model
    
    def threshold_of(self, category: LabelCategory) -> float:
        if category in self.thresholds:
            return self.thresholds[category]
        if self.threshold is not None:
            return self.threshold
        return self.tagger_model.labels.thresholds.get(category, 0.5)


@define(frozen=True)
class ClassifierPredictions:
    """
    A model's predictions for an image.
    """
    
    ratings: dict[str, float]
    """
    The probabilities of all the ratings.
    """
    tags: dict[LabelCategory, dict[str, float]]
    """
    The tags above the threshold of their category, by category (all the model's categories, not only those of
    `ClassifierAutotaggerConfig.categories`), from the most to the least likely.
    """


class ClassifierAutotagger(Autotagger[ClassifierAutotaggerConfig]):
    """
    Autotagger backed by a multi-label classifier, e.g. a WD tagger. See `MODELS`.
    
    The models are loaded on first use, and stay loaded until `unload_models`.
    """
    
    CONFIG_CLASS: type[ClassifierAutotaggerConfig] = ClassifierAutotaggerConfig
    
    MODELS: typing.ClassVar[dict[str, TaggerModel]] = {}
    """
    - `wd_v3`: SmilingWolf's WD EVA02-Large v3: general tags and characters.
    - `wd_canary`: A continuation of WD v3's training, on newer posts. Worse than v3 in our tests (the model card's
      threshold is 0.6094).
    - `danbooru_v1`: A fine-tune of WD v3 (including the encoder), on newer posts and with 24k general tags, but no
      characters. Its model card reports it better than WD for the rare tags, and worse for the ones WD is good
      at. 0.38 maximizes its macro-F1, 0.73 its micro-F1.
    - `danbooru_v1_wd_v3`: The mean of both, which its model card reports better than either (and the
      characters of WD).
    - `pixai_danbooru_v1_wd_v3`: The calibrated mean (see `EnsembleTagger.calibration`) of PixAI (weighted 2x),
      `danbooru_v1` and WD v3, which did best in our tests (better precision than any of them alone, and PixAI's
      copyrights and artists). Slow: three models.
    - `pixai`: PixAI's tagger v1.0: a bigger model (at 1008px, slower), with characters, copyrights and artists.
    - `camie`: Camie Tagger v2: a smaller model (at 512px), with 70k tags, including characters, copyrights and
      artists, but less accurate general tags than WD according to its author.
    """
    
    def __init__(self) -> None:
        self._used: set[tuple[TaggerModel, str]] = set()
    
    def unload_models(self) -> None:
        """
        Frees the memory of the models used by this autotagger (also for their other users, e.g. a `TimmEmbedding`
        of the same model, see `timm_model`). They will be reloaded automatically on the next prediction.
        """
        
        for model, device in self._used:
            model.unload(resolve_device(device))
        self._used.clear()
    
    @typing.override
    def get_tags(self, image: TaggedImage, config: ClassifierAutotaggerConfig) -> Tags:
        predictions = self.predict(image, config)
        return Tags(
            Tag.cast(name).with_metadata(
                tag_origin.set(config.origin),
                tag_confidence.set(confidence),
                tag_category.set(_TAG_CATEGORIES.get(category, typing.cast(TagCategory, category))),
            )
            for category, selected in predictions.tags.items()
            if category in config.categories
            for name, confidence in selected.items()
        )
    
    def predict(self, image: TaggedImage, config: ClassifierAutotaggerConfig) -> ClassifierPredictions:
        """
        Runs the model and returns its predictions, without modifying the image.
        """
        
        return self.predict_batch([image], config)[0]
    
    def predict_batch(self, images: list[TaggedImage], config: ClassifierAutotaggerConfig) -> list[ClassifierPredictions]:
        probabilities = self._probabilities(images, config)
        labels = config.tagger_model.labels
        thresholds = np.array([config.threshold_of(category) for category in labels.categories])
        
        results = []
        for row in probabilities:
            ratings: dict[str, float] = {}
            tags: dict[LabelCategory, dict[str, float]] = {}
            for index in np.argsort(-row):
                category = labels.categories[index]
                if category == "rating":
                    ratings[labels.names[index]] = float(row[index])
                elif row[index] >= thresholds[index]:
                    tags.setdefault(category, {})[labels.names[index]] = float(row[index])
            results.append(ClassifierPredictions(ratings=ratings, tags=tags))
        return results
    
    def predict_proba(self, images: typing.Sequence[TaggedImage], config: ClassifierAutotaggerConfig) -> pd.DataFrame:
        """
        :returns: The probability of each of the model's labels (columns, including the ratings) for each image (rows,
            in order). See `TaggerModel.labels` for their categories. Ignores the thresholds and the categories of
            `config`.
        """
        
        import pandas as pd
        
        return pd.DataFrame(self._probabilities(images, config), columns=list(config.tagger_model.labels.names))
    
    def _probabilities(self, images: typing.Sequence[TaggedImage], config: ClassifierAutotaggerConfig) -> np.ndarray:
        model = config.tagger_model
        device = resolve_device(config.device)
        self._used.add((model, str(device)))
        return model.probabilities([self.load_rgb_image(image.path) for image in images], device=device, use_amp=config.use_amp)


ClassifierAutotagger.MODELS.update(
    wd_v3=TimmTagger.wd(TimmModel.REPO_ID_WD_V3, default_thresholds=frozendict(general=0.3, character=0.8)),
    wd_canary=TimmTagger.wd(TimmModel.REPO_ID_WD_CANARY, default_thresholds=frozendict(general=0.3, character=0.8)),
    danbooru_v1=TimmTagger(
        model_name=f"hf_hub:{DANBOORU_TAGGER_V1_REPO_ID}",
        labels_repo_id=DANBOORU_TAGGER_V1_REPO_ID,
        labels_revision=_DANBOORU_TAGGER_V1_REVISION,
        default_thresholds=frozendict(general=0.38),
    ),
    pixai=PixAITagger(),
    camie=CamieTagger(),
)
ClassifierAutotagger.MODELS["danbooru_v1_wd_v3"] = EnsembleTagger(
    members=((ClassifierAutotagger.MODELS["danbooru_v1"], 0.5), (ClassifierAutotagger.MODELS["wd_v3"], 0.5)),
    default_thresholds=frozendict(character=0.8),
)
ClassifierAutotagger.MODELS["pixai_danbooru_v1_wd_v3"] = EnsembleTagger(
    members=(
        (ClassifierAutotagger.MODELS["pixai"], 2.0),
        (ClassifierAutotagger.MODELS["danbooru_v1"], 1.0),
        (ClassifierAutotagger.MODELS["wd_v3"], 1.0),
    ),
    calibration=(0.15, 0.8, 0.3),
    default_thresholds=frozendict({category: 0.5 for category in ("general", "character", "copyright", "artist", "meta")}),
)


__all__ = [
    "LabelCategory",
    "TaggerLabels",
    "TaggerModel",
    "TimmTagger",
    "PixAITagger",
    "CamieTagger",
    "EnsembleTagger",
    "ClassifierAutotaggerConfig",
    "ClassifierPredictions",
    "ClassifierAutotagger",
]

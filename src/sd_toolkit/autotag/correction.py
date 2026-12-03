"""
Corrects an autotagger's predictions of single tags (e.g. `1boy` mistaken for `1girl`), learning from a few labels of
yours: see `TagCorrector`, and `widgets.TagCorrectionWidget` for labeling. Also learns the tags that the autotaggers
don't know, from the image embeddings alone.
"""

import typing
import pathlib
import zlib

import attrs
import numpy as np
from attrs import define, field, frozen
from loguru import logger

from sd_toolkit.image import TaggedImage, img_crop_box, img_resized
from sd_toolkit.masks import Mask
from sd_toolkit.tags import Tag, TagLike, tag_category, tag_confidence, tag_origin
from sd_toolkit.tag_database import DanbooruTagDatabase, normalize_tag_name
from sd_toolkit.features import Feature, FeatureStore
from sd_toolkit.autotag.classifier import ClassifierAutotagger, EnsembleTagger, LabelCategory, TaggerModel, TimmTagger, _TAG_CATEGORIES
if typing.TYPE_CHECKING:
    from sd_toolkit.autotag.audit import TagAudit


CORRECTION_ORIGIN: typing.Final[str] = "tag_correction"
"""
The `tag_origin` of the tags predicted by a `TagModel` (the labeled ones are `"manual"`, like in the tag editor).
"""

_LOGIT_LIMIT: typing.Final[float] = 15.0
"""
The logits of the autotaggers are clipped to this, so that a few extreme values don't dominate the fits.
"""

_MASK_MARGIN: typing.Final[float] = 0.02
"""
The share of a mask that a crop may miss and still count as containing it (or may contain and still count as away
from it), e.g. for the soft edges of the brush.
"""

_SPLIT: typing.Final[tuple[float, float]] = (0.35, 0.65)
"""
The shares of a mask that a crop must contain to count as cutting it in half (see `CorrectedTag.split_crops`).
"""

_MAX_ASPECT: typing.Final[float] = 2.5
_MIN_CROP: typing.Final[float] = 0.3
"""
The smallest crops made from a mask, relative to the shorter side of the image (see `CorrectedTag.crops`).
"""


def _logit(p: float | np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(0.5 * x))


def _cast_tag(value: TagLike) -> Tag:
    # Note: Without the metadata, which only matters for the tags of the images
    return Tag(Tag.cast(value).path)


@frozen
class CorrectedTag:
    """
    A tag to correct (or to learn), with its settings.
    """
    
    tag: Tag = field(converter=_cast_tag)
    """
    In the style of the dataset's tags (it's looked up among the autotagger's labels in the danbooru style, see
    `normalize_tag_name`).
    """
    proxies: tuple[str, ...] = field(default=(), converter=tuple)
    """
    Related labels of the autotagger, whose predictions help predict this tag, e.g. `wolf_ears` and `animal_ears` for
    a tag of your own about a wolf girl character.
    """
    threshold: float = 0.5
    """
    The probability above which the tag is predicted. The probabilities are calibrated by the fit, so 0.5 makes the
    fewest mistakes.
    """
    crops: int = 4
    """
    For the images labeled with the tag that have a mask of it (see `TagCorrector.fit`): the number of crops of each
    kind made from them as more training examples: containing the whole mask (with the tag), and away from it
    (without). 0 disables them.
    """
    split_crops: bool = False
    """
    Whether the crops that cut the mask roughly in half count as having the tag (e.g. when the tag still applies to the
    parts that are out of frame): both for training (as a third kind of crops), and for the labels of the crops made
    from labeled images (see `TagCorrector.fit`). Otherwise, they're ambiguous.
    """
    
    @classmethod
    def cast(cls, value: CorrectedTag | TagLike) -> CorrectedTag:
        return value if isinstance(value, CorrectedTag) else cls(value)
    
    @property
    def key(self) -> str:
        """
        Identifies the tag (e.g. in saved files).
        """
        
        return self.tag.to_hierarchical_str()


@frozen
class TagLabel:
    """
    Your decision about a tag on an image.
    """
    
    present: bool | None
    """
    `None` for the ambiguous images: they're left out of the training, and their tags are left as they are.
    """
    random: bool = False
    """
    Whether the image was picked at random to be labeled (see the `explore` parameter of `TagCorrectionWidget`) rather
    than for being uncertain. Only such labels give unbiased error rates (see `TagCorrectionReport`).
    """
    inferred: bool = False
    """
    Whether the label was inferred from another image's (see `TagCorrector.fit`), rather than made by you.
    """
    
    @classmethod
    def cast(cls, value: TagLabel | bool | None) -> TagLabel:
        return value if isinstance(value, TagLabel) else cls(value)


type LabelsLike = typing.Mapping[pathlib.Path, TagLabel | bool | None]
"""
By image path. A `None` value is the same as no label (use `TagLabel(None)` for the ambiguous images).
"""

type Box = tuple[int, int, int, int]
"""
`(left, top, right, bottom)`, in pixels.
"""


@define(eq=False)
class _Member:
    """
    The scores of an autotagger model (of the ensemble) for a list of images.
    """
    
    name: str
    weight: float
    index: dict[str, int]
    """
    By label name (in the danbooru style), without the ratings.
    """
    categories: tuple[LabelCategory, ...]
    shift: np.ndarray
    """
    The logit of the threshold of each label, which is subtracted from the logits, so that 0 is the threshold.
    """
    logits: np.ndarray
    """
    `(images, labels)`, raw.
    """
    
    def calibrated(self, label: str) -> np.ndarray | None:
        column = self.index.get(label)
        if column is None:
            return None
        return np.clip(self.logits[:, column].astype(np.float32) - self.shift[column], -_LOGIT_LIMIT, _LOGIT_LIMIT)


@define(eq=False)
class _Evidence:
    """
    What the predictions are based on, for a list of images: the scores of the autotagger's models and an embedding.
    """
    
    images: list[TaggedImage]
    valid: np.ndarray
    """
    Whether each image has all the features (the rest are never predicted).
    """
    embeddings: np.ndarray
    """
    `(images, features)`, standardized (zeros for the invalid images).
    """
    members: list[_Member]
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    """
    The standardization of the embeddings (for standardizing other images' the same way).
    """
    
    def member_logits(self, label: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        :returns: The calibrated logits of the members that have the label (`(images, members)`), their normalized
            weights and their names.
        """
        
        columns, weights, names = [], [], []
        for member in self.members:
            logits = member.calibrated(label)
            if logits is not None:
                columns.append(logits)
                weights.append(member.weight)
                names.append(member.name)
        if not columns:
            return np.zeros((len(self.images), 0), dtype=np.float32), np.zeros(0), []
        weights_array = np.array(weights) / sum(weights)
        return np.stack(columns, axis=1), weights_array, names
    
    def ensemble_logit(self, label: str) -> np.ndarray | None:
        logits, weights, _ = self.member_logits(label)
        return logits @ weights if weights.size else None
    
    def category(self, label: str) -> LabelCategory | None:
        return next((member.categories[member.index[label]] for member in self.members if label in member.index), None)


@frozen
class TagCorrectionReport:
    """
    How the correction of a tag is going (see `TagModel.report`).
    """
    
    tag: str
    positives: int
    negatives: int
    ambiguous: int
    confirmed: int
    """
    The images with the tag confirmed in their tags (with a confidence of 1), which count as positives.
    """
    inferred: int
    """
    The images whose labels were inferred from other images' (see `TagCorrector.fit`), which aren't counted in
    `positives`, `negatives` and `ambiguous`.
    """
    crops: int
    """
    The number of crops of labeled images trained on (see `CorrectedTag.crops`).
    """
    unlabeled: int
    expected_errors: float | None
    """
    How many of the predictions for the unlabeled images are likely wrong: the sum of the probability of the other
    outcome. Assumes that the probabilities are calibrated, which takes a few dozen labels. `None` while the tag isn't
    predicted (see `TagModel.predicts`).
    """
    changes: int
    """
    How many unlabeled images the prediction differs from the current tags for.
    """
    accuracy: float | None
    """
    Of the cross-validated predictions for the labeled images. Biased towards hard images, since most of them were
    picked for being uncertain.
    """
    ensemble_accuracy: float | None
    """
    Of the autotagger, on the same images. `None` for the tags the autotagger doesn't have.
    """
    random_labels: int
    random_errors: int | None
    """
    How many of the cross-validated predictions are wrong among the images labeled after being picked at random: an
    unbiased (but noisy) estimate of the error rate, along with `random_ensemble_errors`.
    """
    random_ensemble_errors: int | None
    
    def __str__(self) -> str:
        def percent(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.0%}"
        
        lines = [
            f"{self.tag}: {self.positives} present, {self.negatives} absent, {self.ambiguous} ambiguous labeled"
            f" (+{self.confirmed} confirmed, {self.inferred} inferred, {self.crops} crops), {self.unlabeled} unlabeled",
            (
                "  Not predicted yet (needs both present and absent labels)" if self.expected_errors is None else
                f"  ~{self.expected_errors:.1f} errors left among the unlabeled images, {self.changes} changes to the tags"
            ),
            f"  Cross-validated accuracy: {percent(self.accuracy)} (the autotagger's: {percent(self.ensemble_accuracy)})",
        ]
        if self.random_labels:
            lines.append(
                f"  Random picks: {self.random_labels}, {self.random_errors} wrong"
                f" (the autotagger: {"n/a" if self.random_ensemble_errors is None else self.random_ensemble_errors})"
            )
        return "\n".join(lines)


class _Kind:
    UNLABELED: typing.Final = 0
    LABELED: typing.Final = 1
    CONFIRMED: typing.Final = 2
    AMBIGUOUS: typing.Final = 3


@define(eq=False)
class TagModel:
    """
    The predictions of a tag for a list of images (see `TagCorrector.fit`), and the labels they were learned from.
    """
    
    tag: CorrectedTag
    images: list[TaggedImage]
    _rows: dict[pathlib.Path, int]
    _valid: np.ndarray
    _logits: np.ndarray
    """
    The predicted logits (NaN for the images without features).
    """
    _ensemble: np.ndarray | None
    """
    The autotagger's calibrated logits, if it has the tag.
    """
    _member_names: list[str]
    _member_logits: np.ndarray
    _kinds: np.ndarray
    _labels: np.ndarray
    """
    1 or 0 for the labeled and the confirmed images, NaN for the rest.
    """
    _random: np.ndarray
    _inferred: np.ndarray
    """
    Whether each image's label was inferred (see `TagLabel.inferred`).
    """
    _present: np.ndarray
    """
    Whether each image has the tag currently.
    """
    _out_of_fold: np.ndarray | None
    """
    The cross-validated logits of the labeled and the confirmed images (NaN for the rest).
    """
    _category: LabelCategory | None
    predicts: bool
    """
    Whether the unlabeled images are predicted: always for the tags the autotagger has, and for the rest once there
    are both present and absent labels (before that, they're only ranked, randomly).
    """
    crops: list[tuple[pathlib.Path, Box, bool]]
    """
    The crops of labeled images trained on (see `CorrectedTag.crops`): the image, the box, and whether the tag is in
    it.
    """
    
    def row(self, image: TaggedImage) -> int | None:
        return self._rows.get(image.path)
    
    @property
    def probabilities(self) -> np.ndarray:
        """
        The predicted probability for each image (NaN for the images without features).
        """
        
        return _sigmoid(self._logits)
    
    @property
    def ensemble_probabilities(self) -> np.ndarray | None:
        """
        The autotagger's probability for each image, or `None` if it doesn't have the tag.
        """
        
        return _sigmoid(self._ensemble) if self._ensemble is not None else None
    
    @property
    def member_probabilities(self) -> dict[str, np.ndarray]:
        """
        The probability of each model of the autotagger (calibrated like the ensemble), for each image.
        """
        
        return {name: _sigmoid(self._member_logits[:, idx]) for idx, name in enumerate(self._member_names)}
    
    @property
    def predicted(self) -> np.ndarray:
        """
        Whether the tag is predicted for each image (`False` for the images without features, and if not `predicts`).
        """
        
        if not self.predicts:
            return np.zeros(len(self.images), dtype=bool)
        with np.errstate(invalid="ignore"):
            return self.probabilities >= self.tag.threshold
    
    @property
    def has_features(self) -> np.ndarray:
        return self._valid.copy()
    
    @property
    def labeled(self) -> np.ndarray:
        """
        Whether each image was labeled (including as ambiguous, and the inferred labels, see `inferred`).
        """
        
        return (self._kinds == _Kind.LABELED) | (self._kinds == _Kind.AMBIGUOUS)
    
    @property
    def known(self) -> np.ndarray:
        """
        Whether each image's tag is known, rather than predicted: labeled (including as ambiguous, and inferred), or
        confirmed in its tags.
        """
        
        return self._kinds != _Kind.UNLABELED
    
    @property
    def inferred(self) -> np.ndarray:
        """
        Whether each image's label was inferred from another image's (see `TagLabel.inferred`).
        """
        
        return self._inferred.copy()
    
    def label(self, image: TaggedImage) -> TagLabel | None:
        """
        The image's label (made by you or inferred), if any.
        """
        
        row = self._rows.get(image.path)
        if row is None or self._kinds[row] not in (_Kind.LABELED, _Kind.AMBIGUOUS):
            return None
        present = None if self._kinds[row] == _Kind.AMBIGUOUS else bool(self._labels[row] == 1)
        return TagLabel(present, random=bool(self._random[row]), inferred=bool(self._inferred[row]))
    
    @property
    def present(self) -> np.ndarray:
        """
        Whether each image has the tag currently.
        """
        
        return self._present.copy()
    
    def uncertainty(self) -> np.ndarray:
        """
        How uncertain the prediction is for each image (higher is more uncertain): the negated distance of the logit
        from the threshold, plus half the spread of the autotagger's models (which the averaged prediction hides).
        `-inf` for the images without features.
        """
        
        result = -np.abs(self._logits - float(_logit(self.tag.threshold)))
        if self._member_logits.shape[1] > 1:
            result = result + 0.5 * self._member_logits.std(axis=1)
        return np.where(self._valid, result, -np.inf)
    
    def decided(self) -> np.ndarray:
        """
        What `apply` makes of each image: whether it has the tag in the end.
        """
        
        result = self._present.copy()
        if self.predicts:
            unlabeled = (self._kinds == _Kind.UNLABELED) & self._valid
            result[unlabeled] = self.predicted[unlabeled]
        known = (self._kinds == _Kind.LABELED) | (self._kinds == _Kind.CONFIRMED)
        result[known] = self._labels[known] == 1
        return result
    
    def changes(self) -> np.ndarray:
        """
        Whether `apply` would add or remove the tag, for each image.
        """
        
        return self.decided() != self._present
    
    def expected_errors(self) -> float | None:
        """
        See `TagCorrectionReport.expected_errors`. `None` if not `predicts`.
        """
        
        if not self.predicts:
            return None
        p = self.probabilities[(self._kinds == _Kind.UNLABELED) & self._valid]
        return float(np.minimum(p, 1 - p).sum())
    
    @property
    def report(self) -> TagCorrectionReport:
        # Note: Only your own labels, the inferred ones mostly come along with them
        labeled = (self._kinds == _Kind.LABELED) & ~self._inferred
        label_values = self._labels == 1
        unlabeled = self._kinds == _Kind.UNLABELED
        
        accuracy = None
        random_errors = None
        if self._out_of_fold is not None:
            evaluated = labeled & ~np.isnan(self._out_of_fold)
            correct = (self._out_of_fold >= _logit(self.tag.threshold)) == label_values
            if evaluated.any():
                accuracy = float(correct[evaluated].mean())
            random_evaluated = evaluated & self._random
            if random_evaluated.any():
                random_errors = int((~correct[random_evaluated]).sum())
        
        ensemble_accuracy = None
        random_ensemble_errors = None
        if self._ensemble is not None:
            evaluated = labeled & self._valid
            correct = (self._ensemble >= 0) == label_values
            if evaluated.any():
                ensemble_accuracy = float(correct[evaluated].mean())
            if (evaluated & self._random).any():
                random_ensemble_errors = int((~correct[evaluated & self._random]).sum())
        
        return TagCorrectionReport(
            tag=self.tag.key,
            positives=int((labeled & label_values).sum()),
            negatives=int((labeled & ~label_values).sum()),
            ambiguous=int(((self._kinds == _Kind.AMBIGUOUS) & ~self._inferred).sum()),
            confirmed=int((self._kinds == _Kind.CONFIRMED).sum()),
            inferred=int(self._inferred.sum()),
            crops=len(self.crops),
            unlabeled=int(unlabeled.sum()),
            expected_errors=self.expected_errors(),
            changes=int((self.changes() & unlabeled).sum()),
            accuracy=accuracy,
            ensemble_accuracy=ensemble_accuracy,
            random_labels=int((labeled & self._random).sum()),
            random_errors=random_errors,
            random_ensemble_errors=random_ensemble_errors,
        )
    
    def apply(self, images: typing.Iterable[TaggedImage] | None = None) -> int:
        """
        Sets the tag of the images (all of the model's by default) to the labels, and to the predictions for the
        unlabeled ones (with `CORRECTION_ORIGIN` and the probability as the confidence). The ambiguous images, the
        ones with the tag confirmed (with a confidence of 1), and the ones without features are left as they are.
        
        :returns: How many images had their tags changed.
        """
        
        threshold = self.tag.threshold
        probabilities = self.probabilities
        changed = 0
        for image in self.images if images is None else images:
            row = self._rows.get(image.path)
            if row is None:
                continue
            
            kind = self._kinds[row]
            if kind == _Kind.LABELED:
                # Note: A labeled tag that was already there keeps its origin (e.g. a booru's)
                changed += self._set(image, bool(self._labels[row] == 1), origin="manual", confidence=1.0, keep_origin=True)
            elif kind == _Kind.UNLABELED and self._valid[row] and self.predicts:
                probability = float(probabilities[row])
                # Note: The confidence is kept below 1, so that the tag isn't taken as confirmed later
                changed += self._set(image, probability >= threshold, origin=CORRECTION_ORIGIN, confidence=min(probability, 0.999))
        return changed
    
    def _set(self, image: TaggedImage, present: bool, *, origin: str, confidence: float, keep_origin: bool = False) -> bool:
        """
        :returns: Whether the tags changed.
        """
        
        existing = image.tags.find_only_or(self.tag.tag, None)
        if not present:
            if existing is None:
                return False
            image.tags.remove(existing)
            return True
        
        if existing is None:
            new = self.tag.tag.with_metadata(tag_origin.set(origin))
            if self._category is not None:
                new = new.with_metadata(tag_category.set(_TAG_CATEGORIES.get(self._category, typing.cast(typing.Any, self._category))))
        else:
            new = existing if keep_origin else existing.with_metadata(tag_origin.set(origin))
        new = new.with_metadata(tag_confidence.set(confidence))
        if new == existing:
            return False
        image.tags.remove(self.tag.tag).add(new)
        return True


def _fit_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    penalty: np.ndarray,
    center: np.ndarray,
    initial: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """
    A logistic regression whose coefficients are pulled towards `center` (rather than towards 0) by an L2 penalty
    (per coefficient). Without labels, the result is `center`.
    
    :param weights: Of the examples (1 by default).
    """
    
    if len(labels) == 0:
        return center.copy()
    
    from scipy.optimize import minimize
    
    y = labels.astype(np.float64)
    x = features.astype(np.float64)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    
    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        z = x @ theta
        diff = theta - center
        # Note: log(1 + e^z) - y * z is the log loss of the logit z
        loss = float(np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.5 * np.sum(penalty * diff * diff))
        gradient = x.T @ (w * (_sigmoid(z) - y)) + penalty * diff
        return loss, gradient
    
    result = minimize(objective, center if initial is None else initial, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    if not result.success:
        logger.debug(f"The logistic regression didn't converge: {result.message}")
    return result.x


def _root_path(image: TaggedImage) -> pathlib.Path:
    return image.parent(-1) or image.path


def _inside(integral: np.ndarray, box: Box) -> int:
    """
    The number of masked pixels in the box, from the mask's integral image.
    """
    
    left, top, right, bottom = box
    return int(integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left])


def _sample_crops(mask: np.ndarray, integral: np.ndarray, count: int, split: bool, rng: np.random.Generator) -> list[tuple[Box, str]]:
    """
    Random crops of an image around its mask (see `CorrectedTag.crops`), up to `count` of each kind: `"containing"`
    (the whole mask), `"outside"` (none of it) and, if `split`, `"split"` (about half of it). Kinds that don't fit
    (e.g. no crop is away from a mask covering most of the image) have fewer crops, or none.
    """
    
    height, width = mask.shape
    total = int(integral[-1, -1])
    if total == 0 or count <= 0:
        return []
    
    ys, xs = np.nonzero(mask)
    mask_left, mask_top, mask_right, mask_bottom = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    min_side = max(16, round(_MIN_CROP * min(width, height)))
    
    def acceptable(box: Box) -> bool:
        box_width, box_height = box[2] - box[0], box[3] - box[1]
        return (
            box_width >= min_side and box_height >= min_side
            and 1 / _MAX_ASPECT <= box_width / box_height <= _MAX_ASPECT
            # Note: Not (nearly) the whole image, which is an example already
            and box_width * box_height <= 0.9 * width * height
        )
    
    def random_box() -> Box:
        box_width, box_height = int(rng.integers(min_side, width + 1)), int(rng.integers(min_side, height + 1))
        left, top = int(rng.integers(0, width - box_width + 1)), int(rng.integers(0, height - box_height + 1))
        return left, top, left + box_width, top + box_height
    
    def containing_box() -> Box:
        return (
            int(rng.integers(0, mask_left + 1)),
            int(rng.integers(0, mask_top + 1)),
            int(rng.integers(mask_right, width + 1)),
            int(rng.integers(mask_bottom, height + 1)),
        )
    
    kinds: list[tuple[str, typing.Callable[[], Box], typing.Callable[[int], bool]]] = [
        ("containing", containing_box, lambda inside: inside >= (1 - _MASK_MARGIN) * total),
        ("outside", random_box, lambda inside: inside <= 0),
    ]
    if split:
        kinds.append(("split", random_box, lambda inside: _SPLIT[0] * total <= inside <= _SPLIT[1] * total))
    
    result: list[tuple[Box, str]] = []
    seen: set[Box] = set()
    for kind, propose, check in kinds:
        found = 0
        for _ in range(100 * count):
            if found >= count:
                break
            box = propose()
            if box in seen or not acceptable(box) or not check(_inside(integral, box)):
                continue
            seen.add(box)
            result.append((box, kind))
            found += 1
    return result


@define(eq=False)
class TagCorrector:
    """
    Corrects an autotagger's predictions of single tags, learning from your labels (see `fit`, and
    `widgets.TagCorrectionWidget` for labeling).
    
    The prediction for a tag is a logistic regression on the autotagger's models' logits for the tag (and for its
    `CorrectedTag.proxies`) and on an image embedding. The coefficients of the models' logits start at the autotagger's
    own weights, and are only pulled away from them by the labels: without labels, the predictions are the
    autotagger's. A few dozen labels recalibrate them for the dataset (often the main systematic error, e.g. a tag
    consistently under-predicted for an artist's style), and more teach the embedding part the actual mistakes. For the
    tags the autotagger doesn't have, the predictions are learned from the embedding (and the proxies) alone.
    
    The fits take milliseconds, so the models are never saved: they're fitted again from the labels (see the widget's
    saved file).
    
    The autotagger's logits and the embedding are computed once and kept in the `store` (the embedding along with the
    logits of the same model, see `TimmTagger.logits_feature`). They're loaded for all the images at once, which takes
    about 130 KB of memory per image with the default ensemble.
    """
    
    ensemble: str | TaggerModel = "pixai_danbooru_v1_wd_v3"
    """
    One of `ClassifierAutotagger.MODELS`, or a model of its own. Only `TimmTagger`s, and `EnsembleTagger`s of them,
    are supported.
    """
    embedding: Feature | None = None
    """
    Defaults to the WD tagger's (`TimmEmbedding.wd_tagger`), which is computed along with its logits.
    """
    store: FeatureStore = field(default=FeatureStore.DEFAULT_PATH, converter=FeatureStore.cast)
    device: str | None = None
    """
    For the models (see `timm_model.resolve_device`). Not used for an `embedding` given explicitly.
    """
    embedding_regularization: float = 10.0
    """
    How strongly the embedding's coefficients are pulled towards 0 (the strength of the L2 penalty). Higher values
    need more labels to learn from the embedding, and generalize better.
    """
    prior_regularization: float = 1.0
    """
    How strongly the coefficients of the autotagger's models (and the intercept) are pulled towards the autotagger's
    own weights (and 0).
    """
    proxy_regularization: float = 1.0
    folds: int = 5
    """
    The number of cross-validation folds (fewer with few labels), for `TagModel.report`. The folds keep the images made
    from the same image (e.g. crops) together. 0 disables the cross-validation.
    """
    
    _evidence: _Evidence | None = field(default=None, init=False, repr=False)
    _evidence_key: tuple[pathlib.Path, ...] | None = field(default=None, init=False, repr=False)
    _mask_cache: dict[str, tuple[np.ndarray, np.ndarray]] = field(factory=dict, init=False, repr=False)
    """
    By mask digest, see `_mask_array`.
    """
    _crop_boxes: dict[tuple[str, int, bool], list[tuple[Box, bool, float]]] = field(factory=dict, init=False, repr=False)
    _crop_values: dict[tuple[str | None, Box], list[np.ndarray]] = field(factory=dict, init=False, repr=False)
    """
    The features of the crops (the embedding, then the logits of each member), by file version and box.
    """
    _sizes: dict[pathlib.Path, tuple[int, int]] = field(factory=dict, init=False, repr=False)
    
    def __attrs_post_init__(self) -> None:
        if self.embedding is None:
            from sd_toolkit.embeddings import TimmEmbedding
            
            self.embedding = TimmEmbedding.wd_tagger(device=self.device)
    
    @property
    def tagger_model(self) -> TaggerModel:
        if isinstance(self.ensemble, str):
            if self.ensemble not in ClassifierAutotagger.MODELS:
                raise ValueError(f"Unknown model {self.ensemble!r}, expected one of {list(ClassifierAutotagger.MODELS)}")
            return ClassifierAutotagger.MODELS[self.ensemble]
        return self.ensemble
    
    def _members(self) -> list[tuple[str, TimmTagger, float, float | None]]:
        """
        :returns: The name, the model, the weight and the calibration threshold (if any) of each member.
        """
        
        model = self.tagger_model
        if isinstance(model, EnsembleTagger):
            members = [(member, weight) for member, weight in model.members]
            calibration = list(model.calibration) if model.calibration is not None else [None] * len(members)
        else:
            members = [(model, 1.0)]
            calibration = [None]
        
        names = {id(value): key for key, value in ClassifierAutotagger.MODELS.items()}
        result = []
        for (member, weight), threshold in zip(members, calibration):
            if not isinstance(member, TimmTagger):
                raise TypeError(f"Only `TimmTagger`s are supported, got {member!r}")
            name = names.get(id(member), member.model_name.removeprefix("hf_hub:").rsplit("/", 1)[-1])
            result.append((name, member, weight, threshold))
        return result
    
    def knows(self, tag: CorrectedTag | TagLike) -> bool:
        """
        Whether the autotagger has the tag (otherwise it's learned from the embedding and the proxies alone).
        """
        
        name = normalize_tag_name(CorrectedTag.cast(tag).tag.tag)
        return any(
            normalize_tag_name(label) == name and category != "rating"
            for _, member, _, _ in self._members()
            for label, category in zip(member.labels.names, member.labels.categories)
        )
    
    def evidence(self, images: typing.Sequence[TaggedImage], *, progressbar: typing.Callable = lambda x: x) -> _Evidence:
        """
        Computes (or loads) the features of the images. The last result is kept, for the same list of images.
        """
        
        key = tuple(image.path for image in images)
        if self._evidence is not None and self._evidence_key == key:
            return self._evidence
        
        members = self._members()
        assert self.embedding is not None
        logit_features = [member.logits_feature(device=self.device) for _, member, _, _ in members]
        values = self.store.compute(images, [self.embedding, *logit_features], progressbar=progressbar)
        
        valid = np.array([all(values[feature][idx] is not None for feature in values) for idx in range(len(images))], dtype=bool)
        if not valid.all():
            logger.warning(f"{np.count_nonzero(~valid)} images have no features, they won't be predicted")
        
        embedding_values = values[self.embedding]
        dim = next((value.shape[0] for value in embedding_values if value is not None), 0)
        embeddings = np.zeros((len(images), dim), dtype=np.float32)
        for idx, value in enumerate(embedding_values):
            if valid[idx]:
                embeddings[idx] = value
        mean = scale = None
        if valid.any():
            mean = embeddings[valid].mean(axis=0)
            scale = embeddings[valid].std(axis=0) + 1e-6
            embeddings[valid] = (embeddings[valid] - mean) / scale
        
        evidence_members = []
        for (name, member, weight, threshold), feature in zip(members, logit_features):
            labels = member.labels
            index = {
                normalize_tag_name(label): column
                for column, (label, category) in enumerate(zip(labels.names, labels.categories))
                if category != "rating"
            }
            if threshold is not None:
                shift = np.full(len(labels.names), float(_logit(threshold)), dtype=np.float32)
            else:
                shift = np.array([float(_logit(labels.thresholds.get(category, 0.5))) for category in labels.categories], dtype=np.float32)
            logits = np.zeros((len(images), len(labels.names)), dtype=np.float16)
            for idx, value in enumerate(values[feature]):
                if valid[idx]:
                    if value is None or value.shape[0] != len(labels.names):
                        raise ValueError(f"Unexpected logits of {name} for {images[idx].path}: {None if value is None else value.shape}")
                    logits[idx] = value
            evidence_members.append(_Member(
                name=name,
                weight=weight,
                index=index,
                categories=labels.categories,
                shift=shift,
                logits=logits,
            ))
        # Note: Frees the arrays read from the store before the next call
        del values
        
        self._evidence = _Evidence(images=list(images), valid=valid, embeddings=embeddings, members=evidence_members, mean=mean, scale=scale)
        self._evidence_key = key
        return self._evidence
    
    def fit(
        self,
        images: typing.Sequence[TaggedImage],
        tag: CorrectedTag | TagLike,
        labels: LabelsLike,
        *,
        masks: typing.Mapping[pathlib.Path, Mask] | None = None,
        trust_confirmed: bool = True,
        progressbar: typing.Callable = lambda x: x,
    ) -> TagModel:
        """
        Learns to predict a tag from the labels.
        
        The labels of the images made from the labeled ones by cropping and resizing (see `Dataset.crop`) are inferred
        (unless they have labels of their own): the crops of an image without the tag don't have it either, and those
        of an image with it have it if they contain all of its mask, and don't if they're away from it (otherwise
        they're ambiguous, see `CorrectedTag.split_crops`). See `TagLabel.inferred`.
        
        :param images: The images to predict the tag for (including the labeled ones).
        :param labels: By image path. The images without one are predicted.
        :param masks: Masks of the tag (covering everything that makes it apply), by image path. For the images
            labeled with the tag, they add crops as training examples (see `CorrectedTag.crops`), and labels for the
            images cropped from them (see above). Ignored for the other images.
        :param trust_confirmed: Whether the unlabeled images with the tag confirmed (with a confidence of 1, e.g. from a
            review, or a booru's) count as labeled with it. Such tags are never changed by `TagModel.apply` anyway.
        :param progressbar: See `FeatureStore.compute`.
        """
        
        tag = CorrectedTag.cast(tag)
        evidence = self.evidence(images, progressbar=progressbar)
        name = normalize_tag_name(tag.tag.tag)
        count = len(evidence.images)
        masks = masks if masks is not None else {}
        
        features, member_logits, member_weights, member_names = self._design(evidence, name, tag)
        ensemble = member_logits @ member_weights if member_weights.size else None
        sizes = (member_logits.shape[1], len(tag.proxies), evidence.embeddings.shape[1], 1)
        penalty = np.concatenate([
            np.full(sizes[0], self.prior_regularization),
            np.full(sizes[1], self.proxy_regularization),
            np.full(sizes[2], self.embedding_regularization),
            [self.prior_regularization],
        ])
        center = np.concatenate([member_weights, np.zeros(sizes[1] + sizes[2] + 1)])
        
        own_labels = {path: TagLabel.cast(label) for path, label in labels.items() if label is not None}
        all_labels = self._derived_labels(evidence.images, own_labels, masks, tag) | own_labels
        
        kinds = np.full(count, _Kind.UNLABELED, dtype=np.int8)
        label_values = np.full(count, np.nan, dtype=np.float32)
        random = np.zeros(count, dtype=bool)
        inferred = np.zeros(count, dtype=bool)
        present = np.zeros(count, dtype=bool)
        for idx, image in enumerate(evidence.images):
            existing = image.tags.find_only_or(tag.tag, None)
            present[idx] = existing is not None
            label = all_labels.get(image.path)
            if label is not None:
                random[idx] = label.random
                inferred[idx] = label.inferred
                if label.present is None:
                    kinds[idx] = _Kind.AMBIGUOUS
                else:
                    kinds[idx] = _Kind.LABELED
                    label_values[idx] = float(label.present)
            elif trust_confirmed and existing is not None and tag_confidence.of(existing) >= 1:
                kinds[idx] = _Kind.CONFIRMED
                label_values[idx] = 1.0
        
        training = ~np.isnan(label_values) & evidence.valid
        
        # The crops of the images labeled with the tag, along their mask
        crops: list[tuple[int, Box, bool, float]] = []
        if tag.crops > 0:
            for row in np.flatnonzero(training & (label_values == 1) & ~inferred):
                mask = masks.get(evidence.images[row].path)
                if mask is not None:
                    crops.extend((int(row), box, crop_present, weight) for box, crop_present, weight in self._mask_crops(mask, tag))
        crop_features = np.zeros((0, features.shape[1]), dtype=np.float32)
        if crops:
            crop_evidence = self._crop_evidence(evidence, [(evidence.images[row], box) for row, box, _, _ in crops], progressbar=progressbar)
            crop_features = self._design(crop_evidence, name, tag)[0]
            kept = np.flatnonzero(crop_evidence.valid)
            crops = [crops[idx] for idx in kept]
            crop_features = crop_features[kept]
        crop_labels = np.array([float(crop_present) for _, _, crop_present, _ in crops], dtype=np.float32)
        crop_weights = np.array([weight for _, _, _, weight in crops])
        crop_rows = np.array([row for row, _, _, _ in crops], dtype=int)
        
        theta = _fit_logistic(
            np.concatenate([features[training], crop_features]),
            np.concatenate([label_values[training], crop_labels]),
            penalty,
            center,
            weights=np.concatenate([np.ones(int(training.sum())), crop_weights]),
        )
        logits = np.where(evidence.valid, features @ theta, np.nan)
        
        out_of_fold = None
        if self.folds > 1:
            out_of_fold = self._cross_validate(
                evidence.images, features, label_values, training, penalty, center, theta,
                crops=(crop_features, crop_labels, crop_weights, crop_rows),
            )
        
        return TagModel(
            tag=tag,
            images=evidence.images,
            rows={image.path: idx for idx, image in enumerate(evidence.images)},
            valid=evidence.valid,
            logits=logits,
            ensemble=None if ensemble is None else np.where(evidence.valid, ensemble, np.nan),
            member_names=member_names,
            member_logits=member_logits,
            kinds=kinds,
            labels=label_values,
            random=random,
            inferred=inferred,
            present=present,
            out_of_fold=out_of_fold,
            category=evidence.category(name),
            predicts=ensemble is not None or bool((label_values[training] == 1).any() and (label_values[training] == 0).any()),
            crops=[(evidence.images[row].path, box, crop_present) for row, box, crop_present, _ in crops],
        )
    
    def _design(self, evidence: _Evidence, name: str, tag: CorrectedTag) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """
        :returns: The inputs of the regression for each image (the members' logits of the tag, the proxies' logits, the
            embedding and 1, for the intercept), the members' logits of the tag, their weights and their names.
        """
        
        count = len(evidence.images)
        member_logits, member_weights, member_names = evidence.member_logits(name)
        proxies = []
        for proxy in tag.proxies:
            logits = evidence.ensemble_logit(normalize_tag_name(proxy))
            if logits is None:
                raise ValueError(f"The autotagger doesn't have the proxy {proxy!r}")
            proxies.append(logits)
        proxy_logits = np.stack(proxies, axis=1) if proxies else np.zeros((count, 0), dtype=np.float32)
        
        features = np.concatenate([
            member_logits,
            proxy_logits,
            evidence.embeddings,
            np.ones((count, 1), dtype=np.float32),
        ], axis=1)
        return features, member_logits, member_weights, member_names
    
    def _cross_validate(
        self,
        images: list[TaggedImage],
        features: np.ndarray,
        labels: np.ndarray,
        training: np.ndarray,
        penalty: np.ndarray,
        center: np.ndarray,
        theta: np.ndarray,
        *,
        crops: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray | None:
        """
        :param crops: The features, the labels, the weights and the source rows of the crops trained on. They're only
            used for training, in the folds of their sources.
        """
        
        rows = np.flatnonzero(training)
        groups = [_root_path(images[row]) for row in rows]
        unique = list(dict.fromkeys(groups))
        folds = min(self.folds, len(unique))
        if folds < 2:
            return None
        
        # Note: Whole groups go to the same fold, so that e.g. crops don't leak their original's label
        order = np.random.default_rng(0).permutation(len(unique))
        fold_of_group = {group: int(order[idx]) % folds for idx, group in enumerate(unique)}
        fold_of_row = np.array([fold_of_group[group] for group in groups])
        crop_features, crop_labels, crop_weights, crop_rows = crops
        fold_of_crop = np.array([fold_of_group[_root_path(images[row])] for row in crop_rows], dtype=int)
        
        result = np.full(len(images), np.nan)
        for fold in range(folds):
            train, test = rows[fold_of_row != fold], rows[fold_of_row == fold]
            train_crops = fold_of_crop != fold
            fold_theta = _fit_logistic(
                np.concatenate([features[train], crop_features[train_crops]]),
                np.concatenate([labels[train], crop_labels[train_crops]]),
                penalty,
                center,
                initial=theta,
                weights=np.concatenate([np.ones(len(train)), crop_weights[train_crops]]),
            )
            result[test] = features[test] @ fold_theta
        return result
    
    # Masks
    
    def _mask_array(self, mask: Mask) -> tuple[np.ndarray, np.ndarray]:
        """
        :returns: The mask (thresholded) and its integral image (with a leading row and column of zeros), cached.
        """
        
        cached = self._mask_cache.get(mask.digest)
        if cached is None:
            array = np.asarray(mask.image.convert("L")) > 127
            integral = np.zeros((array.shape[0] + 1, array.shape[1] + 1), dtype=np.int64)
            integral[1:, 1:] = array.cumsum(axis=0).cumsum(axis=1)
            cached = self._mask_cache[mask.digest] = (array, integral)
        return cached
    
    def _mask_crops(self, mask: Mask, tag: CorrectedTag) -> list[tuple[Box, bool, float]]:
        """
        :returns: The crops made from a mask (see `CorrectedTag.crops`): the box, whether the tag is in it, and its
            weight (each kind weighs as much as the image in total).
        """
        
        key = (mask.digest, tag.crops, tag.split_crops)
        cached = self._crop_boxes.get(key)
        if cached is None:
            array, integral = self._mask_array(mask)
            # Note: Seeded by the mask, so that the crops (and their cached features) stay the same
            rng = np.random.default_rng(zlib.crc32(mask.digest.encode()))
            boxes = _sample_crops(array, integral, tag.crops, tag.split_crops, rng)
            counts: dict[str, int] = {}
            for _, kind in boxes:
                counts[kind] = counts.get(kind, 0) + 1
            cached = self._crop_boxes[key] = [(box, kind != "outside", 1 / counts[kind]) for box, kind in boxes]
        return cached
    
    def _crop_evidence(self, evidence: _Evidence, crops: list[tuple[TaggedImage, Box]], *, progressbar: typing.Callable) -> _Evidence:
        """
        The features of the crops of images (kept in the store, and in memory), standardized like `evidence`.
        """
        
        members = self._members()
        assert self.embedding is not None
        features = [self.embedding, *(member.logits_feature(device=self.device) for _, member, _, _ in members)]
        
        def key(image: TaggedImage, box: Box) -> tuple[str | None, Box]:
            return FeatureStore.file_key(image.path), box
        
        missing = [(image, box) for image, box in crops if key(image, box) not in self._crop_values]
        if missing:
            values = self.store.compute([image for image, _ in missing], features, boxes=[box for _, box in missing], progressbar=progressbar)
            for idx, (image, box) in enumerate(missing):
                row = [values[feature][idx] for feature in features]
                # Note: Failures aren't kept, in case they're transient
                if all(value is not None for value in row):
                    self._crop_values[key(image, box)] = typing.cast(list[np.ndarray], row)
        
        entries = [self._crop_values.get(key(image, box)) for image, box in crops]
        valid = np.array([entry is not None for entry in entries], dtype=bool)
        dim = evidence.embeddings.shape[1]
        embeddings = np.zeros((len(crops), dim), dtype=np.float32)
        member_logits = [np.zeros((len(crops), member.logits.shape[1]), dtype=np.float16) for member in evidence.members]
        for idx, entry in enumerate(entries):
            if entry is None:
                continue
            embeddings[idx] = entry[0]
            for member_idx, values in enumerate(entry[1:]):
                member_logits[member_idx][idx] = values
        if evidence.mean is not None and evidence.scale is not None:
            embeddings[valid] = (embeddings[valid] - evidence.mean) / evidence.scale
        
        return _Evidence(
            images=[image for image, _ in crops],
            valid=valid,
            embeddings=embeddings,
            members=[attrs.evolve(member, logits=logits) for member, logits in zip(evidence.members, member_logits)],
            mean=evidence.mean,
            scale=evidence.scale,
        )
    
    def _derived_labels(
        self,
        images: list[TaggedImage],
        labels: dict[pathlib.Path, TagLabel],
        masks: typing.Mapping[pathlib.Path, Mask],
        tag: CorrectedTag,
    ) -> dict[pathlib.Path, TagLabel]:
        """
        The labels inferred for the images made from labeled ones (see `fit`).
        """
        
        by_path = {image.path: image for image in images}
        result: dict[pathlib.Path, TagLabel] = {}
        for image in images:
            if image.path in labels or not image.derived_from:
                continue
            # The closest of the images it was made from with a label of your own
            ancestor = next(
                (path for path in reversed(image.derived_from) if (label := labels.get(path)) is not None and label.present is not None and not label.inferred),
                None,
            )
            if ancestor is None:
                continue
            region = self._region(image, ancestor, by_path)
            if region is None:
                continue
            if not labels[ancestor].present:
                result[image.path] = TagLabel(False, inferred=True)
                continue
            
            mask = masks.get(ancestor)
            if mask is None:
                continue
            array, integral = self._mask_array(mask)
            total = integral[-1, -1]
            if total == 0:
                continue
            height, width = array.shape
            left, top, right, bottom = (
                max(0, min(width, round(region[0]))),
                max(0, min(height, round(region[1]))),
                max(0, min(width, round(region[2]))),
                max(0, min(height, round(region[3]))),
            )
            fraction = _inside(integral, (left, top, right, bottom)) / total
            if fraction >= 1 - _MASK_MARGIN:
                present = True
            elif fraction <= _MASK_MARGIN:
                present = False
            elif tag.split_crops and _SPLIT[0] <= fraction <= _SPLIT[1]:
                present = True
            else:
                present = None
            result[image.path] = TagLabel(present, inferred=True)
        return result
    
    def _region(self, image: TaggedImage, ancestor: pathlib.Path, by_path: dict[pathlib.Path, TaggedImage]) -> tuple[float, float, float, float] | None:
        """
        The part of `ancestor` that `image` shows, in its pixels, if `image` was made from it by cropping and resizing
        only (`None` otherwise, or if the images in between aren't in `by_path`).
        """
        
        chain = (*image.derived_from, image.path)
        source = by_path.get(ancestor)
        if source is None:
            return None
        width, height = self._size(source)
        region = (0.0, 0.0, float(width), float(height))
        current = (width, height)
        for path in chain[chain.index(ancestor) + 1:]:
            step = image if path == image.path else by_path.get(path)
            if step is None:
                return None
            box = img_crop_box.of(step)
            if box is not None:
                scale_x = (region[2] - region[0]) / current[0]
                scale_y = (region[3] - region[1]) / current[1]
                region = (
                    region[0] + box[0] * scale_x,
                    region[1] + box[1] * scale_y,
                    region[0] + box[2] * scale_x,
                    region[1] + box[3] * scale_y,
                )
                current = (box[2] - box[0], box[3] - box[1])
            elif img_resized.of(step):
                current = self._size(step)
            else:
                # Note: Other edits may change what's in the image
                return None
        return region
    
    def _size(self, image: TaggedImage) -> tuple[int, int]:
        size = self._sizes.get(image.path)
        if size is None:
            size = self._sizes[image.path] = image.size()
        return size
    
    def fit_all(
        self,
        images: typing.Sequence[TaggedImage],
        labels: typing.Mapping[CorrectedTag | TagLike, LabelsLike],
        **kwargs: typing.Any,
    ) -> list[TagModel]:
        """
        `fit` for several tags, e.g. to `apply` them all.
        """
        
        return [self.fit(images, tag, tag_labels, **kwargs) for tag, tag_labels in labels.items()]
    
    def audit(
        self,
        images: typing.Sequence[TaggedImage],
        *,
        reviewed: typing.Iterable[TaggedImage] = (),
        exclusive: typing.Iterable[typing.Iterable[str]] = (),
        characters: bool = True,
        database: DanbooruTagDatabase | None = None,
        categories: typing.Collection[LabelCategory] | None = ("general", "character"),
        progressbar: typing.Callable = lambda x: x,
    ) -> TagAudit:
        """
        Finds the tags worth correcting on the images (see `TagAudit`), from the same features as `fit` (so it's quick
        once they're computed).
        
        :param reviewed: Images whose tags were fully reviewed, e.g. a random sample of 20-30 images checked in the
            tag editor: their tags are taken as correct for every tag the autotagger has, present or absent. The
            most reliable way to find the systematic errors.
        :param exclusive: Groups of tags of which at most one is expected per image, e.g. `[["short_hair",
            "long_hair"]]` for a dataset of solo images. The counts of characters (`1girl`, `2girls`, `solo`, ...) are
            always checked.
        :param characters: Whether to check the counts of girls and boys against the characters recognized (by
            their typical tags in the tag database).
        :param database: For `characters`. Defaults to `Config.danbooru_tag_database`.
        :param categories: The categories of the tags to audit (`None` for all of them).
        :param progressbar: See `FeatureStore.compute`.
        """
        
        from sd_toolkit.autotag.audit import audit
        
        if characters and database is None:
            from sd_toolkit.config import Config
            
            database = Config.get().danbooru_tag_database
        
        return audit(
            self.evidence(images, progressbar=progressbar),
            reviewed=list(reviewed),
            exclusive=exclusive,
            database=database if characters else None,
            categories=categories,
        )
    
    def unload_models(self) -> None:
        """
        Frees the memory of the models (they're only needed for the images whose features aren't in the store yet).
        """
        
        assert self.embedding is not None
        self.embedding.unload()
        for _, member, _, _ in self._members():
            member.unload()


__all__ = [
    "CORRECTION_ORIGIN",
    "CorrectedTag",
    "TagLabel",
    "LabelsLike",
    "Box",
    "TagCorrectionReport",
    "TagModel",
    "TagCorrector",
]

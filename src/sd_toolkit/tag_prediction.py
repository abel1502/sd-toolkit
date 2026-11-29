"""
Predicts tags from image embeddings (see `embeddings`), learned from your own tagging: e.g. tags that danbooru doesn't
have, or that the autotaggers get wrong on your images. See `TagPredictor`.
"""

import typing
import pathlib
import json

import numpy as np
import pandas as pd
from attrs import define, field
from loguru import logger

from sd_toolkit.dataset import TaggedImage
from sd_toolkit.tags import Tag, Tags, tag_confidence, tag_origin
from sd_toolkit.features import Feature, FeatureStore
from sd_toolkit.autotag.autotagger import Autotagger, AutotaggerConfig


@define(kw_only=True)
class TagPredictorConfig(AutotaggerConfig):
    origin: str = "tag_predictor"
    
    threshold: float | None = None
    """
    The probability above which the tags are predicted. `None` uses each tag's own threshold (see
    `TagPredictor.report`).
    """
    
    tags: typing.Collection[str] | None = None
    """
    Only predict these tags. `None` means all of them.
    """


@define(eq=False)
class TagPredictor(Autotagger[TagPredictorConfig]):
    """
    A logistic regression per tag on the image embeddings (a "linear probe"), trained on your tagged images with `fit`.
    Logistic regressions are a strong baseline on embeddings, fast enough to be retrained after each round of
    corrections, and their probabilities are reasonably calibrated.
    
    `fit` also cross-validates the models, which gives a report of how well each tag is learned (`report`), a threshold
    for each tag, and the tags of the training images that the models disagree with (`review`): the likely mistakes or
    omissions of the tagging.
    
    As an autotagger, it adds the predicted tags (see `TagPredictorConfig`).
    
    Note: The images that aren't tagged with a tag are taken as negative examples, so the training images should be
    fully tagged for the tags being learned (see `fit`'s `tags`).
    """
    
    CONFIG_CLASS: typing.ClassVar[type[TagPredictorConfig]] = TagPredictorConfig
    
    feature: Feature = field(factory=lambda: _default_feature())
    """
    The embedding the predictions are based on. Defaults to the WD tagger's (`TimmEmbedding.wd_tagger`).
    """
    store: FeatureStore = field(default=FeatureStore.DEFAULT_PATH, converter=FeatureStore.cast)
    """
    Where the embeddings are cached (see `FeatureStore`).
    """
    regularization: float = 10.0
    """
    The inverse of scikit-learn's `C`: higher values give smoother models, which generalize better from few examples.
    """
    folds: int = 5
    """
    The number of cross-validation folds (fewer for tags with fewer examples). 0 disables the cross-validation, along
    with `report`, `review` and the per-tag thresholds (0.5 is used instead).
    """
    workers: int | None = None
    """
    The number of threads training the models. Defaults to the number of CPUs.
    """
    
    _tags: list[str] = field(factory=list, init=False)
    _mean: np.ndarray | None = field(default=None, init=False)
    _scale: np.ndarray | None = field(default=None, init=False)
    _coef: np.ndarray | None = field(default=None, init=False)
    """
    `(tags, features)`.
    """
    _intercept: np.ndarray | None = field(default=None, init=False)
    _thresholds: np.ndarray | None = field(default=None, init=False)
    _report: pd.DataFrame | None = field(default=None, init=False)
    _review: tuple[list[TaggedImage], np.ndarray, np.ndarray, np.ndarray] | None = field(default=None, init=False)
    """
    The training images, their labels, their out-of-fold probabilities, and which labels were used (see `fit`'s
    `ignore`).
    """
    
    @property
    def tags(self) -> list[str]:
        return list(self._tags)
    
    @property
    def report(self) -> pd.DataFrame:
        """
        For each tag (sorted by average precision): the number of `positives`, the cross-validated `average_precision`
        (the area under the precision-recall curve, 1 being perfect, and the share of positives being chance), and the
        `threshold` maximizing the F1 score, with its `precision`, `recall` and `f1`.
        """
        
        if self._report is None:
            raise ValueError("No report: the predictor wasn't fitted with cross-validation")
        return self._report
    
    def _embeddings(self, images: typing.Sequence[TaggedImage], progressbar: typing.Callable) -> tuple[np.ndarray, np.ndarray]:
        """
        :returns: The embeddings (zeros for the images without one) and the mask of the images with one.
        """
        
        values = self.store.compute(images, [self.feature], progressbar=progressbar)[self.feature]
        valid = np.array([value is not None for value in values], dtype=bool)
        if not valid.any():
            raise ValueError("None of the images has an embedding")
        dim = next(value for value in values if value is not None).shape[0]
        x = np.zeros((len(values), dim), dtype=np.float32)
        for idx, value in enumerate(values):
            if value is not None:
                x[idx] = value
        return x, valid
    
    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (x - self._mean) / self._scale
    
    def fit(
        self,
        images: typing.Sequence[TaggedImage],
        tags: typing.Iterable[str] | None = None,
        *,
        min_positives: int = 5,
        is_label: typing.Callable[[Tag], bool] = lambda tag: True,
        weights: typing.Sequence[float] | None = None,
        ignore: typing.Callable[[TaggedImage, str], bool] | None = None,
        progressbar: typing.Callable = lambda x: x,
    ) -> typing.Self:
        """
        Trains the models (replacing the previous ones).
        
        :param tags: The tags to learn (by name). Defaults to all the tags of the images with at least `min_positives`
            positive and negative examples.
        :param is_label: Which of the images' tags count as labels, e.g. to ignore the tags from autotaggers:
            `lambda tag: sdt.tag_origin.of(tag) != "ai"`.
        :param weights: The weight of each image, e.g. to train on an autotagger's tags (as approximate labels) along
            with fewer, more trusted, manually tagged images.
        :param ignore: Whether an image is left out of the training of a tag (as neither a positive nor a negative
            example), e.g. the images tagged by an autotagger, for the tags that it's known to get wrong.
        :param progressbar: See `FeatureStore.compute`.
        """
        
        from sklearn.metrics import average_precision_score, precision_recall_curve
        
        images = list(images)
        x, valid = self._embeddings(images, progressbar)
        if not valid.all():
            logger.warning(f"Ignoring {np.count_nonzero(~valid)} images without an embedding")
        images = [image for image, ok in zip(images, valid) if ok]
        x = x[valid]
        sample_weight = np.asarray(weights, dtype=np.float64)[valid] if weights is not None else None
        
        image_tags = [{tag.tag for tag in image.tags if is_label(tag)} for image in images]
        explicit_tags = tags is not None
        if tags is None:
            tags = sorted({name for names in image_tags for name in names})
        else:
            tags = list(dict.fromkeys(tags))
        
        y = np.array([[name in names for name in tags] for names in image_tags], dtype=bool).reshape(len(images), len(tags))
        known = np.ones(y.shape, dtype=bool)
        if ignore is not None:
            for row, image in enumerate(images):
                for column, name in enumerate(tags):
                    known[row, column] = not ignore(image, name)
        positives = (y & known).sum(axis=0)
        negatives = (~y & known).sum(axis=0)
        if explicit_tags:
            for name, positive, negative in zip(tags, positives, negatives):
                if positive < 2 or negative < 2:
                    raise ValueError(f"{name!r} needs at least 2 positive and 2 negative examples (has {positive} and {negative})")
        else:
            selected = (positives >= min_positives) & (negatives >= min_positives)
            tags = [name for name, ok in zip(tags, selected) if ok]
            y, known, positives = y[:, selected], known[:, selected], positives[selected]
        if not tags:
            raise ValueError("No tags to learn")
        
        self._mean = x.mean(axis=0)
        self._scale = x.std(axis=0) + 1e-6
        xs = self._standardize(x)
        
        oof = np.full(y.shape, np.nan, dtype=np.float32)
        coef = np.zeros((len(tags), x.shape[1]), dtype=np.float32)
        intercept = np.zeros(len(tags), dtype=np.float32)
        
        def train(column: int) -> None:
            rows = known[:, column]
            labels = y[rows, column]
            weight = sample_weight[rows] if sample_weight is not None else None
            if self.folds > 0:
                oof[rows, column] = self._cross_validate(xs[rows], labels, weight)
            model = self._model().fit(xs[rows], labels, sample_weight=weight)
            coef[column] = model.coef_[0]
            intercept[column] = model.intercept_[0]
        
        self._run(train, range(len(tags)), progressbar)
        
        self._tags = list(tags)
        self._coef = coef
        self._intercept = intercept
        self._report = None
        self._review = None
        self._thresholds = np.full(len(tags), 0.5, dtype=np.float32)
        if self.folds > 0:
            rows = []
            for column, name in enumerate(tags):
                labeled = known[:, column]
                labels, probabilities = y[labeled, column], oof[labeled, column]
                precision, recall, thresholds = precision_recall_curve(labels, probabilities)
                f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
                # Note: The last point of the curve has no threshold
                best = int(np.argmax(f1[:-1]))
                self._thresholds[column] = thresholds[best]
                rows.append(dict(
                    tag=name,
                    positives=int(positives[column]),
                    average_precision=float(average_precision_score(labels, probabilities)),
                    threshold=float(thresholds[best]),
                    precision=float(precision[best]),
                    recall=float(recall[best]),
                    f1=float(f1[best]),
                ))
            self._report = pd.DataFrame(rows).set_index("tag").sort_values("average_precision", ascending=False)
            self._review = (images, y, oof, known)
        return self
    
    def _model(self) -> typing.Any:
        from sklearn.linear_model import LogisticRegression
        
        return LogisticRegression(C=1 / self.regularization, class_weight="balanced", max_iter=2000)
    
    def _cross_validate(self, x: np.ndarray, labels: np.ndarray, sample_weight: np.ndarray | None) -> np.ndarray:
        from sklearn.model_selection import StratifiedKFold
        
        folds = min(self.folds, int(labels.sum()), int((~labels).sum()))
        result = np.zeros(len(labels), dtype=np.float32)
        for train, test in StratifiedKFold(n_splits=max(folds, 2), shuffle=True, random_state=0).split(x, labels):
            weight = sample_weight[train] if sample_weight is not None else None
            result[test] = self._model().fit(x[train], labels[train], sample_weight=weight).predict_proba(x[test])[:, 1]
        return result
    
    def _run(self, func: typing.Callable[[int], None], items: range, progressbar: typing.Callable) -> None:
        import concurrent.futures
        
        # Note: Threads are enough, since scikit-learn's solvers and numpy release the GIL for most of the work
        with concurrent.futures.ThreadPoolExecutor(self.workers) as executor:
            futures = [executor.submit(func, item) for item in items]
            for future in progressbar(futures):
                future.result()
    
    def _check_fitted(self) -> None:
        if self._coef is None:
            raise ValueError("The predictor isn't fitted")
    
    def predict_proba(self, images: typing.Sequence[TaggedImage], *, progressbar: typing.Callable = lambda x: x) -> pd.DataFrame:
        """
        :returns: The probability of each tag (columns) for each image (rows, in order), NaN for the images without an
            embedding.
        """
        
        self._check_fitted()
        x, valid = self._embeddings(images, progressbar)
        logits = self._standardize(x) @ self._coef.T + self._intercept
        probabilities = 1 / (1 + np.exp(-logits))
        probabilities[~valid] = np.nan
        return pd.DataFrame(probabilities, columns=self._tags)
    
    def _predicted_tags(self, probabilities: pd.Series, config: TagPredictorConfig) -> Tags:
        result = Tags()
        for column, name in enumerate(self._tags):
            if config.tags is not None and name not in config.tags:
                continue
            probability = float(probabilities.iloc[column])
            threshold = config.threshold if config.threshold is not None else float(self._thresholds[column])
            if probability >= threshold:
                result.add(Tag(name).with_metadata(tag_origin.set(config.origin), tag_confidence.set(probability)))
        return result
    
    @typing.override
    def get_tags(self, image: TaggedImage, config: TagPredictorConfig) -> Tags:
        probabilities = self.predict_proba([image]).iloc[0]
        if probabilities.isna().any():
            return Tags()
        return self._predicted_tags(probabilities, config)
    
    @typing.override
    def autotag_dataset[T: typing.Sequence[TaggedImage]](
        self,
        dataset: T,
        config: TagPredictorConfig,
        *,
        progressbar: typing.Callable[[T], typing.Iterable[TaggedImage]] = lambda x: x,
    ) -> T:
        # Note: All at once, since the embeddings are computed in batches
        probabilities = self.predict_proba(dataset, progressbar=progressbar)
        for idx, image in enumerate(dataset):
            row = probabilities.iloc[idx]
            if not row.isna().any():
                image.tags.add(self._predicted_tags(row, config))
        return dataset
    
    def review(self, *, min_difference: float = 0.5) -> pd.DataFrame:
        """
        The tags of the training images that the cross-validated models disagree with: the missing tags with a high
        probability, and the present ones with a low probability (likely mistakes or omissions of the tagging, or
        hard cases).
        
        :param min_difference: How much the probability must differ from the label (0 or 1).
        :returns: The `image`, `tag`, whether it's `present` and its `probability`, sorted by decreasing difference.
        """
        
        if self._review is None:
            raise ValueError("Nothing to review: the predictor wasn't fitted with cross-validation")
        images, y, oof, known = self._review
        difference = np.abs(y.astype(np.float32) - oof)
        rows, columns = np.nonzero(known & (np.nan_to_num(difference, nan=0.0) >= min_difference))
        order = np.argsort(-difference[rows, columns], kind="stable")
        return pd.DataFrame(dict(
            image=[images[idx] for idx in rows[order]],
            tag=[self._tags[column] for column in columns[order]],
            present=y[rows[order], columns[order]],
            probability=oof[rows[order], columns[order]],
        ))
    
    def save(self, path: pathlib.Path | str) -> None:
        """
        Saves the trained models (not the cross-validation data used by `review`), see `load`.
        """
        
        self._check_fitted()
        np.savez_compressed(
            path,
            meta=np.array(json.dumps(dict(feature=self.feature.name, tags=self._tags))),
            mean=self._mean,
            scale=self._scale,
            coef=self._coef,
            intercept=self._intercept,
            thresholds=self._thresholds,
            report=np.array(self._report.reset_index().to_json(orient="records") if self._report is not None else ""),
        )
    
    @classmethod
    def load(cls, path: pathlib.Path | str, feature: Feature | None = None, **kwargs: typing.Any) -> typing.Self:
        """
        :param feature: Must be the one the models were trained on. Defaults to the WD tagger's embedding.
        :param kwargs: The other fields.
        """
        
        result = cls(feature=feature if feature is not None else _default_feature(), **kwargs)
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            if meta["feature"] != result.feature.name:
                raise ValueError(f"The models were trained on {meta["feature"]!r}, not {result.feature.name!r}")
            result._tags = meta["tags"]
            result._mean = data["mean"]
            result._scale = data["scale"]
            result._coef = data["coef"]
            result._intercept = data["intercept"]
            result._thresholds = data["thresholds"]
            report = str(data["report"])
            if report:
                result._report = pd.DataFrame(json.loads(report)).set_index("tag")
        return result


def _default_feature() -> Feature:
    from sd_toolkit.embeddings import TimmEmbedding
    
    return TimmEmbedding.wd_tagger()


__all__ = [
    "TagPredictorConfig",
    "TagPredictor",
]

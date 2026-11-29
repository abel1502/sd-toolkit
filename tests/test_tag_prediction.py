import typing
import pathlib

import numpy as np
import pytest
from attrs import define
from PIL import Image

from sd_toolkit.tags import Tags, tag_confidence, tag_origin
from sd_toolkit.image import TaggedImage
from sd_toolkit.features import Feature, FeatureStore, ImageSource, Metric
from sd_toolkit.autotag.tag_prediction import TagPredictor, TagPredictorConfig


@define(frozen=True, eq=False)
class _ColorEmbedding(Feature):
    """
    The mean color, padded with noise (a stand-in for a real embedding).
    """
    
    metric: typing.ClassVar[Metric] = "cosine"
    dtype: typing.ClassVar[type[np.generic]] = np.float32
    
    @property
    @typing.override
    def name(self) -> str:
        return "test_color"
    
    @typing.override
    def compute(self, source: ImageSource) -> np.ndarray | None:
        mean = np.asarray(source.pixels, dtype=np.float32).reshape(-1, 3).mean(axis=0) / 255
        rng = np.random.default_rng(abs(hash(source.path.name)) % 2**32)
        return np.concatenate([mean, rng.normal(scale=0.3, size=13).astype(np.float32)])


@pytest.fixture
def images(tmp_path: pathlib.Path) -> list[TaggedImage]:
    rng = np.random.default_rng(0)
    result = []
    for idx in range(80):
        red = idx % 2 == 0
        color = (int(rng.integers(150, 256)), 0, int(rng.integers(0, 100))) if red else (int(rng.integers(0, 100)), 0, int(rng.integers(150, 256)))
        path = tmp_path / f"{idx}.png"
        Image.new("RGB", (16, 16), color).save(path)
        tags = ["reddish" if red else "bluish", "1girl"]
        if idx == 4:
            # A tagging mistake, for the review
            tags = ["bluish", "1girl"]
        result.append(TaggedImage(path, Tags.cast(tags)))
    return result


def test_fit_predict(images: list[TaggedImage], tmp_path: pathlib.Path) -> None:
    predictor = TagPredictor(feature=_ColorEmbedding(), store=FeatureStore(tmp_path / "features.sqlite"), folds=4)
    predictor.fit(images)
    
    # `1girl` is on all the images, so it can't be learned
    assert predictor.tags == ["bluish", "reddish"]
    report = predictor.report
    assert (report["average_precision"] > 0.95).all()
    assert report.loc["reddish", "positives"] == 39
    
    review = predictor.review()
    assert {(row.image.path.name, row.tag) for row in review.itertuples()} >= {("4.png", "reddish"), ("4.png", "bluish")}
    
    probabilities = predictor.predict_proba(images[:2])
    assert probabilities.loc[0, "reddish"] > 0.7 and probabilities.loc[1, "bluish"] > 0.7
    
    fresh = [TaggedImage(image.path, Tags()) for image in images[:2]]
    predictor.autotag_dataset(fresh, TagPredictorConfig())
    assert [sorted(tag.tag for tag in image.tags) for image in fresh] == [["reddish"], ["bluish"]]
    tag = next(iter(fresh[0].tags))
    assert tag_origin.of(tag) == "tag_predictor" and tag_confidence.of(tag) > 0.7
    assert sorted(tag.tag for tag in predictor.get_tags(images[1], TagPredictorConfig(tags=["reddish"]))) == []
    
    predictor.save(tmp_path / "model.npz")
    loaded = TagPredictor.load(tmp_path / "model.npz", _ColorEmbedding(), store=predictor.store)
    assert np.allclose(loaded.predict_proba(images[:4]).to_numpy(), predictor.predict_proba(images[:4]).to_numpy())
    assert list(loaded.report.index) == list(report.index)


def test_explicit_tags_and_labels(images: list[TaggedImage], tmp_path: pathlib.Path) -> None:
    for image in images[:10]:
        image.tags = Tags(tag.with_metadata(tag_origin.set("ai")) for tag in image.tags)
    predictor = TagPredictor(feature=_ColorEmbedding(), store=FeatureStore(tmp_path / "features.sqlite"), folds=0)
    predictor.fit(images, ["reddish"], is_label=lambda tag: tag_origin.of(tag) != "ai")
    assert predictor.tags == ["reddish"]
    with pytest.raises(ValueError):
        predictor.report


def test_ignore(images: list[TaggedImage], tmp_path: pathlib.Path) -> None:
    predictor = TagPredictor(feature=_ColorEmbedding(), store=FeatureStore(tmp_path / "features.sqlite"), folds=3)
    ignored = {image.path.name for image in images[:20]}
    predictor.fit(images, ["reddish"], ignore=lambda image, tag: image.path.name in ignored)
    # Note: Only the images that aren't ignored count
    assert predictor.report.loc["reddish", "positives"] == 30
    review = predictor.review(min_difference=0.0)
    assert not set(review["image"].map(lambda image: image.path.name)) & ignored

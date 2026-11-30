import pathlib

import numpy as np
import pytest
from attrs import frozen
from frozendict import frozendict
from PIL import Image

from sd_toolkit.tags import Tags, tag_category, tag_confidence, tag_origin
from sd_toolkit.image import TaggedImage
from sd_toolkit.autotag.classifier import (
    ClassifierAutotagger,
    ClassifierAutotaggerConfig,
    EnsembleTagger,
    TaggerLabels,
    TaggerModel,
)


@frozen
class _FakeTagger(TaggerModel):
    """
    Fixed probabilities, whatever the image.
    """
    
    names: tuple[str, ...]
    categories: tuple[str, ...]
    values: tuple[float, ...]
    thresholds: frozendict = frozendict()
    
    def _load_labels(self) -> TaggerLabels:
        return TaggerLabels(names=self.names, categories=self.categories, thresholds=self.thresholds)  # type: ignore[arg-type]
    
    def probabilities(self, images, *, device, use_amp) -> np.ndarray:
        return np.tile(np.array(self.values), (len(images), 1))
    
    def unload(self, device=None) -> None:
        pass


_FAKE = _FakeTagger(
    names=("1girl", "smile", "miku", "artist_a", "general", "explicit", "year_2020"),
    categories=("general", "general", "character", "artist", "rating", "rating", "year"),
    values=(0.9, 0.4, 0.7, 0.6, 0.8, 0.2, 0.95),
    thresholds=frozendict(character=0.8),
)


@pytest.fixture
def image(tmp_path: pathlib.Path) -> TaggedImage:
    path = tmp_path / "image.png"
    Image.new("RGBA", (30, 20), (255, 0, 0, 128)).save(path)
    return TaggedImage(path, Tags())


def test_thresholds(image: TaggedImage) -> None:
    tagger = ClassifierAutotagger()
    
    predictions = tagger.predict(image, ClassifierAutotaggerConfig(model=_FAKE, device="cpu"))
    assert predictions.ratings == {"general": 0.8, "explicit": 0.2}
    # The model's threshold for the characters, 0.5 for the others
    assert predictions.tags == {"year": {"year_2020": 0.95}, "general": {"1girl": 0.9}, "artist": {"artist_a": 0.6}}
    
    config = ClassifierAutotaggerConfig(model=_FAKE, device="cpu", threshold=0.3, thresholds={"artist": 0.7}, origin="test")
    tags = tagger.get_tags(image, config)
    # Note: The years aren't in the default categories
    assert sorted(tag.tag for tag in tags) == ["1girl", "miku", "smile"]
    miku = tags.find_only("miku")
    assert tag_category.of(miku) == "character" and tag_origin.of(miku) == "test" and tag_confidence.of(miku) == 0.7
    
    tags = tagger.get_tags(image, ClassifierAutotaggerConfig(model=_FAKE, device="cpu", categories=frozenset({"year"})))
    assert [tag_category.of(tag) for tag in tags] == ["meta"]


def test_ensemble(image: TaggedImage) -> None:
    other = _FakeTagger(names=("smile", "cat"), categories=("general", "general"), values=(0.8, 0.6))
    ensemble = EnsembleTagger(members=((_FAKE, 1.0), (other, 3.0)))
    assert ensemble.labels.names[-1] == "cat" and ensemble.labels.thresholds == {"character": 0.8}
    
    predictions = ClassifierAutotagger().predict(image, ClassifierAutotaggerConfig(model=ensemble, device="cpu"))
    # Weighted on the shared tags, as is for the others
    assert predictions.tags["general"] == pytest.approx({"1girl": 0.9, "smile": 0.7, "cat": 0.6})


def test_calibrated_ensemble(image: TaggedImage) -> None:
    other = _FakeTagger(names=("smile",), categories=("general",), values=(0.8,))
    ensemble = EnsembleTagger(members=((_FAKE, 1.0), (other, 1.0)), calibration=(0.4, 0.8))
    probabilities = ClassifierAutotagger().predict_proba([image], ClassifierAutotaggerConfig(model=ensemble, device="cpu")).iloc[0]
    # Both members are right at their thresholds for `smile`
    assert probabilities["smile"] == pytest.approx(0.5) and probabilities["1girl"] > 0.9
    with pytest.raises(ValueError, match="calibration"):
        EnsembleTagger(members=((_FAKE, 1.0),), calibration=(0.4, 0.8))


def test_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        ClassifierAutotaggerConfig(model="nope").tagger_model

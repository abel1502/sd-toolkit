import typing
import pathlib

import numpy as np
import pytest
from attrs import define, field
from PIL import Image

from sd_toolkit.tags import Tags, tag_confidence, tag_origin
from sd_toolkit.image import TaggedImage
from sd_toolkit.features import Feature, FeatureStore, ImageSource, Metric
from sd_toolkit.autotag.correction import CORRECTION_ORIGIN, CorrectedTag, TagCorrector, TagLabel, _Evidence, _Member


_COUNT = 200


@pytest.fixture
def truth() -> np.ndarray:
    return np.random.default_rng(0).random(_COUNT) < 0.4


@pytest.fixture
def images(tmp_path: pathlib.Path, truth: np.ndarray) -> list[TaggedImage]:
    result = []
    for idx, present in enumerate(truth):
        # Note: As if from an autotagger (without a confidence, the tags would count as confirmed)
        tags = Tags.cast(["1boy"] if present else []).apply_metadata(tag_confidence.set(0.6), tag_origin.set("ai"))
        result.append(TaggedImage(tmp_path / f"{idx}.png", tags))
    return result


@define(eq=False)
class _FakeCorrector(TagCorrector):
    """
    With synthetic features: the embedding shows the truth (in its first dimension) and a "style" (in its second), and
    the autotagger misses the tag on the images of the style.
    """
    
    truth: np.ndarray = field(kw_only=True)
    
    def evidence(self, images: typing.Sequence[TaggedImage], *, progressbar: typing.Callable = lambda x: x) -> _Evidence:
        rng = np.random.default_rng(1)
        count = len(images)
        style = np.arange(count) % 4 == 1
        embeddings = rng.normal(size=(count, 16)).astype(np.float32)
        embeddings[:, 0] += np.where(self.truth, 3.0, -3.0)
        embeddings[:, 1] += np.where(style, 3.0, -3.0)
        logits = np.where(self.truth & ~style, 3.0, -3.0) + rng.normal(scale=1.0, size=count)
        member = _Member(
            name="fake",
            weight=1.0,
            index={"1boy": 0},
            categories=("general",),
            shift=np.zeros(1, dtype=np.float32),
            logits=logits[:, None].astype(np.float16),
        )
        return _Evidence(images=list(images), valid=np.ones(count, dtype=bool), embeddings=embeddings, members=[member])


def test_without_labels_follows_the_ensemble(images: list[TaggedImage], truth: np.ndarray) -> None:
    model = _FakeCorrector(store=None, embedding=_ConstantFeature(), truth=truth).fit(images, "1boy", {})
    assert model.ensemble_probabilities is not None
    assert np.allclose(model.probabilities, model.ensemble_probabilities, atol=1e-3)
    assert model.report.positives == 0


def test_labels_correct_the_ensemble(images: list[TaggedImage], truth: np.ndarray) -> None:
    corrector = _FakeCorrector(store=None, embedding=_ConstantFeature(), truth=truth)
    labeled = range(0, _COUNT, 3)
    labels = {images[idx].path: bool(truth[idx]) for idx in labeled}
    model = corrector.fit(images, "1boy", labels)
    
    rest = np.setdiff1d(np.arange(_COUNT), list(labeled))
    ensemble = model.ensemble_probabilities
    assert ensemble is not None
    ensemble_accuracy = ((ensemble[rest] >= 0.5) == truth[rest]).mean()
    accuracy = (model.predicted[rest] == truth[rest]).mean()
    assert accuracy > ensemble_accuracy + 0.05
    assert accuracy > 0.9
    
    report = model.report
    assert report.positives + report.negatives == len(labels)
    assert report.accuracy is not None and report.accuracy > 0.85


def test_unknown_tag_is_learned_from_the_embedding(images: list[TaggedImage], truth: np.ndarray) -> None:
    corrector = _FakeCorrector(store=None, embedding=_ConstantFeature(), truth=truth)
    labels = {images[idx].path: bool(truth[idx]) for idx in range(0, _COUNT, 2)}
    model = corrector.fit(images, "my_own_tag", labels)
    
    assert model.ensemble_probabilities is None
    rest = np.arange(1, _COUNT, 2)
    assert (model.predicted[rest] == truth[rest]).mean() > 0.9


def test_apply(images: list[TaggedImage], truth: np.ndarray) -> None:
    # A confirmed tag, which is kept whatever the prediction
    images[1].tags.clear().add(Tags.cast("1boy").apply_metadata(tag_confidence.set(1.0), tag_origin.set("danbooru")))
    # Ambiguous, left as it is
    images[2].tags.clear().add("1boy")
    corrector = _FakeCorrector(store=None, embedding=_ConstantFeature(), truth=truth)
    labels: dict[pathlib.Path, TagLabel | bool] = {
        images[0].path: True,
        images[2].path: TagLabel(None),
        images[3].path: False,
    }
    model = corrector.fit(images, CorrectedTag("1boy"), labels)
    model.apply()
    
    tag = images[0].tags.find_only("1boy")
    assert tag_confidence.of(tag) == 1.0
    assert images[1].tags.has("1boy") and tag_origin.of(images[1].tags.find_only("1boy")) == "danbooru"
    assert images[2].tags.has("1boy") and tag_origin.of(images[2].tags.find_only("1boy")) == "unknown"
    assert not images[3].tags.has("1boy")
    for idx in range(4, _COUNT):
        found = images[idx].tags.find_only_or("1boy", None)
        assert (found is not None) == bool(model.predicted[idx])
        if found is not None:
            assert tag_origin.of(found) == CORRECTION_ORIGIN
            assert tag_confidence.of(found) < 1
    
    # Applying again changes nothing
    assert corrector.fit(images, "1boy", labels).apply() == 0


@define(frozen=True, eq=False)
class _ConstantFeature(Feature):
    metric: typing.ClassVar[Metric] = "euclidean"
    dtype: typing.ClassVar[type[np.generic]] = np.float32
    
    @property
    def name(self) -> str:
        return "test_constant"
    
    def compute(self, source: ImageSource) -> np.ndarray | None:
        return np.zeros(1, dtype=np.float32)


@define(eq=False)
class _JointFeature(Feature):
    """
    Two outputs of the same (counted) computation.
    """
    
    metric: typing.ClassVar[Metric] = "euclidean"
    dtype: typing.ClassVar[type[np.generic]] = np.float32
    batch_size: int = 4  # type: ignore[assignment]
    
    output: int = 0
    calls: list[int] = field(factory=list)
    """
    The number of images of each computation.
    """
    
    @property
    def name(self) -> str:
        return f"test_joint_{self.output}"
    
    @property
    def frame_size(self) -> int:
        return 64
    
    @property
    def joint_key(self) -> typing.Hashable | None:
        return "test_joint"
    
    def compute_joint(self, features: list[Feature], sources: list[ImageSource]) -> dict[Feature, list[np.ndarray | None]]:
        self.calls.append(len(sources))
        return {feature: typing.cast(_JointFeature, feature)._values(sources) for feature in features}
    
    def compute_batch(self, sources: list[ImageSource]) -> list[np.ndarray | None]:
        self.calls.append(len(sources))
        return self._values(sources)
    
    def _values(self, sources: list[ImageSource]) -> list[np.ndarray | None]:
        assert all(source.has_frame(64) for source in sources)
        return [np.array([max(source.frame_of(64).size), self.output], dtype=np.float32) for source in sources]


def test_joint_features(tmp_path: pathlib.Path) -> None:
    images = []
    for idx in range(6):
        path = tmp_path / f"{idx}.png"
        Image.new("RGB", (100, 50), (idx * 10, 0, 0)).save(path)
        images.append(TaggedImage(path, Tags()))
    
    calls: list[int] = []
    first, second = _JointFeature(output=1, calls=calls), _JointFeature(output=2, calls=calls)
    store = FeatureStore(tmp_path / "features.sqlite")
    
    # Only the first one, then both: the first one's values are reused, and the rest computed together
    store.compute(images[:3], [first])
    assert calls == [3]
    result = store.compute(images, [first, second])
    assert calls == [3, 4, 2]
    assert all(value is not None and value.tolist() == [64, 1] for value in result[first])
    assert all(value is not None and value.tolist() == [64, 2] for value in result[second])


def test_widget(images: list[TaggedImage], truth: np.ndarray, tmp_path: pathlib.Path) -> None:
    from sd_toolkit.widgets.tag_correction import TagCorrectionWidget, SetLabelMessage, SetTagMessage
    
    @define(eq=False)
    class Corrector(_FakeCorrector):
        def knows(self, tag: CorrectedTag | str) -> bool:
            return CorrectedTag.cast(tag).key == "1boy"
    
    corrector = Corrector(store=None, embedding=_ConstantFeature(), truth=truth)
    saved = tmp_path / "labels.cbor.zst"
    widget = TagCorrectionWidget(images, ["1boy", "my_own_tag"], saved_labels=saved, corrector=corrector, batch=5)
    
    labeled = []
    for _ in range(7):
        image = widget.current_image
        assert image is not None
        labeled.append(image)
        widget._do_set_label(SetLabelMessage("present" if truth[images.index(image)] else "absent"))
    # Sorted again after 5 labels: the labeled images first, in order
    assert list(widget.dataset[:5]) == labeled[:5]
    assert widget.image_idx == 7 and widget.pending == 2
    
    # Without both present and absent labels, an unknown tag isn't predicted (nor applied)
    widget._do_set_tag(SetTagMessage(1))
    assert widget.image_idx == 0
    assert not widget.model().predicts
    assert widget.apply()["my_own_tag"] == 0
    assert not any(image.tags.has("my_own_tag") for image in images)
    
    # The labels are restored
    restored = TagCorrectionWidget(images, ["1boy", "my_own_tag"], saved_labels=saved, corrector=corrector)
    assert list(restored.labels("1boy")) == [image.path for image in labeled]
    assert restored.image_idx == 7


def test_sample_crops() -> None:
    from sd_toolkit.autotag.correction import _sample_crops, _inside
    
    mask = np.zeros((200, 300), dtype=bool)
    mask[50:100, 60:120] = True
    integral = np.zeros((201, 301), dtype=np.int64)
    integral[1:, 1:] = mask.cumsum(axis=0).cumsum(axis=1)
    total = int(mask.sum())
    
    crops = _sample_crops(mask, integral, 5, True, np.random.default_rng(0))
    kinds = [kind for _, kind in crops]
    assert kinds.count("containing") == 5 and kinds.count("outside") == 5 and kinds.count("split") >= 1
    for box, kind in crops:
        left, top, right, bottom = box
        assert 0 <= left < right <= 300 and 0 <= top < bottom <= 200
        assert (right - left) * (bottom - top) <= 0.9 * 300 * 200
        inside = _inside(integral, box)
        assert inside == int(mask[top:bottom, left:right].sum())
        if kind == "containing":
            assert inside == total
        elif kind == "outside":
            assert inside == 0
        else:
            assert 0.35 * total <= inside <= 0.65 * total


def _png(path: pathlib.Path, size: tuple[int, int]) -> pathlib.Path:
    Image.new("RGB", size).save(path)
    return path


def test_derived_labels(tmp_path: pathlib.Path) -> None:
    from sd_toolkit.image import img_crop_box, img_derived_from, img_resized
    from sd_toolkit.masks import Mask
    
    parent = TaggedImage(_png(tmp_path / "parent.png", (200, 100)), Tags())
    absent_parent = TaggedImage(_png(tmp_path / "absent.png", (200, 100)), Tags())
    
    def crop(name: str, source: TaggedImage, box: tuple[int, int, int, int]) -> TaggedImage:
        image = TaggedImage(_png(tmp_path / f"{name}.png", (box[2] - box[0], box[3] - box[1])), Tags())
        return image.apply_metadata(img_derived_from.set((*source.derived_from, source.path)), img_crop_box.set(box))
    
    containing = crop("containing", parent, (0, 0, 100, 100))
    away = crop("away", parent, (120, 0, 200, 100))
    half = crop("half", parent, (50, 0, 120, 100))
    # A resized copy of a crop, then a crop of that: (0, 0, 50, 50) of the 50x50 copy of (100, 0, 200, 100), so
    # (100, 0, 200, 100) of the parent, away from the mask
    resized = TaggedImage(_png(tmp_path / "resized.png", (50, 50)), Tags()).apply_metadata(
        img_derived_from.set((parent.path, away.path)), img_resized.set(True),
    )
    away.apply_metadata(img_crop_box.set((100, 0, 200, 100)))
    nested = crop("nested", resized, (0, 0, 50, 50))
    from_absent = crop("from_absent", absent_parent, (0, 0, 50, 50))
    labeled_crop = crop("labeled_crop", parent, (0, 0, 60, 60))
    images = [parent, absent_parent, containing, away, half, resized, nested, from_absent, labeled_crop]
    
    mask_image = Image.new("L", (200, 100), 0)
    mask_image.paste(255, (20, 20, 80, 80))
    labels = {parent.path: TagLabel(True), absent_parent.path: TagLabel(False), labeled_crop.path: TagLabel(False)}
    
    corrector = TagCorrector(store=None, embedding=_ConstantFeature())
    result = corrector._derived_labels(images, labels, {parent.path: Mask(mask_image)}, CorrectedTag("1boy"))
    assert {path.stem: label.present for path, label in result.items()} == dict(
        containing=True, away=False, half=None, resized=False, nested=False, from_absent=False,
    )
    assert all(label.inferred for label in result.values())
    
    split = corrector._derived_labels(images, labels, {parent.path: Mask(mask_image)}, CorrectedTag("1boy", split_crops=True))
    assert split[half.path].present is True


def test_fit_with_crops(images: list[TaggedImage], truth: np.ndarray, tmp_path: pathlib.Path) -> None:
    from sd_toolkit.masks import Mask
    
    @define(eq=False)
    class Corrector(_FakeCorrector):
        def _crop_evidence(self, evidence: _Evidence, crops: list, *, progressbar: typing.Callable) -> _Evidence:
            count = len(crops)
            member = evidence.members[0]
            return _Evidence(
                images=[image for image, _ in crops],
                valid=np.ones(count, dtype=bool),
                embeddings=np.zeros((count, evidence.embeddings.shape[1]), dtype=np.float32),
                members=[_Member(member.name, member.weight, member.index, member.categories, member.shift, np.zeros((count, 1), dtype=np.float16))],
            )
    
    positives = [idx for idx in range(_COUNT) if truth[idx]][:3]
    mask_image = Image.new("L", (100, 100), 0)
    mask_image.paste(255, (10, 10, 40, 40))
    masks = {images[idx].path: Mask(mask_image) for idx in positives}
    negatives = [idx for idx in range(_COUNT) if not truth[idx]][:3]
    labels = {images[idx].path: True for idx in positives} | {images[idx].path: False for idx in negatives}
    
    model = Corrector(store=None, embedding=_ConstantFeature(), truth=truth).fit(images, CorrectedTag("1boy", crops=3), labels, masks=masks)
    assert model.report.crops == len(model.crops) > 0
    assert {present for _, _, present in model.crops} == {True, False}
    assert {path for path, _, _ in model.crops} <= set(masks)
    assert model.report.accuracy is not None
    
    # Without crops
    assert Corrector(store=None, embedding=_ConstantFeature(), truth=truth).fit(images, CorrectedTag("1boy", crops=0), labels, masks=masks).crops == []


def test_feature_boxes(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "image.png"
    Image.new("RGB", (100, 50)).save(path)
    images = [TaggedImage(path, Tags())] * 2
    feature = _JointFeature(output=1)
    store = FeatureStore(tmp_path / "features.sqlite")
    
    result = store.compute(images, [feature], boxes=[None, (0, 0, 20, 10)])
    # The frame of the crop is smaller (64 is the frame size, the crop is only 20 wide)
    assert [value.tolist() for value in result[feature] if value is not None] == [[64, 1], [20, 1]]
    assert store.count() == 2
    # Both are kept as long as the file doesn't change
    assert store.prune() == 0 and store.count() == 2


def test_widget_masks(make_dataset, tmp_path: pathlib.Path) -> None:
    from sd_toolkit.masks import Mask
    import io
    
    from sd_toolkit.widgets.tag_correction import TagCorrectionWidget
    
    names = {f"{idx}.png": (40, 30) for idx in range(12)}
    dataset = make_dataset(names)
    first = next(image for image in dataset if image.path.name == "0.png")
    crop = dataset.crop(first, (0, 0, 20, 15))
    away = dataset.crop(first, (25, 15, 40, 30))
    truth = np.array([image.path.name in ("0.png", "1.png", "2.png") for image in dataset])
    
    @define(eq=False)
    class Corrector(_FakeCorrector):
        def knows(self, tag: CorrectedTag | str) -> bool:
            return True
        
        def _crop_evidence(self, evidence: _Evidence, crops: list, *, progressbar: typing.Callable) -> _Evidence:
            count = len(crops)
            member = evidence.members[0]
            return _Evidence(
                images=[image for image, _ in crops],
                valid=np.ones(count, dtype=bool),
                embeddings=np.zeros((count, evidence.embeddings.shape[1]), dtype=np.float32),
                members=[_Member(member.name, member.weight, member.index, member.categories, member.shift, np.zeros((count, 1), dtype=np.float16))],
            )
    
    corrector = Corrector(store=None, embedding=_ConstantFeature(), truth=truth)
    saved = tmp_path / "labels.cbor.zst"
    widget = TagCorrectionWidget(dataset, ["1boy"], saved_labels=saved, corrector=corrector)
    assert widget.masks_enabled
    
    mask = Image.new("L", (40, 30), 0)
    mask.paste(255, (5, 5, 15, 10))
    png = io.BytesIO()
    mask.save(png, "PNG")
    widget.save_mask(dict(idx=list(widget.dataset).index(first)), [memoryview(png.getvalue())])
    
    # The mask labels the image, adds crops, and labels the crops made from it
    assert widget.labels()[first.path].present is True
    assert widget.mask_of(first) is not None
    model = widget.model()
    assert model.report.crops > 0
    assert model.label(crop) == TagLabel(True, inferred=True)
    assert model.label(away) == TagLabel(False, inferred=True)
    widget.apply()
    assert crop.tags.has("1boy") and not away.tags.has("1boy")
    
    # Restored onto a dataset loaded without it
    reloaded = make_dataset(names)
    corrector = Corrector(store=None, embedding=_ConstantFeature(), truth=np.array([image.path.name in ("0.png", "1.png", "2.png") for image in reloaded]))
    widget = TagCorrectionWidget(reloaded, ["1boy"], saved_labels=saved, corrector=corrector)
    restored = widget.mask_of(next(image for image in reloaded if image.path.name == "0.png"))
    assert restored is not None and restored.digest == Mask(mask).digest
    
    # Deleting it keeps the label
    widget.go_to(list(widget.dataset).index(next(image for image in reloaded if image.path.name == "0.png")))
    widget._do_delete_mask(None)  # type: ignore[arg-type]
    assert widget.mask_of(widget.current_image) is None
    assert widget.labels()[first.path].present is True


def test_store_in_other_threads(tmp_path: pathlib.Path) -> None:
    import concurrent.futures
    
    path = tmp_path / "image.png"
    Image.new("RGB", (100, 50)).save(path)
    store = FeatureStore(tmp_path / "features.sqlite")
    feature = _JointFeature(output=1)
    # Note: The connection is made in this thread, then used by others (e.g. a widget's command)
    assert store.count() == 0
    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        results = list(executor.map(lambda box: store.compute([TaggedImage(path, Tags())], [feature], boxes=[box]), [None, (0, 0, 10, 10)]))
    assert all(result[feature][0] is not None for result in results)
    assert store.count() == 2

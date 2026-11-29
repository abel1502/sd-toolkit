import typing
import pathlib

import numpy as np
import pytest
from attrs import define
from PIL import Image, ImageDraw, ImageFilter

from sd_toolkit.dataset import Dataset
from sd_toolkit.roots import RawRoot
from sd_toolkit.features import FeatureStore, ImageSource, Feature, Metric
from sd_toolkit.similarity import Relation, SimilarityFinder, HASH_CRITERIA, Criterion, _close_pairs


@pytest.fixture
def store(tmp_path: pathlib.Path) -> FeatureStore:
    return FeatureStore(tmp_path / "features.sqlite")


def _artwork(seed: int, size: tuple[int, int] = (300, 400)) -> Image.Image:
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    width, height = size
    for _ in range(8):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        rx, ry = rng.uniform(20, width / 3), rng.uniform(20, height / 3)
        draw.ellipse([x - rx, y - ry, x + rx, y + ry], fill=tuple(int(c) for c in rng.integers(0, 256, 3)), outline="black", width=3)
    return image.filter(ImageFilter.GaussianBlur(1))


@pytest.fixture
def images_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "images"
    root.mkdir()
    for seed in range(6):
        _artwork(seed).save(root / f"unrelated{seed}.png")
    base = _artwork(100)
    base.save(root / "a_orig.png")
    (root / "a_copy.png").write_bytes((root / "a_orig.png").read_bytes())
    base.save(root / "a_resaved.png", compress_level=1)
    base.save(root / "a_jpeg.jpg", quality=70)
    base.resize((150, 200)).save(root / "a_small.png")
    return root


class TestClosePairs:
    @pytest.mark.parametrize("metric", ["hamming", "euclidean", "cosine"])
    def test_matches_brute_force(self, metric: str) -> None:
        rng = np.random.default_rng(0)
        if metric == "cosine":
            values = rng.normal(size=(60, 8)).astype(np.float32)
            norms = values / np.linalg.norm(values, axis=1, keepdims=True)
            distances = 1 - norms @ norms.T
            threshold = 0.5
        elif metric == "euclidean":
            values = rng.integers(0, 4, (60, 6), dtype=np.uint8)
            distances = np.linalg.norm(values[:, None].astype(float) - values[None].astype(float), axis=2)
            threshold = 3.0
        else:
            values = rng.integers(0, 256, (60, 3), dtype=np.uint8)
            distances = np.unpackbits(values[:, None] ^ values[None], axis=2).sum(axis=2)
            threshold = 8
        
        expected = {(i, j) for i in range(60) for j in range(i + 1, 60) if distances[i, j] <= threshold + 1e-6}
        found = {(i, j) for i, j, _ in _close_pairs(values, metric, threshold)}
        assert found == expected
    
    def test_exact(self) -> None:
        values = np.array([[1, 2], [3, 4], [1, 2], [1, 2]], dtype=np.uint8)
        assert {(i, j) for i, j, _ in _close_pairs(values, "exact", 0)} == {(0, 2), (0, 3), (2, 3)}


class TestFindSimilar:
    def test_relations(self, images_dir: pathlib.Path, store: FeatureStore) -> None:
        dataset = Dataset(RawRoot(images_dir, expect_no_tags=True))
        result = SimilarityFinder(HASH_CRITERIA, store=store).find(dataset)
        
        groups = result.groups()
        assert len(groups) == 1
        names = {image.path.name for image in groups[0].images}
        assert names == {"a_orig.png", "a_copy.png", "a_resaved.png", "a_jpeg.jpg", "a_small.png"}
        
        by_names = {
            frozenset((result.images[i].path.name, result.images[j].path.name)): match.relation
            for (i, j), match in result.matches.items()
        }
        assert by_names[frozenset(("a_orig.png", "a_copy.png"))] == Relation.IDENTICAL
        assert by_names[frozenset(("a_orig.png", "a_resaved.png"))] == Relation.SAME_PIXELS
        assert by_names[frozenset(("a_orig.png", "a_jpeg.jpg"))] == Relation.NEAR_DUPLICATE
        
        assert [group.images for group in result.groups(Relation.IDENTICAL)] == [
            [image for image in groups[0].images if image.path.name in ("a_orig.png", "a_copy.png")]
        ]
    
    def test_view_and_sort(self, images_dir: pathlib.Path) -> None:
        dataset = Dataset(RawRoot(images_dir, expect_no_tags=True))
        result = SimilarityFinder(HASH_CRITERIA, store=None).find(dataset)
        group = result.groups()[0]
        
        assert list(result.view(dataset)) == group.images
        assert group.members[0].closest is None
        assert all(member.closest is not None and member.closest[0] < pos for pos, member in enumerate(group.members[1:], 1))
        # The highest resolution, lossless, and closest to the others
        assert group.images[0].path.name in ("a_orig.png", "a_copy.png", "a_resaved.png")
        
        result.sort(dataset)
        positions = [list(dataset).index(image) for image in group.images]
        assert positions == list(range(positions[0], positions[0] + len(group)))
    
    def test_stored(self, images_dir: pathlib.Path, store: FeatureStore) -> None:
        dataset = Dataset(RawRoot(images_dir, expect_no_tags=True))
        first = SimilarityFinder(HASH_CRITERIA, store=store).find(dataset)
        assert store.count() == len(dataset) * len(HASH_CRITERIA[:4])
        
        # Reopened from the file
        computed: list[int] = []
        second = SimilarityFinder(HASH_CRITERIA, store=store.path).find(dataset, progressbar=lambda images: computed.extend([len(images)]) or images)
        assert computed == []
        assert second.matches.keys() == first.matches.keys()
    
    def test_batched_feature(self, images_dir: pathlib.Path) -> None:
        @define(frozen=True)
        class MeanColor(Feature):
            metric: typing.ClassVar[Metric] = "euclidean"
            dtype: typing.ClassVar[type[np.generic]] = np.float32
            batch_size: typing.ClassVar[int | None] = 3
            
            @property
            def name(self) -> str:
                return "mean_color"
            
            def compute_batch(self, sources: list[ImageSource]) -> list[np.ndarray | None]:
                assert len(sources) <= 3
                return [np.asarray(source.frame, dtype=np.float32).mean(axis=(0, 1)) for source in sources]
        
        dataset = Dataset(RawRoot(images_dir, expect_no_tags=True))
        result = SimilarityFinder([Criterion(MeanColor(), 1.0, Relation.RELATED)], store=None).find(dataset)
        names = {frozenset((result.images[i].path.name, result.images[j].path.name)) for i, j in result.matches}
        assert frozenset(("a_orig.png", "a_copy.png")) in names

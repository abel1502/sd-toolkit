"""
Finding duplicates, near-duplicates and similar images, to review them and keep only the best versions.

Every image gets a few features (see `features.Feature`: file hashes, perceptual hashes, embeddings), which
are compared pairwise. Two images match when one of the features is close enough (see `Criterion`), and the
closeness of the match (see `Relation`) is that of the closest criterion they satisfy. Images connected by
matches form groups (see `SimilarityGroup`).

A typical workflow::
    
    finder = SimilarityFinder()
    similar = finder.find(dataset, progressbar=tqdm)
    # Only the images that have similar ones, with each group's images next to each other
    review = similar.view(dataset)
    widget = SelectionWidget(review, saved_selection="dedup.cbor", info=similar.info(), grid=True)
    ...
    dataset.filter(widget.is_selected)

The hash criteria (see `HASH_CRITERIA`) find identical files, re-encoded/resized/recompressed copies,
and versions with small edits (watermarks, mosaic censoring, small color adjustments), plus, less reliably,
versions with larger edits (black bars, slight crops). The default criteria (see `DEFAULT_CRITERIA`) add
an embedding (see `embeddings.TimmEmbedding`), which also finds images only related by their content
(e.g. a sketch and the finished work, or alternative versions).
"""

import typing
import pathlib
import enum

import numpy as np
from attrs import define

from sd_toolkit.image import TaggedImage
from sd_toolkit.features import Feature, FeatureStore, FileHash, PixelHash, PerceptualHash, PhotoDNAHash, Metric
from sd_toolkit.embeddings import TimmEmbedding
if typing.TYPE_CHECKING:
    from sd_toolkit.dataset import Dataset
    from sd_toolkit.widgets.viewer import InfoFunc


class Relation(enum.IntEnum):
    """
    How closely two images match, from the closest to the loosest.
    """
    
    IDENTICAL = 0
    """
    The same file contents.
    """
    SAME_PIXELS = 1
    """
    The same pixels in different files (e.g. a PNG re-saved with other metadata, or converted to lossless WebP).
    """
    NEAR_DUPLICATE = 2
    """
    The same image up to compression artifacts, resizing or small edits (e.g. a watermark).
    """
    SIMILAR = 3
    """
    Likely the same image with larger edits (e.g. censoring or a slight crop). May include some false positives.
    """
    RELATED = 4
    """
    Images with the same content (e.g. a sketch and the finished work). Needs an embedding.
    """
    
    @property
    def label(self) -> str:
        return self.name.lower().replace("_", " ")


@define(frozen=True)
class Criterion:
    """
    Two images whose `feature`s are at most `max_distance` apart match as `relation`.
    """
    
    feature: Feature
    max_distance: float
    relation: Relation
    
    def __attrs_post_init__(self) -> None:
        if self.feature.metric == "exact" and self.max_distance != 0:
            raise ValueError(f"Exact features can only be used with `max_distance=0`, got {self.max_distance}")


HASH_CRITERIA: typing.Final[tuple[Criterion, ...]] = (
    Criterion(FileHash(), 0, Relation.IDENTICAL),
    Criterion(PixelHash(), 0, Relation.SAME_PIXELS),
    Criterion(PerceptualHash(), 16, Relation.NEAR_DUPLICATE),
    Criterion(PhotoDNAHash(), 100, Relation.NEAR_DUPLICATE),
    Criterion(PerceptualHash(), 32, Relation.SIMILAR),
)
"""
The criteria that only need hashes (fast, and no `torch` extra).

The thresholds are based on synthetic tests: re-encoded, resized, watermarked and mosaic-censored copies were
within 11 (of 192 bits) by the perceptual hash and within 90 by PhotoDNA, versions with a large black bar or
a 5% crop within 37 by the perceptual hash, and unrelated images were never closer than 46 and 330 respectively.
Real images (e.g. of the same artist, on plain backgrounds) are closer to each other than these, though.
"""

DEFAULT_CRITERIA: typing.Final[tuple[Criterion, ...]] = (
    *HASH_CRITERIA,
    Criterion(TimmEmbedding.wd_tagger(), 0.2, Relation.RELATED),
)
"""
`HASH_CRITERIA` plus the WD tagger's embedding (requires the `torch` extra). Its model stays loaded after use,
see `SimilarityFinder.unload_models`.

The embedding and its threshold were chosen on a real dataset of digital art: related pairs (alternative
versions, sketches and finished works) were within 0.22, and above about 0.23, unrelated images start
to chain into large groups. DINOv3 did worse there: it missed some related pairs, and grouped images
by their composition (e.g. different characters in the same setting).
"""


@define
class Match:
    relation: Relation
    distances: dict[Feature, float]
    """
    By feature: the distance between the images, for the features by which they're close enough to match some
    criterion (not necessarily that of `relation`).
    """
    score: float
    """
    How close the images are within `relation`, from 0 (exactly the same features) to 1 (at the threshold).
    """
    
    def describe(self) -> str:
        distances = ", ".join(
            f"{feature.label} {distance:.3g}"
            for feature, distance in self.distances.items()
            if feature.metric != "exact"
        )
        if not distances or self.relation in (Relation.IDENTICAL, Relation.SAME_PIXELS):
            return self.relation.label
        return f"{self.relation.label} ({distances})"


@define
class GroupMember:
    image: TaggedImage
    closest: tuple[int, Match] | None
    """
    The index (in the group) of the earlier member this image is closest to, and their match.
    `None` for the first member.
    """


@define
class SimilarityGroup:
    """
    Images connected by matches. The first member is likely the best version (see `default_quality`; of
    equally good ones, the one closest to the others, since edited versions differ from each other more than
    from the original), and every other member comes after the member it's closest to.
    """
    
    members: list[GroupMember]
    
    @property
    def images(self) -> list[TaggedImage]:
        return [member.image for member in self.members]
    
    @property
    def relation(self) -> Relation:
        """
        The loosest relation by which the images are connected.
        """
        
        return max(member.closest[1].relation for member in self.members if member.closest is not None)
    
    def __len__(self) -> int:
        return len(self.members)
    
    def __iter__(self) -> typing.Iterator[GroupMember]:
        return iter(self.members)
    
    def __repr__(self) -> str:
        return f"<SimilarityGroup of {len(self)} images ({self.relation.label}): {", ".join(image.path.name for image in self.images)}>"


def default_quality(image: TaggedImage) -> tuple[typing.Any, ...]:
    """
    Which version of an image is likely the best one: the higher resolution, then a lossless format.
    Only used to order the groups.
    """
    
    # TODO: Also prefer colored versions to (more) monochrome ones (e.g. by the mean saturation of a thumbnail)
    try:
        width, height = image.size()
    except Exception:
        return 0, False
    return width * height, image.path.suffix.lower() == ".png"


class SimilarityResult:
    """
    The matches found by `SimilarityFinder`. The groups can be formed from the closer matches only (see `groups`).
    """
    
    images: list[TaggedImage]
    matches: dict[tuple[int, int], Match]
    """
    By the pair of indices `(i, j)` into `images` (with `i < j`).
    """
    _quality: typing.Callable[[TaggedImage], typing.Any]
    _groups: dict[Relation, list[SimilarityGroup]]
    
    def __init__(
        self,
        images: list[TaggedImage],
        matches: dict[tuple[int, int], Match],
        *,
        quality: typing.Callable[[TaggedImage], typing.Any] = default_quality,
    ):
        self.images = images
        self.matches = matches
        self._quality = quality
        self._groups = {}
    
    def groups(self, up_to: Relation = Relation.RELATED) -> list[SimilarityGroup]:
        """
        :param up_to: Only connect the images that match at least this closely.
        :returns: The groups, in the order of their earliest images in `images`.
        """
        
        if up_to in self._groups:
            return self._groups[up_to]
        
        neighbors: dict[int, dict[int, Match]] = {}
        for (i, j), match in self.matches.items():
            if match.relation <= up_to:
                neighbors.setdefault(i, {})[j] = match
                neighbors.setdefault(j, {})[i] = match
        
        result: list[SimilarityGroup] = []
        visited: set[int] = set()
        for start in sorted(neighbors):
            if start in visited:
                continue
            
            component = [start]
            visited.add(start)
            for idx in component:
                for other in neighbors[idx]:
                    if other not in visited:
                        visited.add(other)
                        component.append(other)
            
            result.append(self._order_group(component, neighbors))
        
        self._groups[up_to] = result
        return result
    
    def _order_group(self, component: list[int], neighbors: dict[int, dict[int, Match]]) -> SimilarityGroup:
        def centrality(idx: int) -> tuple[int, float]:
            close = [match for match in neighbors[idx].values() if match.relation <= Relation.NEAR_DUPLICATE]
            return len(close), -sum(match.score for match in close)
        
        def closeness(match: Match) -> tuple[Relation, float]:
            return match.relation, match.score
        
        # Prim's algorithm from the best image: each next image is the one closest to any image placed so far
        first = max(component, key=lambda idx: (self._quality(self.images[idx]), centrality(idx)))
        members = [GroupMember(self.images[first], None)]
        positions = {first: 0}
        candidates: dict[int, tuple[int, Match]] = {}
        
        def add_candidates(idx: int) -> None:
            for other, match in neighbors[idx].items():
                if other in positions:
                    continue
                current = candidates.get(other)
                if current is None or closeness(match) < closeness(current[1]):
                    candidates[other] = (positions[idx], match)
        
        add_candidates(first)
        while candidates:
            idx = min(candidates, key=lambda other: closeness(candidates[other][1]))
            positions[idx] = len(members)
            members.append(GroupMember(self.images[idx], candidates.pop(idx)))
            add_candidates(idx)
        
        return SimilarityGroup(members)
    
    def _order(self, dataset: typing.Sequence[TaggedImage], up_to: Relation) -> dict[pathlib.Path, tuple[int, int]]:
        """
        :returns: For the grouped images: the position of their group in `dataset` (that of its earliest image),
            and their position within the group.
        """
        
        positions = {image.path: pos for pos, image in enumerate(dataset)}
        result: dict[pathlib.Path, tuple[int, int]] = {}
        for group in self.groups(up_to):
            in_dataset = [positions[image.path] for image in group.images if image.path in positions]
            if not in_dataset:
                continue
            anchor = min(in_dataset)
            for pos, image in enumerate(group.images):
                result[image.path] = (anchor, pos)
        return result
    
    def view(self, dataset: Dataset, up_to: Relation = Relation.RELATED) -> Dataset:
        """
        A view (see `Dataset.view`) of only the grouped images of the dataset, with each group's images next
        to each other (in the group's order), and the groups in the order of their earliest images in the dataset.
        """
        
        order = self._order(dataset, up_to)
        return dataset.view(lambda image: image.path in order).sort(key=lambda image: order[image.path])
    
    def sort(self, dataset: Dataset, up_to: Relation = Relation.RELATED) -> Dataset:
        """
        Reorders the dataset in place, so that each group's images are next to each other (at the position of
        the group's earliest image). The other images keep their order.
        """
        
        order = self._order(dataset, up_to)
        positions = {image.path: pos for pos, image in enumerate(dataset)}
        return dataset.sort(key=lambda image: order.get(image.path, (positions[image.path], 0)))
    
    def info(self, up_to: Relation = Relation.RELATED) -> InfoFunc:
        """
        Shows each image's group and the image it's closest to in the widgets (see `InfoFunc`).
        """
        
        groups = self.groups(up_to)
        located: dict[pathlib.Path, tuple[SimilarityGroup, int]] = {
            member.image.path: (group, pos)
            for group in groups
            for pos, member in enumerate(group)
        }
        group_numbers = {id(group): number for number, group in enumerate(groups, 1)}
        
        def group_info(image: TaggedImage) -> str:
            if image.path not in located:
                return "none"
            group, pos = located[image.path]
            return f"{group_numbers[id(group)]} of {len(groups)} (image {pos + 1} of {len(group)}, {group.relation.label})"
        
        def closest_info(image: TaggedImage) -> str:
            if image.path not in located:
                return "none"
            group, pos = located[image.path]
            closest = group.members[pos].closest
            if closest is None:
                return "none (likely the best version)"
            other, match = closest
            return f"image {other + 1}, {group.members[other].image.path.name}: {match.describe()}"
        
        return {
            "Similarity group": group_info,
            "Closest to": closest_info,
        }
    
    def __repr__(self) -> str:
        groups = self.groups()
        by_relation = {relation: sum(group.relation == relation for group in groups) for relation in Relation}
        details = ", ".join(f"{count} {relation.label}" for relation, count in by_relation.items() if count)
        return f"<SimilarityResult: {len(groups)} groups of {sum(len(group) for group in groups)} images{f" ({details})" if details else ""}>"


class SimilarityFinder:
    """
    Finds the matching images of a dataset (see the module documentation).
    """
    
    criteria: tuple[Criterion, ...]
    store: FeatureStore
    include_new_images: bool
    quality: typing.Callable[[TaggedImage], typing.Any]
    workers: int | None
    
    def __init__(
        self,
        criteria: typing.Iterable[Criterion] = DEFAULT_CRITERIA,
        *,
        store: FeatureStore | pathlib.Path | str | None = FeatureStore.DEFAULT_PATH,
        include_new_images: bool = False,
        quality: typing.Callable[[TaggedImage], typing.Any] = default_quality,
        workers: int | None = None,
    ):
        """
        :param criteria: When the images match. See `DEFAULT_CRITERIA`.
        :param store: Where the features are kept (see `FeatureStore`). `None` keeps them in memory only.
        :param include_new_images: Whether to include the new images (made from the other images, see
            `MutableRoot`), e.g. crops. They're similar to their parents on purpose, so they're left out by default.
            Even when included, images made from the same image don't match each other.
        :param quality: A key choosing the best image of each group (see `default_quality`).
        :param workers: See `FeatureStore.compute`.
        """
        
        self.criteria = tuple(criteria)
        self.store = FeatureStore.cast(store)
        self.include_new_images = include_new_images
        self.quality = quality
        self.workers = workers
    
    @property
    def features(self) -> list[Feature]:
        return list(dict.fromkeys(criterion.feature for criterion in self.criteria))
    
    def unload_models(self) -> None:
        """
        Frees the memory of the models used by the features (see `Feature.unload`). They're loaded again when needed.
        """
        
        for feature in self.features:
            feature.unload()
    
    def find(
        self,
        images: typing.Sequence[TaggedImage],
        *,
        progressbar: typing.Callable[[list[TaggedImage]], typing.Iterable[TaggedImage]] = lambda x: x,
    ) -> SimilarityResult:
        """
        :param progressbar: See `FeatureStore.compute`.
        """
        
        images = [image for image in images if self.include_new_images or not image.derived_from]
        values = self.store.compute(images, self.features, progressbar=progressbar, workers=self.workers)
        lineage = [image.derived_from[0] if image.derived_from else image.path for image in images]
        
        matches: dict[tuple[int, int], Match] = {}
        for feature in self.features:
            criteria = [criterion for criterion in self.criteria if criterion.feature == feature]
            indices = [idx for idx, value in enumerate(values[feature]) if value is not None]
            if len(indices) < 2:
                continue
            
            stacked = np.stack([values[feature][idx] for idx in indices])
            max_distance = max(criterion.max_distance for criterion in criteria)
            for i, j, distance in _close_pairs(stacked, feature.metric, max_distance):
                i, j = indices[i], indices[j]
                if lineage[i] == lineage[j]:
                    continue
                
                criterion = min(
                    (criterion for criterion in criteria if distance <= criterion.max_distance),
                    key=lambda criterion: criterion.relation,
                )
                score = distance / criterion.max_distance if criterion.max_distance else 0.0
                
                match = matches.get((i, j))
                if match is None:
                    matches[(i, j)] = Match(criterion.relation, {feature: distance}, score)
                    continue
                match.distances[feature] = distance
                if (criterion.relation, score) < (match.relation, match.score):
                    match.relation, match.score = criterion.relation, score
        
        return SimilarityResult(images, matches, quality=self.quality)
    
    def distances(self, a: TaggedImage, b: TaggedImage) -> dict[Feature, float | None]:
        """
        The distances between two images by each feature (`None` where a feature doesn't apply), e.g. to see
        why they do or don't match, or to tune the thresholds. Exact features give 0 or infinity.
        """
        
        values = self.store.compute([a, b], self.features, workers=self.workers)
        result: dict[Feature, float | None] = {}
        for feature in self.features:
            first, second = values[feature]
            result[feature] = None if first is None or second is None else _distance(first, second, feature.metric)
        return result


def _distance(first: np.ndarray, second: np.ndarray, metric: Metric) -> float:
    match metric:
        case "exact":
            return 0.0 if np.array_equal(first, second) else float("inf")
        case "hamming":
            return float(np.unpackbits(first ^ second).sum())
        case "euclidean":
            return float(np.linalg.norm(first.astype(np.float64) - second.astype(np.float64)))
        case "cosine":
            first, second = first.astype(np.float64), second.astype(np.float64)
            return float(1 - first @ second / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-12))


# Note: How many distances are computed at once, to bound the memory usage
_BLOCK_SIZE: typing.Final[int] = 1 << 23


def _close_pairs(values: np.ndarray, metric: Metric, max_distance: float) -> typing.Iterator[tuple[int, int, float]]:
    """
    :returns: The pairs `(i, j, distance)` (with `i < j`) of rows of `values` that are at most `max_distance` apart.
    """
    
    count = len(values)
    
    if metric == "exact":
        by_value: dict[bytes, list[int]] = {}
        for idx, value in enumerate(values):
            by_value.setdefault(value.tobytes(), []).append(idx)
        for indices in by_value.values():
            for pos, i in enumerate(indices):
                for j in indices[pos + 1:]:
                    yield i, j, 0.0
        return
    
    if metric == "hamming":
        # Packed into 64-bit words, so that the XOR and the popcount process 8 bytes at once
        padding = -values.shape[1] % 8
        prepared = np.pad(values, ((0, 0), (0, padding))).view(np.uint64)
    elif metric == "euclidean":
        prepared = values.astype(np.float64)
        squared_norms = (prepared ** 2).sum(axis=1)
    else:
        prepared = values.astype(np.float32)
        norms = np.linalg.norm(prepared, axis=1, keepdims=True)
        prepared /= np.where(norms == 0, 1, norms)
    
    rows = max(1, _BLOCK_SIZE // max(1, count * prepared.shape[1]))
    for start in range(0, count, rows):
        block = prepared[start:start + rows]
        others = prepared[start:]
        match metric:
            case "hamming":
                distances = np.bitwise_count(block[:, None, :] ^ others[None, :, :]).sum(axis=2)
            case "euclidean":
                squared = squared_norms[start:start + rows, None] + squared_norms[None, start:] - 2 * block @ others.T
                distances = np.sqrt(np.maximum(squared, 0))
            case "cosine":
                distances = 1 - block @ others.T
        
        # Only the pairs with `i < j`
        close = (distances <= max_distance) & (np.arange(len(block))[:, None] < np.arange(len(others))[None, :])
        for i, j in zip(*np.nonzero(close)):
            yield start + int(i), start + int(j), float(distances[i, j])


__all__ = [
    "Relation",
    "Criterion",
    "HASH_CRITERIA",
    "DEFAULT_CRITERIA",
    "Match",
    "GroupMember",
    "SimilarityGroup",
    "default_quality",
    "SimilarityResult",
    "SimilarityFinder",
]

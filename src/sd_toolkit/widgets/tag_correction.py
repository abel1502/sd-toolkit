import typing
import pathlib
import zlib

import ipywidgets
import numpy as np
import traitlets
from attrs import define, field
from loguru import logger

from sd_toolkit.tags import TagLike, tag_confidence, tag_origin
from sd_toolkit.dataset import TaggedImage
from sd_toolkit.storage import load, save
from sd_toolkit.autotag.correction import CorrectedTag, TagCorrectionReport, TagCorrector, TagLabel, TagModel
from sd_toolkit.widgets.base import Messages, use_cattrs
from sd_toolkit.widgets.viewer import ImageViewerWidget, InfoFunc, MarkStyle


type SortMode = typing.Literal["uncertain", "changes", "random", "certain"]
"""
How the unlabeled images are sorted (after the labeled ones):
- `"uncertain"`: the most uncertain predictions first, i.e. the images whose labels teach the most. A share of the
  images are picked at random instead (see the `explore` parameter of `TagCorrectionWidget`).
- `"changes"`: the images whose tags the prediction would change first (the most confident first), then the rest
  like `"uncertain"`. For checking the changes before applying them.
- `"random"`: in a random order.
- `"certain"`: the most certain predictions first.
"""

type LabelName = typing.Literal["present", "absent", "ambiguous"]


@define
class SavedTagLabels:
    """
    The labels made in a `TagCorrectionWidget`, by tag (see `CorrectedTag.key`) and image path, in the order they
    were first made.
    """
    
    _labels: dict[str, dict[pathlib.Path, TagLabel]] = field(factory=dict)
    
    @classmethod
    def load_or_create(cls, path: pathlib.Path | str) -> SavedTagLabels:
        path = pathlib.Path(path)
        return load(SavedTagLabels, path) if path.is_file() else cls()
    
    def save(self, path: pathlib.Path | str) -> None:
        save(self, path, overwrite=True)
    
    def of(self, key: str) -> dict[pathlib.Path, TagLabel]:
        """
        Note: Don't modify the result.
        """
        
        return self._labels.get(key, {})
    
    def set(self, key: str, path: pathlib.Path, label: TagLabel | None) -> bool:
        """
        :param label: `None` removes the label.
        :returns: Whether anything changed.
        """
        
        labels = self._labels.setdefault(key, {})
        if labels.get(path) == label:
            return False
        
        if label is None:
            del labels[path]
        else:
            labels[path] = label
        return True


@define
class TagChoice:
    key: str
    known: bool
    """
    Whether the autotagger has the tag (otherwise it's learned from the embedding alone).
    """


@define
class MemberScore:
    name: str
    probability: float


@define
class ImageScores:
    """
    The current image's label and predictions, for the frontend.
    """
    
    label: LabelName | None
    random: bool
    """
    Whether the image was picked at random (see `SortMode`), or labeled as such.
    """
    probability: float | None
    """
    The prediction (`None` for the images without features, and while the tag isn't predicted, see
    `TagModel.predicts`).
    """
    ensemble: float | None
    members: list[MemberScore]
    present: bool
    """
    Whether the image has the tag currently.
    """
    confidence: float | None
    origin: str | None
    confirmed: bool
    decided: bool
    """
    Whether the image has the tag after applying.
    """


@define
class SetLabelMessage:
    label: LabelName | None
    indices: list[int] | None = None
    """
    The images to label (e.g. the ones selected in the grid view). Defaults to the current one.
    """


@define
class SetTagMessage:
    idx: int


@define
class SetSortMessage:
    mode: SortMode


@define
class RerankMessage:
    pass


_MARK_STYLES: typing.Final[list[MarkStyle | None]] = [
    None,
    MarkStyle("Present", "#16a34a"),
    MarkStyle("Absent", "#dc2626"),
    MarkStyle("Ambiguous", "#d97706"),
    MarkStyle("Confirmed in the tags", "#0d9488", dashed=True),
    MarkStyle("Predicted present", "#16a34a", dashed=True),
    MarkStyle("Would be added", "#2563eb", dashed=True),
    MarkStyle("Would be removed", "#ea580c", dashed=True),
]


class TagCorrectionWidget(ImageViewerWidget):
    """
    A widget for correcting an autotagger's predictions of a tag (one at a time, see `tags`), by labeling a few images:
    the predictions for the rest are learned from the labels (see `TagCorrector`), and refitted after each label.
    
    The labeled images come first (in the order they were labeled), followed by the rest, sorted by `SortMode`: by
    default, the ones the labels teach the most. The order is only updated every `batch` labels (or on request), so
    that the images don't move around while labeling. The stats show how many errors are likely left among the
    predictions: once it's low enough, apply the results with `apply`.
    
    The tags are read from the images (the current ones, and the confirmed ones count as labeled, see
    `TagCorrector.fit`), but not changed until `apply`.
    """
    
    _component: str = traitlets.Unicode("tag_correction").tag(sync=True)
    _shows_tags: typing.ClassVar[bool] = True
    
    # Traitlets (Py -> JS)
    tag_choices: list[TagChoice] = traitlets.List(default_value=[]).tag(sync=True, **use_cattrs(list[TagChoice]))
    tag_idx: int = traitlets.Int(0).tag(sync=True)
    sort_mode: str = traitlets.Unicode("uncertain").tag(sync=True)
    scores: ImageScores | None = traitlets.Any(None, allow_none=True).tag(sync=True, **use_cattrs(ImageScores | None))
    stats: TagCorrectionReport | None = traitlets.Any(None, allow_none=True).tag(sync=True, **use_cattrs(TagCorrectionReport | None))
    queue_start: int = traitlets.Int(0).tag(sync=True)
    """
    The index of the first unlabeled image (as of the last sorting).
    """
    pending: int = traitlets.Int(0).tag(sync=True)
    """
    The number of labels since the images were last sorted.
    """
    
    # Traitlets (Py <-> JS)
    auto_advance: bool = traitlets.Bool(True).tag(sync=True)
    
    _tags: list[CorrectedTag]
    _corrector: TagCorrector
    _saved: SavedTagLabels
    _saved_path: pathlib.Path | None
    _tag: int
    _sort: SortMode
    _explore: float
    _batch: int
    _progressbar: typing.Callable
    _images: list[TaggedImage]
    """
    The images in the widget, in the dataset's order (see `_build_dataset`).
    """
    _model: TagModel | None
    _marks: dict[pathlib.Path, int]
    _random_picks: set[pathlib.Path]
    _first_unlabeled: int
    
    def __init__(
        self,
        dataset: typing.Sequence[TaggedImage],
        tags: typing.Iterable[CorrectedTag | TagLike],
        *,
        saved_labels: pathlib.Path | str | None,
        corrector: TagCorrector | None = None,
        sort: SortMode = "uncertain",
        explore: float = 0.1,
        batch: int = 15,
        auto_advance: bool = True,
        info: InfoFunc | None = None,
        show_new_images: bool = True,
        grid: bool = False,
        out: ipywidgets.Output | None = None,
        progressbar: typing.Callable = lambda x: x,
    ):
        """
        :param dataset: The images to label and predict.
        :param tags: The tags to correct, one at a time (switched in the widget). E.g.
            `["1boy", sdt.CorrectedTag("wolf_girl", proxies=["wolf_ears"])]`.
        :param saved_labels: The path to a file where the labels will be saved to and restored from. Highly
            recommended, since it allows re-running the widget (and `apply`) fully automatically.
        :param corrector: The autotagger, the embedding and the settings of the predictions. Note: Computing the
            features of the images the first time takes a while (see `progressbar`).
        :param sort: See `SortMode`. Can be changed in the widget.
        :param explore: The share of the images picked at random in the `"uncertain"` order, for the unbiased error
            estimates of `TagCorrectionReport` (and so that the labels cover the whole dataset).
        :param batch: The number of labels after which the images are sorted again (when labeling with auto-advance).
        :param auto_advance: If `True`, labeling an image advances to the next one.
        :param info: Computes additional properties to display for each image.
        :param show_new_images: Whether to show the new images made from the images. See `ImageViewerWidget`.
        :param grid: Whether to start in the grid view (it can be toggled in the widget).
        :param out: If specified, the output of event handlers will be captured into it.
        :param progressbar: For computing the features (see `FeatureStore.compute`), e.g. `tqdm`.
        """
        
        self._tags = [CorrectedTag.cast(tag) for tag in tags]
        if not self._tags:
            raise ValueError("Expected at least one tag")
        keys = [tag.key for tag in self._tags]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate tags: {keys}")
        if not 0 <= explore < 1:
            raise ValueError(f"Expected `explore` in [0, 1), got {explore}")
        
        self._corrector = corrector if corrector is not None else TagCorrector()
        self._saved_path = pathlib.Path(saved_labels) if saved_labels is not None else None
        self._saved = SavedTagLabels.load_or_create(self._saved_path) if self._saved_path is not None else SavedTagLabels()
        self._tag = 0
        self._sort = sort
        self._explore = explore
        self._batch = batch
        self._progressbar = progressbar
        self._images = []
        self._model = None
        self._marks = {}
        self._random_picks = set()
        self._first_unlabeled = 0
        
        super().__init__(
            dataset,
            info=info,
            show_new_images=show_new_images,
            grid=grid,
            out=out,
            mark_styles=_MARK_STYLES,
            auto_advance=auto_advance,
            sort_mode=sort,
            tag_choices=self._tag_choices(),
        )
        
        self.go_to(self._first_unlabeled)
    
    @property
    def corrected_tags(self) -> list[CorrectedTag]:
        return list(self._tags)
    
    @property
    def current_tag(self) -> CorrectedTag:
        return self._tags[self._tag]
    
    def labels(self, tag: CorrectedTag | TagLike | None = None) -> dict[pathlib.Path, TagLabel]:
        """
        The labels of a tag (the current one by default), by image path.
        """
        
        return dict(self._saved.of(self._resolve(tag).key))
    
    def model(self, tag: CorrectedTag | TagLike | None = None) -> TagModel:
        """
        The predictions of a tag (the current one by default), e.g. for its `report`.
        """
        
        resolved = self._resolve(tag)
        if resolved is self.current_tag and self._model is not None:
            return self._model
        return self._fit(resolved)
    
    def apply(self) -> dict[str, int]:
        """
        Sets the tags of the images to the labels and the predictions, for all the tags (see `TagModel.apply`).
        
        :returns: The number of images changed, by tag.
        """
        
        result = {tag.key: self._fit(tag).apply(self._images) for tag in self._tags}
        self.refresh()
        return result
    
    def rerank(self) -> None:
        """
        Sorts the images again (see `SortMode`) with the current predictions, and goes to the first unlabeled one.
        """
        
        with self.hold_sync():
            self.pending = 0
            self.refresh()
            self.go_to(self._first_unlabeled)
    
    def _resolve(self, tag: CorrectedTag | TagLike | None) -> CorrectedTag:
        if tag is None:
            return self.current_tag
        key = CorrectedTag.cast(tag).key
        found = next((candidate for candidate in self._tags if candidate.key == key), None)
        if found is None:
            raise ValueError(f"{key!r} is not one of the widget's tags")
        return found
    
    def _fit(self, tag: CorrectedTag) -> TagModel:
        return self._corrector.fit(self._images, tag, self._saved.of(tag.key), progressbar=self._progressbar)
    
    def _tag_choices(self) -> list[TagChoice]:
        return [TagChoice(key=tag.key, known=self._corrector.knows(tag)) for tag in self._tags]
    
    def _save(self) -> None:
        if self._saved_path is not None:
            self._saved.save(self._saved_path)
    
    # Fitting and sorting
    
    def _refit(self) -> None:
        self._model = self._fit(self.current_tag)
        model = self._model
        labels = self._saved.of(self.current_tag.key)
        decided = model.decided()
        predicted = model.predicted
        present = model.present
        known = model.known
        has_features = model.has_features
        
        marks: dict[pathlib.Path, int] = {}
        for row, image in enumerate(self._images):
            label = labels.get(image.path)
            if label is not None:
                marks[image.path] = {True: 1, False: 2, None: 3}[label.present]
            elif known[row]:
                marks[image.path] = 4
            elif not has_features[row] or not model.predicts or not predicted[row] and not present[row]:
                marks[image.path] = 0
            elif decided[row] == present[row]:
                marks[image.path] = 5
            else:
                marks[image.path] = 6 if decided[row] else 7
        self._marks = marks
    
    def _rank(self, images: list[TaggedImage]) -> list[TaggedImage]:
        assert self._model is not None
        model = self._model
        labels = self._saved.of(self.current_tag.key)
        by_path = {image.path: image for image in images}
        
        labeled = [by_path[path] for path in labels if path in by_path]
        rows = np.array([model.row(image) for image in images])
        known = model.known[rows]
        has_features = model.has_features[rows]
        pool = np.flatnonzero(~known & has_features)
        # Note: Confirmed in the tags, or without features
        rest = [images[idx] for idx in np.flatnonzero(known | ~has_features) if images[idx].path not in labels]
        
        uncertainty = model.uncertainty()[rows]
        # Note: Seeded by the tag and the number of labels, so that the order is reproducible but changes as the labels
        # are added
        rng = np.random.default_rng([zlib.crc32(self.current_tag.key.encode()), len(labels)])
        # Note: Random tie-breaking (e.g. for the tags the autotagger doesn't know, all equally uncertain without labels)
        jitter = rng.random(len(images)) * 1e-6
        self._random_picks = set()
        
        match self._sort:
            case "uncertain":
                order = pool[np.argsort(-(uncertainty[pool] + jitter[pool]), kind="stable")]
                if self._explore > 0 and len(order) > 1:
                    order = self._interleave_random(order, rng, images)
            case "certain":
                order = pool[np.argsort(uncertainty[pool] + jitter[pool], kind="stable")]
            case "random":
                order = rng.permutation(pool)
            case "changes":
                changes = model.changes()[rows]
                # The changes first (the most certain first), then the rest (the most uncertain first)
                key = np.where(changes[pool], uncertainty[pool] - 1e6, -uncertainty[pool]) + jitter[pool]
                order = pool[np.argsort(key, kind="stable")]
            case _:
                raise ValueError(f"Unknown sort mode {self._sort!r}")
        
        self._first_unlabeled = len(labeled)
        return [*labeled, *(images[idx] for idx in order), *rest]
    
    def _interleave_random(self, order: np.ndarray, rng: np.random.Generator, images: list[TaggedImage]) -> np.ndarray:
        """
        Replaces every few images (see `explore`) with one picked at random from the rest.
        """
        
        step = max(2, round(1 / self._explore))
        randoms = iter(rng.permutation(order))
        ranked = iter(order)
        placed = np.zeros(len(images), dtype=bool)
        result = np.empty(len(order), dtype=int)
        # Note: Each position takes the next image of its source that wasn't placed yet, which always exists, since
        # both sources hold all the images
        for position in range(len(order)):
            is_random = position % step == step - 1
            idx = next(idx for idx in (randoms if is_random else ranked) if not placed[idx])
            if is_random:
                self._random_picks.add(images[idx].path)
            placed[idx] = True
            result[position] = idx
        return result
    
    # Labels
    
    def _set_labels(self, images: list[TaggedImage], label: LabelName | None) -> bool:
        key = self.current_tag.key
        labels = self._saved.of(key)
        changed = False
        for image in images:
            if label is None:
                new = None
            else:
                old = labels.get(image.path)
                random = old.random if old is not None else image.path in self._random_picks
                new = TagLabel({"present": True, "absent": False, "ambiguous": None}[label], random=random)
            changed |= self._saved.set(key, image.path, new)
        
        if changed:
            self._save()
            self._refit()
        return changed
    
    messages: typing.ClassVar[Messages] = Messages()
    messages.register_messages(dict(
        set_label=SetLabelMessage,
        set_tag=SetTagMessage,
        set_sort=SetSortMessage,
        rerank=RerankMessage,
    ))
    
    @messages.register_handler
    def _do_set_label(self, msg: SetLabelMessage) -> None:
        logger.debug(f"Set label {msg}")
        
        current = msg.indices is None
        if current:
            image = self.current_image
            if image is None:
                return
            images = [image]
        else:
            images = [self.dataset[idx] for idx in msg.indices or () if 0 <= idx < len(self.dataset)]
        
        changed = self._set_labels(images, msg.label)
        
        with self.hold_sync():
            if changed:
                self.pending += len(images)
                self.refresh_marks()
                self._update_stats()
                self._refresh_scores()
            if not (current and self.auto_advance and msg.label is not None):
                return
            if self.pending >= self._batch:
                self.rerank()
            else:
                self.go_to(self.image_idx + 1)
    
    @messages.register_handler
    def _do_set_tag(self, msg: SetTagMessage) -> None:
        logger.debug(f"Set tag {msg}")
        
        if not 0 <= msg.idx < len(self._tags) or msg.idx == self._tag:
            return
        self._tag = msg.idx
        with self.hold_sync():
            self.tag_idx = msg.idx
            self.rerank()
            self.tag_choices = self._tag_choices()
    
    @messages.register_handler
    def _do_set_sort(self, msg: SetSortMessage) -> None:
        logger.debug(f"Set sort {msg}")
        
        self._sort = msg.mode
        with self.hold_sync():
            self.sort_mode = msg.mode
            self.rerank()
    
    @messages.register_handler
    def _do_rerank(self, msg: RerankMessage) -> None:
        self.rerank()
    
    # Hooks
    
    @typing.override
    def _build_dataset(self) -> typing.Sequence[TaggedImage]:
        self._images = list(super()._build_dataset())
        self._refit()
        return self._rank(self._images)
    
    @typing.override
    def _on_show(self, image: TaggedImage | None) -> None:
        self.queue_start = self._first_unlabeled
        self._update_stats()
        self._refresh_scores()
    
    @typing.override
    def _mark(self, image: TaggedImage) -> int:
        return self._marks.get(image.path, 0)
    
    def _update_stats(self) -> None:
        self.stats = self._model.report if self._model is not None else None
    
    def _refresh_scores(self) -> None:
        image = self.current_image
        model = self._model
        row = model.row(image) if image is not None and model is not None else None
        if image is None or model is None or row is None:
            self.scores = None
            return
        
        label = self._saved.of(self.current_tag.key).get(image.path)
        existing = image.tags.find_only_or(self.current_tag.tag, None)
        has_features = bool(model.has_features[row])
        ensemble = model.ensemble_probabilities
        self.scores = ImageScores(
            label=None if label is None else "present" if label.present else "absent" if label.present is False else "ambiguous",
            random=label.random if label is not None else image.path in self._random_picks,
            probability=float(model.probabilities[row]) if has_features and model.predicts else None,
            ensemble=float(ensemble[row]) if ensemble is not None and has_features else None,
            members=[MemberScore(name, float(values[row])) for name, values in model.member_probabilities.items()] if has_features else [],
            present=existing is not None,
            confidence=tag_confidence.of(existing) if existing is not None else None,
            origin=tag_origin.of(existing) if existing is not None else None,
            confirmed=bool(model.known[row]) and label is None,
            decided=bool(model.decided()[row]),
        )


__all__ = [
    "TagCorrectionWidget",
]

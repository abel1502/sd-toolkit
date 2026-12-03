"""
Finds the tags of an autotagger's predictions worth correcting on a dataset (see `TagAudit`), e.g. to pick the tags
for `widgets.TagCorrectionWidget`.
"""

import re
import typing
import html

import numpy as np
from attrs import define, frozen

from sd_toolkit.image import TaggedImage
from sd_toolkit.tag_database import DanbooruTagDatabase, normalize_tag_name, styled_like
from sd_toolkit.autotag.classifier import LabelCategory
from sd_toolkit.autotag.correction import _Evidence, _logit, _sigmoid


type ConflictKind = typing.Literal["counts", "solo", "no_humans", "character", "exclusive"]
"""
- `"counts"`: several counts of the same kind of character (e.g. `1girl` and `2girls`, or `1girl` and
  `multiple_girls`).
- `"solo"`: `solo` with several characters.
- `"no_humans"`: `no_humans` with characters counted.
- `"character"`: fewer girls or boys counted than the characters recognized (by their typical tags in the tag
  database).
- `"exclusive"`: several tags of a group given as mutually exclusive (see `TagCorrector.audit`).
"""


_COUNT_RE: typing.Final[re.Pattern] = re.compile(r"^(\d)(\+?)(girl|boy|other)s?$")
_MULTIPLE: typing.Final[dict[str, str]] = dict(girl="multiple_girls", boy="multiple_boys", other="multiple_others")
# Note: The characters' typical tags (see `DanbooruTagDatabase`) aren't all danbooru tags, e.g. `girl`
_FEMALE_MARKERS: typing.Final[frozenset[str]] = frozenset({"girl"})
_MALE_MARKERS: typing.Final[frozenset[str]] = frozenset({"boy", "male", "otoko_no_ko"})

_UNCERTAIN: typing.Final[float] = float(_logit(0.8))
_CONFIDENT: typing.Final[float] = float(_logit(0.95))


@frozen
class TagAuditRow:
    """
    How the autotagger does on a tag, over a dataset.
    """
    
    tag: str
    """
    In the danbooru style.
    """
    category: LabelCategory
    predicted: int
    """
    The number of images the tag is predicted for (with the ensemble's threshold).
    """
    uncertain: int
    """
    The number of images with a probability between 20% and 80%.
    """
    expected_errors: float
    """
    The sum of the probability of the other outcome (as in `TagCorrectionReport.expected_errors`), over the images
    with a probability between 5% and 95% (the tiny probabilities of the confident predictions mostly reflect the
    calibration, rather than doubt, but add up over many images).
    """
    disagreements: int
    """
    The number of images the autotagger's models disagree about (some above their threshold, some below).
    """
    conflicts: int
    """
    The number of images where the tag is part of a conflict (see `TagAudit.conflicts`).
    """
    false_positives: int | None
    """
    Among the reviewed images (see `TagCorrector.audit`), the number of predictions missing from their tags. `None`
    without reviewed images.
    """
    false_negatives: int | None
    
    @property
    def reviewed_errors(self) -> int | None:
        return None if self.false_positives is None or self.false_negatives is None else self.false_positives + self.false_negatives


@frozen
class TagConflict:
    """
    Predictions of an image that contradict each other.
    """
    
    image: TaggedImage
    kind: ConflictKind
    tags: tuple[str, ...]
    """
    The tags involved (in the danbooru style).
    """
    description: str


_COLUMNS: typing.Final[tuple[tuple[str, str], ...]] = (
    ("tag", "Tag"),
    ("category", "Category"),
    ("predicted", "Predicted"),
    ("uncertain", "Uncertain"),
    ("expected_errors", "Expected errors"),
    ("disagreements", "Disagreements"),
    ("conflicts", "Conflicts"),
    ("false_positives", "False pos."),
    ("false_negatives", "False neg."),
)


@define(eq=False)
class TagAudit:
    """
    Which of an autotagger's tags are likely wrong on a dataset (see `TagCorrector.audit`), from its own uncertainty,
    the disagreements of its models, the conflicts between its predictions, and optionally from a few fully reviewed
    images (the most reliable, see `TagAuditRow.false_positives`).
    
    The rows are sorted by `suggest`'s order. Note: the uncertainty and the expected errors assume that the
    autotagger is calibrated, which it only is on average over the tags.
    """
    
    rows: list[TagAuditRow]
    conflicts: list[TagConflict]
    images: list[TaggedImage]
    reviewed: int
    """
    The number of reviewed images.
    """
    _style_template: str | None = None
    
    def row(self, tag: str) -> TagAuditRow | None:
        name = normalize_tag_name(tag)
        return next((row for row in self.rows if row.tag == name), None)
    
    def top(
        self,
        n: int = 30,
        *,
        by: typing.Literal["suggested", "expected_errors", "uncertain", "disagreements", "conflicts", "reviewed_errors", "predicted"] = "suggested",
        categories: typing.Collection[LabelCategory] | None = None,
        min_predicted: int = 0,
    ) -> list[TagAuditRow]:
        """
        :param by: The ordering, see `suggest` for `"suggested"`.
        :param min_predicted: Leaves out the tags predicted for fewer images (e.g. to focus on the frequent tags,
            which matter the most for training).
        """
        
        rows = [
            row for row in self.rows
            if (categories is None or row.category in categories) and row.predicted >= min_predicted
        ]
        if by != "suggested":
            rows.sort(key=lambda row: -(getattr(row, by) or 0))
        return rows[:n]
    
    def suggest(self, n: int = 10, **kwargs: typing.Any) -> list[str]:
        """
        The tags most worth correcting, in the style of the dataset's tags (e.g. for `TagCorrectionWidget`): the most
        errors among the reviewed images first, then the most conflicts and expected errors.
        
        :param kwargs: See `top`.
        """
        
        return [self._styled(row.tag) for row in self.top(n, **kwargs)]
    
    def conflicting_images(self, kind: ConflictKind | None = None, tag: str | None = None) -> list[TaggedImage]:
        """
        The images with conflicts (of a kind, or involving a tag), e.g. to review them in a widget.
        """
        
        name = normalize_tag_name(tag) if tag is not None else None
        result = {
            id(conflict.image): conflict.image
            for conflict in self.conflicts
            if (kind is None or conflict.kind == kind) and (name is None or name in conflict.tags)
        }
        return list(result.values())
    
    def _styled(self, name: str) -> str:
        return styled_like(name, self._style_template) if self._style_template is not None else name
    
    def _cells(self, row: TagAuditRow) -> list[str]:
        cells = []
        for key, _ in _COLUMNS:
            value = getattr(row, key)
            cells.append("" if value is None else f"{value:.1f}" if isinstance(value, float) else str(value))
        return cells
    
    def __str__(self) -> str:
        rows = [[title for _, title in _COLUMNS], *(self._cells(row) for row in self.top(30))]
        widths = [max(len(row[idx]) for row in rows) for idx in range(len(_COLUMNS))]
        lines = [
            f"Audit of {len(self.images)} images ({self.reviewed} reviewed), {len(self.conflicts)} conflicts:",
            *("  ".join(cell.ljust(width) for cell, width in zip(row, widths)) for row in rows),
        ]
        return "\n".join(lines)
    
    def _repr_html_(self) -> str:
        header = "".join(f"<th>{html.escape(title)}</th>" for _, title in _COLUMNS)
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in self._cells(row)) + "</tr>"
            for row in self.top(30)
        )
        return (
            f"<p>Audit of {len(self.images)} images ({self.reviewed} reviewed), {len(self.conflicts)} conflicts"
            f" (the first 30 tags of {len(self.rows)}):</p>"
            f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"
        )


@define(eq=False)
class _Union:
    """
    The labels of all the members of an ensemble, merged by name.
    """
    
    names: list[str]
    categories: list[LabelCategory]
    columns: list[tuple[np.ndarray, np.ndarray]]
    """
    For each member: its columns of the merged labels, and their positions among the merged labels.
    """
    weights: np.ndarray
    """
    The total weight of the members that have each label.
    """
    counts: np.ndarray
    """
    The number of members that have each label.
    """
    
    @classmethod
    def of(cls, evidence: _Evidence, categories: typing.Collection[LabelCategory] | None) -> _Union:
        positions: dict[str, int] = {}
        names: list[str] = []
        label_categories: list[LabelCategory] = []
        for member in evidence.members:
            for name, column in member.index.items():
                category = member.categories[column]
                if name not in positions and (categories is None or category in categories):
                    positions[name] = len(names)
                    names.append(name)
                    label_categories.append(category)
        
        weights = np.zeros(len(names))
        counts = np.zeros(len(names), dtype=int)
        columns = []
        for member in evidence.members:
            pairs = [(column, positions[name]) for name, column in member.index.items() if name in positions]
            member_columns = np.array([column for column, _ in pairs], dtype=int)
            member_positions = np.array([position for _, position in pairs], dtype=int)
            weights[member_positions] += member.weight
            counts[member_positions] += 1
            columns.append((member_columns, member_positions))
        return cls(names=names, categories=label_categories, columns=columns, weights=weights, counts=counts)
    
    def logits(self, evidence: _Evidence, rows: slice) -> tuple[np.ndarray, np.ndarray]:
        """
        :returns: The ensemble's calibrated logits of the rows, and the number of members above their threshold.
        """
        
        count = len(range(*rows.indices(len(evidence.images))))
        total = np.zeros((count, len(self.names)), dtype=np.float32)
        above = np.zeros((count, len(self.names)), dtype=np.int8)
        for member, (columns, positions) in zip(evidence.members, self.columns):
            calibrated = member.logits[rows][:, columns].astype(np.float32) - member.shift[columns]
            total[:, positions] += member.weight * calibrated
            above[:, positions] += calibrated >= 0
        return total / self.weights.astype(np.float32), above


def _counts(predicted: set[str]) -> tuple[dict[str, int], list[tuple[ConflictKind, tuple[str, ...], str]]]:
    """
    :returns: The number of characters of each kind (girl, boy, other) according to the tags, and the conflicts
        between the count tags (without their image).
    """
    
    counts: dict[str, int] = {}
    conflicts: list[tuple[ConflictKind, tuple[str, ...], str]] = []
    by_kind: dict[str, list[tuple[str, int]]] = {}
    for name in predicted:
        if (match := _COUNT_RE.match(name)) is not None:
            by_kind.setdefault(match[3], []).append((name, int(match[1])))
    
    for kind in ("girl", "boy", "other"):
        tags = sorted(by_kind.get(kind, []), key=lambda item: item[1])
        multiple = _MULTIPLE[kind] in predicted
        if len(tags) > 1:
            names = tuple(name for name, _ in tags)
            conflicts.append(("counts", names, f"Several counts: {", ".join(names)}"))
        if tags:
            counts[kind] = tags[-1][1]
            if multiple and tags[-1][1] == 1:
                conflicts.append(("counts", (tags[-1][0], _MULTIPLE[kind]), f"{tags[-1][0]} with {_MULTIPLE[kind]}"))
        elif multiple:
            counts[kind] = 2
    return counts, conflicts


def audit(
    evidence: _Evidence,
    *,
    reviewed: typing.Collection[TaggedImage] = (),
    exclusive: typing.Iterable[typing.Iterable[str]] = (),
    database: DanbooruTagDatabase | None = None,
    categories: typing.Collection[LabelCategory] | None = ("general", "character"),
    chunk_size: int = 128,
) -> TagAudit:
    """
    See `TagCorrector.audit`.
    """
    
    union = _Union.of(evidence, categories)
    position = {name: idx for idx, name in enumerate(union.names)}
    count = len(union.names)
    
    predicted = np.zeros(count, dtype=int)
    uncertain = np.zeros(count, dtype=int)
    expected = np.zeros(count)
    disagreements = np.zeros(count, dtype=int)
    false_positives = np.zeros(count, dtype=int)
    false_negatives = np.zeros(count, dtype=int)
    
    reviewed_paths = {image.path for image in reviewed}
    exclusive_groups = [tuple(normalize_tag_name(name) for name in group) for group in exclusive]
    # The tags whose predictions the conflicts are checked on, for each image
    watched_names = {
        name for name in union.names
        if _COUNT_RE.match(name) or name in ("solo", "no_humans", *_MULTIPLE.values())
    } | {name for group in exclusive_groups for name in group if name in position}
    characters = np.array([category == "character" for category in union.categories])
    watched = np.array([name in watched_names for name in union.names]) | (characters if database is not None else False)
    predicted_sets: list[set[str]] = []
    
    for start in range(0, len(evidence.images), chunk_size):
        rows = slice(start, start + chunk_size)
        valid = evidence.valid[rows]
        logits, above = union.logits(evidence, rows)
        logits, above = logits[valid], above[valid]
        probabilities = _sigmoid(logits)
        
        positive = logits >= 0
        predicted += positive.sum(axis=0)
        uncertain += (np.abs(logits) < _UNCERTAIN).sum(axis=0)
        expected += np.where(np.abs(logits) < _CONFIDENT, np.minimum(probabilities, 1 - probabilities), 0).sum(axis=0)
        disagreements += ((above > 0) & (above < union.counts)).sum(axis=0)
        
        chunk_images = [image for image, ok in zip(evidence.images[rows], valid) if ok]
        for row, image in enumerate(chunk_images):
            predicted_sets.append({union.names[idx] for idx in np.flatnonzero(positive[row] & watched)})
            if image.path in reviewed_paths:
                tags = np.zeros(count, dtype=bool)
                for tag in image.tags:
                    idx = position.get(normalize_tag_name(tag.tag))
                    if idx is not None:
                        tags[idx] = True
                false_positives += positive[row] & ~tags
                false_negatives += ~positive[row] & tags
    
    conflicts: list[TagConflict] = []
    valid_images = [image for image, ok in zip(evidence.images, evidence.valid) if ok]
    sexes: dict[str, str | None] = {}
    for image, names in zip(valid_images, predicted_sets):
        counts, count_conflicts = _counts(names)
        found: list[tuple[ConflictKind, tuple[str, ...], str]] = list(count_conflicts)
        total = sum(counts.values())
        if "solo" in names and total >= 2:
            found.append(("solo", ("solo", *sorted(name for name in names if _COUNT_RE.match(name) or name in _MULTIPLE.values())), f"solo with {total} characters"))
        if "no_humans" in names and total >= 1:
            found.append(("no_humans", ("no_humans", *sorted(name for name in names if _COUNT_RE.match(name))), f"no_humans with {total} characters"))
        for group in exclusive_groups:
            present = tuple(name for name in group if name in names)
            if len(present) > 1:
                found.append(("exclusive", present, f"Exclusive: {", ".join(present)}"))
        if database is not None:
            found.extend(_character_conflicts(names, counts, database, sexes))
        conflicts.extend(TagConflict(image=image, kind=kind, tags=tags, description=description) for kind, tags, description in found)
    
    conflict_counts = np.zeros(count, dtype=int)
    for conflict in conflicts:
        for name in set(conflict.tags):
            if (idx := position.get(name)) is not None:
                conflict_counts[idx] += 1
    
    has_reviewed = bool(reviewed_paths & {image.path for image in valid_images})
    rows = [
        TagAuditRow(
            tag=name,
            category=union.categories[idx],
            predicted=int(predicted[idx]),
            uncertain=int(uncertain[idx]),
            expected_errors=float(expected[idx]),
            disagreements=int(disagreements[idx]),
            conflicts=int(conflict_counts[idx]),
            false_positives=int(false_positives[idx]) if has_reviewed else None,
            false_negatives=int(false_negatives[idx]) if has_reviewed else None,
        )
        for idx, name in enumerate(union.names)
    ]
    rows.sort(key=lambda row: (-(row.reviewed_errors or 0), -(row.conflicts + row.expected_errors)))
    
    template = next((tag.tag for image in evidence.images for tag in image.tags if " " in tag.tag or "_" in tag.tag), None)
    return TagAudit(
        rows=rows,
        conflicts=conflicts,
        images=list(evidence.images),
        reviewed=len(reviewed_paths & {image.path for image in valid_images}),
        style_template=template,
    )


def _character_conflicts(
    names: set[str],
    counts: dict[str, int],
    database: DanbooruTagDatabase,
    sexes: dict[str, str | None],
) -> list[tuple[ConflictKind, tuple[str, ...], str]]:
    """
    Checks the counts of girls and boys against the characters recognized (by their typical tags).
    
    :param sexes: A cache, by character.
    """
    
    by_sex: dict[str, set[str]] = {}
    for name in names:
        if name not in sexes:
            sexes[name] = _sex_of(name, database)
        sex = sexes[name]
        if sex is not None:
            by_sex.setdefault(sex, set()).add(name)
    
    result: list[tuple[ConflictKind, tuple[str, ...], str]] = []
    for sex, kind in (("female", "girl"), ("male", "boy")):
        known = sorted(by_sex.get(sex, ()))
        if len(known) > counts.get(kind, 0):
            count_tags = tuple(sorted(name for name in names if (match := _COUNT_RE.match(name)) and match[3] == kind))
            counted = ", ".join(count_tags) or f"no {kind}s"
            result.append(("character", (*known, *count_tags), f"{len(known)} {sex} character(s) ({", ".join(known)}) but {counted}"))
    return result


def _sex_of(name: str, database: DanbooruTagDatabase) -> str | None:
    info = database.info(name)
    if info is None or info.character_kind is None:
        return None
    # Note: The skins and the aliases rarely have typical tags of their own
    if info.parent is not None and not info.typical_tags:
        parent = database.info(info.parent)
        info = parent if parent is not None else info
    typical = set(info.typical_tags)
    female, male = bool(typical & _FEMALE_MARKERS), bool(typical & _MALE_MARKERS)
    if female == male:
        return None
    return "female" if female else "male"


__all__ = [
    "ConflictKind",
    "TagAuditRow",
    "TagConflict",
    "TagAudit",
]

import typing
import pathlib
import enum
import json
import re
import fnmatch
import struct
import shutil
import collections
from collections.abc import Iterable

import attrs
from xxhash import xxh3_128


# Header layout: an u64 little-endian header size, followed by the JSON header, followed by the tensor data.
# Tensor offsets in the header are relative to the start of the data, so the header can be replaced freely.
_HEADER_SIZE_FORMAT = "<Q"
_HEADER_SIZE_LEN = struct.calcsize(_HEADER_SIZE_FORMAT)
_METADATA_KEY = "__metadata__"


def _read_header(f: typing.BinaryIO) -> dict[str, typing.Any]:
    (size,) = struct.unpack(_HEADER_SIZE_FORMAT, f.read(_HEADER_SIZE_LEN))
    return json.loads(f.read(size))


def read_safetensors_metadata(path: pathlib.Path | str) -> dict[str, str]:
    with pathlib.Path(path).open("rb") as f:
        return dict(_read_header(f).get(_METADATA_KEY, {}))


def write_safetensors_with_metadata(
    src: pathlib.Path | str,
    dst: pathlib.Path | str,
    metadata: dict[str, str],
) -> None:
    """
    Copies the `src` `.safetensors` file to `dst`, replacing its metadata. The tensor data is copied as is.
    `dst` may be the same as `src`.
    """

    src = pathlib.Path(src)
    dst = pathlib.Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")

    with src.open("rb") as fin:
        header = _read_header(fin)
        if metadata:
            header[_METADATA_KEY] = metadata
        else:
            header.pop(_METADATA_KEY, None)

        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Padding to an 8-byte boundary, like the reference implementation does
        header_bytes += b" " * (-len(header_bytes) % 8)

        try:
            with tmp.open("wb") as fout:
                fout.write(struct.pack(_HEADER_SIZE_FORMAT, len(header_bytes)))
                fout.write(header_bytes)
                shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    tmp.replace(dst)


def hash_safetensors_data(path: pathlib.Path | str) -> str:
    """
    A hash of the tensor data of a `.safetensors` file, which doesn't depend on its metadata.
    """

    result = xxh3_128()
    with pathlib.Path(path).open("rb") as f:
        header = _read_header(f)
        header.pop(_METADATA_KEY, None)
        result.update(json.dumps(header, sort_keys=True).encode("utf-8"))
        while chunk := f.read(16 * 1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


class PatternMode(enum.StrEnum):
    LITERAL = "literal"
    GLOB = "glob"
    REGEX = "regex"


@attrs.frozen
class TagFilter:
    """
    Decides which training tags to keep. If `keep` is true, the tags matching any of the patterns are kept
    and the rest are dropped; otherwise, the matching tags are dropped.
    """

    patterns: tuple[str, ...] = attrs.field(converter=tuple)
    mode: PatternMode = attrs.field(default=PatternMode.LITERAL, converter=PatternMode)
    keep: bool = False

    _regexes: tuple[re.Pattern[str], ...] = attrs.field(init=False, repr=False, eq=False)

    @_regexes.default
    def _compile(self) -> tuple[re.Pattern[str], ...]:
        match self.mode:
            case PatternMode.LITERAL:
                return tuple(re.compile(re.escape(p)) for p in self.patterns)
            case PatternMode.GLOB:
                return tuple(re.compile(fnmatch.translate(p)) for p in self.patterns)
            case PatternMode.REGEX:
                return tuple(re.compile(p) for p in self.patterns)

    def matches(self, tag: str) -> bool:
        return any(r.fullmatch(tag) for r in self._regexes)

    def keeps(self, tag: str) -> bool:
        return self.matches(tag) == self.keep

    @staticmethod
    def keep_all() -> TagFilter:
        return TagFilter((), keep=False)

    @staticmethod
    def drop_all() -> TagFilter:
        return TagFilter((), keep=True)


@attrs.frozen
class PrunedDirectory:
    """The outcome of pruning a single dataset directory's tags, before adding a redaction message"""

    name: str
    dropped: dict[str, int]
    kept: dict[str, int]


type RedactionMessage = str | typing.Callable[[PrunedDirectory], str | None]
"""
The tag to add to each dataset directory, saying that tags were redacted. A string is only added to the directories
that had tags dropped; a function decides for itself (`None` meaning nothing is added).
"""


DEFAULT_REDACTION_MESSAGE = "other tags redacted as a precaution"


def default_redaction_message(directory: PrunedDirectory) -> str | None:
    """`DEFAULT_REDACTION_MESSAGE`, without the "other" if all tags were dropped. Nothing if none were."""

    if not directory.dropped:
        return None
    if not directory.kept:
        return DEFAULT_REDACTION_MESSAGE.removeprefix("other ")
    return DEFAULT_REDACTION_MESSAGE


type TagFrequency = dict[str, dict[str, int]]
"""Kohya's tag frequency format: a mapping from dataset directory to a mapping from tag to count."""


@attrs.frozen
class TagOccurrence:
    """A tag found in the metadata. `location` is the metadata key, followed by the path inside its JSON value."""

    location: str
    tag: str


@attrs.frozen
class TagPruneResult:
    metadata: dict[str, str]
    # Tag -> total count over the dataset directories (of the input for `dropped` and `kept`, of the output for `added`)
    dropped: dict[str, int]
    kept: dict[str, int]
    added: dict[str, int]
    leftovers: list[TagOccurrence]
    """Occurrences of the dropped tags elsewhere in the metadata (e.g. user-supplied captions prefixes or comments)."""

    @property
    def changed(self) -> bool:
        return bool(self.dropped or self.added)


def _prune_frequency(
    frequency: TagFrequency,
    tag_filter: TagFilter,
    message: RedactionMessage | None,
) -> tuple[TagFrequency, TagFrequency]:
    """Returns the pruned frequency, and the tags added to it"""

    result: TagFrequency = {}
    added: TagFrequency = {}

    for directory, tags in frequency.items():
        new_tags = {tag: count for tag, count in tags.items() if tag_filter.keeps(tag)}
        pruned = PrunedDirectory(
            name=directory,
            dropped={tag: count for tag, count in tags.items() if tag not in new_tags},
            kept=dict(new_tags),
        )

        note: str | None
        match message:
            case None:
                note = None
            case str():
                note = message if pruned.dropped else None
            case _:
                note = message(pruned)

        if note is not None and note not in new_tags:
            new_tags[note] = 1
            added[directory] = {note: 1}
        result[directory] = new_tags

    return result, added


def _total_counts(frequencies: Iterable[TagFrequency]) -> dict[str, int]:
    # The same counts are usually stored in several places, so the max over them is taken, not the sum
    per_directory: dict[tuple[str, str], int] = {}
    for frequency in frequencies:
        for directory, tags in frequency.items():
            for tag, count in tags.items():
                key = (directory, tag)
                per_directory[key] = max(per_directory.get(key, 0), count)

    totals: collections.Counter[str] = collections.Counter()
    for (_, tag), count in per_directory.items():
        totals[tag] += count
    return dict(totals.most_common())


def _normalize_tag(tag: str) -> str:
    return tag.strip().lower().replace("_", " ")


def find_tag_occurrences(metadata: dict[str, str], tags: Iterable[str]) -> list[TagOccurrence]:
    """
    Finds the given tags anywhere in the metadata: as JSON object keys, or as comma- or newline-separated items
    of strings. The comparison ignores case and treats underscores as spaces.
    """

    wanted = {_normalize_tag(tag): tag for tag in tags}
    result: list[TagOccurrence] = []

    def check(location: str, text: str, whole: bool = False) -> None:
        for item in [text] if whole else re.split(r"[,\n]", text):
            if (tag := wanted.get(_normalize_tag(item))) is not None:
                result.append(TagOccurrence(location, tag))

    def walk(location: str, value: typing.Any) -> None:
        match value:
            case dict():
                for k, v in value.items():
                    check(location, k, whole=True)
                    walk(f"{location}.{k}", v)
            case list():
                for i, v in enumerate(value):
                    walk(f"{location}[{i}]", v)
            case str():
                check(location, value)

    for key, value in metadata.items():
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        walk(key, parsed)

    return result


def prune_tags(
    metadata: dict[str, str],
    tag_filter: TagFilter,
    message: RedactionMessage | None = default_redaction_message,
) -> TagPruneResult:
    """
    Removes training tags from LoRA metadata (as written by kohya's sd-scripts): both `ss_tag_frequency`
    and each dataset's `tag_frequency` in `ss_datasets`. These are the only places sd-scripts puts the captions'
    tags in. Other occurrences of the dropped tags (e.g. in user-supplied caption prefixes, class tokens or comments)
    are not touched, but are reported in `leftovers`.

    If `message` is given, it's added as a tag (with a count of 1), see `RedactionMessage`.
    """

    metadata = dict(metadata)
    old_frequencies: list[TagFrequency] = []
    new_frequencies: list[TagFrequency] = []
    added_frequencies: list[TagFrequency] = []

    def process(frequency: TagFrequency) -> TagFrequency:
        new_frequency, added = _prune_frequency(frequency, tag_filter, message)
        old_frequencies.append(frequency)
        new_frequencies.append(new_frequency)
        added_frequencies.append(added)
        return new_frequency

    if "ss_tag_frequency" in metadata:
        metadata["ss_tag_frequency"] = json.dumps(process(json.loads(metadata["ss_tag_frequency"])), indent=4)

    if "ss_datasets" in metadata:
        datasets = json.loads(metadata["ss_datasets"])
        for dataset in datasets:
            if "tag_frequency" in dataset:
                dataset["tag_frequency"] = process(dataset["tag_frequency"])
        metadata["ss_datasets"] = json.dumps(datasets, separators=(",", ":"))

    if not old_frequencies:
        raise ValueError("The metadata contains no training tag data")

    old_totals = _total_counts(old_frequencies)
    dropped = {tag: count for tag, count in old_totals.items() if not tag_filter.keeps(tag)}
    added = _total_counts(added_frequencies)

    return TagPruneResult(
        metadata=metadata,
        dropped=dropped,
        kept={tag: count for tag, count in old_totals.items() if tag_filter.keeps(tag)},
        added=added,
        leftovers=find_tag_occurrences(metadata, dropped.keys() - added.keys()),
    )


def prune_tags_in_file(
    src: pathlib.Path | str,
    dst: pathlib.Path | str,
    tag_filter: TagFilter,
    message: RedactionMessage | None = default_redaction_message,
    dry_run: bool = False,
) -> TagPruneResult:
    result = prune_tags(read_safetensors_metadata(src), tag_filter, message=message)
    if not dry_run:
        write_safetensors_with_metadata(src, dst, result.metadata)
    return result


__all__ = [
    "read_safetensors_metadata",
    "write_safetensors_with_metadata",
    "hash_safetensors_data",
    "PatternMode",
    "TagFilter",
    "PrunedDirectory",
    "RedactionMessage",
    "DEFAULT_REDACTION_MESSAGE",
    "default_redaction_message",
    "TagOccurrence",
    "TagPruneResult",
    "find_tag_occurrences",
    "prune_tags",
    "prune_tags_in_file",
]

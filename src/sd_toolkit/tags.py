import typing
import re
import functools
import contextlib

import attrs
from attrs import define, field
from attrs.validators import instance_of, min_len
from nanotable import Table, SortedUniqueIndex, SortedMultiIndex, ConflictError
from loguru import logger

from sd_toolkit.metadata import Metadata, MetadataUpdate, MetadataField
from sd_toolkit.storage import CBOR_CONVERTER
from sd_toolkit.hierarchical_tags_format import HierarchicalTagsDict, parse_hierarchical_dict, format_hierarchical_dict, TagFormatHook
if typing.TYPE_CHECKING:
    from sd_toolkit.diff import TagsDiff
    from sd_toolkit.tag_lookup import TagLookup
    from sd_toolkit.tag_database import DanbooruTagDatabase


type TagLike = Tag | str | tuple[str, ...]


def _convert_tag_path(path: tuple[str, ...] | str) -> tuple[str, ...]:
    if isinstance(path, str):
        return (path,)
    return path


@define(str=False, eq=True, order=False, frozen=True)
class Tag:
    path: tuple[str, ...] = field(
        validator=[instance_of(tuple), min_len(1)],
        converter=_convert_tag_path,
    )
    metadata: Metadata = field(
        factory=Metadata,
        validator=instance_of(Metadata),
    )
    
    @classmethod
    def cast(cls, tag: TagLike) -> Tag:
        if isinstance(tag, cls):
            return tag
        
        if isinstance(tag, str) and "," in tag:
            raise ValueError(f"A tag cannot contain a comma, you probably wanted to use Tags.cast({tag!r}) instead")
        
        if not isinstance(tag, (tuple, str)):
            msg = f"Cannot cast {type(tag)} to a Tag"
            
            if hasattr(tag, "__iter__"):
                msg = f"{msg} (to avoid confusion, only tuples are valid hierarchical tags)"
            
            raise TypeError(msg)
        
        return cls(tag)
    
    @functools.cached_property
    def tag(self) -> str:
        return self.path[-1]
    
    def __str__(self) -> str:
        return self.tag
    
    def to_hierarchical_str(self) -> str:
        return Tags([self]).to_hierarchical_str(orphans="ignore", trailing_comma=False)
    
    def is_flat(self) -> bool:
        return len(self.path) == 1
    
    def is_nested(self) -> bool:
        return len(self.path) > 1
    
    def is_child_of(self, tag: TagLike) -> bool:
        tag = Tag.cast(tag)
        
        return self.path[:len(tag.path)] == tag.path
    
    def is_parent_of(self, tag: TagLike) -> bool:
        tag = Tag.cast(tag)
        
        return tag.is_child_of(self)
    
    @property
    def parent_path(self) -> tuple[str, ...]:
        return self.path[:-1]
    
    def moved(self, path: tuple[str, ...], *, parent_only: bool = False) -> Tag:
        if parent_only:
            path = path + (self.tag,)
        
        return attrs.evolve(self, path=path)
    
    def renamed(self, tag: str) -> Tag:
        return self.moved(self.parent_path + (tag,))
    
    def with_metadata(self, *updates: MetadataUpdate) -> Tag:
        return attrs.evolve(self, metadata=self.metadata.update(*updates))


type TagCategory = typing.Literal["artist", "character", "copyright", "general", "meta", "unknown"]

tag_category = MetadataField[TagCategory](
    "tag_category",
    TagCategory,
    default="unknown",
)

tag_is_trigger = MetadataField[bool](
    "tag_is_trigger",
    bool,
    default=False,
)

tag_origin = MetadataField[str](
    "origin",
    str,
    default="unknown",
)

tag_confidence = MetadataField[float](
    "tag_confidence",
    float,
    default=1.0,
)


type TagsLike = Tags | HierarchicalTagsDict | str | Tag | typing.Iterable[TagLike]


class _Indexes(typing.Protocol):
    path: SortedUniqueIndex[Tag, str]
    tag: SortedMultiIndex[Tag, str]


type TagMatch = typing.Literal["tag", "path"]


@define(str=False, repr=False, eq=True, order=False, init=False)
class Tags:
    _tags: Table[Tag, _Indexes, SortedUniqueIndex[Tag, str]] = field(
        factory=lambda: Table(of=Tag)
            .primary_index_on("path", sorted=True)
            .index_on("tag", SortedMultiIndex, required=True),
        validator=instance_of(Table),
    )
    
    def __init__(self, tags: typing.Iterable[TagLike] = ()):
        self.__attrs_init__()
        
        if isinstance(tags, str):
            raise TypeError(f"The Tags constructor expects a collection of tags. For parsing a string, use Tags.parse({tags!r}) instead.")
        
        for tag in tags:
            self._tags.add(Tag.cast(tag))
    
    @classmethod
    def cast(cls, tags: TagsLike, *, clone: bool = False) -> Tags:
        if isinstance(tags, cls):
            if clone:
                return tags.clone()
            return tags
        if isinstance(tags, str):
            if re.search(r"::|{|}", tags):
                return cls.parse_hierarchical(tags)
            return cls.parse_plain(tags)
        if isinstance(tags, dict):
            return cls.from_hierarchical_dict(tags)
        if isinstance(tags, Tag):
            return cls([tags])
        if isinstance(tags, tuple):
            raise TypeError(
                "Casting a tuple to Tags is ambiguous: it could mean a path for a single tag, or multiple different tags. "
                "If you meant the former, consider either wrapping the tuple in a list, or invoking the Tag constructor directly. "
                "If you meant the latter, consider casting the tuple to a different iterable, for example list."
            )
        return cls(tags)
    
    @classmethod
    def parse_plain(cls, text: str, *, sep: str = ",") -> Tags:
        return cls(set(filter(None, map(str.strip, text.split(sep)))))
    
    def to_plain(
        self,
        *,
        trailing_comma: bool = True,
        sort_key: typing.Callable[[Tag], typing.Any] | None = None,
        sort_chunks: typing.Callable[[Tags], typing.Iterable[TagsLike]] | None = None,
    ) -> str:
        suffix: str = "," if trailing_comma and self else ""
        
        if sort_chunks is not None:
            return ", ".join(
                Tags.cast(chunk).to_plain(trailing_comma=False, sort_key=sort_key)
                for chunk in sort_chunks(self)
            ) + suffix
        
        tags: typing.Iterable[Tag] = self if sort_key is None else sorted(self, key=sort_key)
        
        return ", ".join(map(str, tags)) + suffix
    
    @classmethod
    def parse_hierarchical(cls, text: str) -> Tags:
        return cls.from_hierarchical_dict(
            parse_hierarchical_dict(text),
        )
    
    def to_hierarchical_str(
        self,
        *,
        indent: int | None = None,
        trailing_comma: bool = True,
        orphans: typing.Literal["allow", "warn", "raise"] = "warn",
        tag_format_hook: TagFormatHook | None = None,
    ) -> str:
        return format_hierarchical_dict(
            self.to_hierarchical_dict(orphans=orphans),
            indent=indent,
            trailing_comma=trailing_comma,
            tag_format_hook=tag_format_hook,
        )
    
    @classmethod
    def from_hierarchical_dict(cls, tags: HierarchicalTagsDict) -> Tags:
        def _all_paths(prefix: tuple[str, ...], node: HierarchicalTagsDict) -> typing.Generator[tuple[str, ...], None, None]:
            for key, value in node.items():
                if not isinstance(value, dict):
                    raise TypeError(f"Expected a HierarchicalTagsDict, but got an element of type {type(value)}")
                
                new_prefix = prefix + (key,)
                yield new_prefix
                yield from _all_paths(new_prefix, value)
        
        return cls(_all_paths((), tags))
    
    def to_hierarchical_dict(
        self,
        *,
        orphans: typing.Literal["allow", "warn", "raise"] = "warn",
    ) -> HierarchicalTagsDict:
        if orphans != "allow":
            for tag in list(self):
                if tag.is_flat() or self.has(tag.parent_path):
                    continue
                if orphans == "raise":
                    raise ValueError(f"Tag {tag!r} is orphaned in {self!r} ({tag.parent_path} is missing)")
                if orphans == "warn":
                    logger.warning(
                        f"Tag {tag!r} is orphaned in {self!r}. Adding {tag.parent_path} to compensate. "
                        f"If you'd like to disable this warning, use orphans=\"allow\" or orphans=\"raise\"."
                    )
        
        result: HierarchicalTagsDict = {}
        
        for tag in self:
            current = result
            for path in tag.path:
                current = current.setdefault(path, {})
        
        return result
    
    def inspect_sources(self) -> str:
        """
        Builds a human-readable summary of the tags grouped by their origin,
        with the confidence attached to each tag.
        """
        
        by_origin: dict[str | None, list[Tag]] = {}
        for tag in self:
            by_origin.setdefault(tag_origin.of(tag, None), []).append(tag)
        
        return "\n".join(
            f"{origin or 'unknown'}:\n" + "\n".join(
                f"    {tag.to_hierarchical_str()}@{round(tag_confidence.of(tag), 2)}"
                for tag in tags
            )
            for origin, tags in sorted(by_origin.items(), key=lambda item: item[0] or "")
        )
    
    def __str__(self) -> str:
        return self.to_hierarchical_str()
    
    def __repr__(self) -> str:
        return f"Tags.cast({self.to_hierarchical_str(trailing_comma=False, orphans='allow')!r})"
    
    def __len__(self) -> int:
        return len(self._tags)
    
    def __contains__(self, tag: TagLike) -> bool:
        return self.has(tag)
    
    def __iter__(self) -> typing.Iterator[Tag]:
        return iter(self._tags)
    
    def clone(self) -> Tags:
        return Tags(self)
    
    def pipe[T](self, func: typing.Callable[[Tags], T]) -> T:
        return func(self)
    
    @contextlib.contextmanager
    def temporary_changes(self) -> typing.Generator[typing.Self, None, None]:
        backup = self.clone()
        try:
            yield self
        finally:
            self._tags = backup._tags
    
    def diff(self, old: TagsLike, *, flatten: bool = False) -> TagsDiff:
        from sd_toolkit.diff import TagsDiff
        
        return TagsDiff(old, self, flatten=flatten)
    
    def find(self, tag: TagLike, *, match: TagMatch = "path") -> list[Tag]:
        tag = Tag.cast(tag)
        
        if match == "path":
            found = self._tags.by.path.get(tag.path, None)
            if found is None:
                return []
            return [found]
        
        assert match == "tag"
        return list(self._tags.by.tag[tag.tag])
    
    def find_only_or[Default](self, tag: TagLike, default: Default, *, match: TagMatch = "path") -> Tag | Default:
        tags = self.find(tag, match=match)
        if len(tags) == 1:
            return tags[0]
        if len(tags) == 0:
            return default
        raise ValueError(f"Found ambiguous match for {tag!r} in {self!r}: {tags!r}")
    
    def find_only(self, tag: TagLike, *, match: TagMatch = "path") -> Tag:
        result = self.find_only_or(tag, None, match=match)
        if result is None:
            raise ValueError(f"Tag {tag!r} not found in {self!r}")
        return result
    
    def count(self, tag: TagLike, *, match: TagMatch = "path") -> int:
        return len(self.find(tag, match=match))
    
    def has(self, tag: TagLike, *, match: TagMatch = "path") -> bool:
        return bool(self.count(tag, match=match))
    
    def has_any(self, tags: TagsLike, *, match: TagMatch = "path") -> bool:
        tags = Tags.cast(tags)
        return any(self.has(tag, match=match) for tag in tags)
    
    def has_none(self, tags: TagsLike, *, match: TagMatch = "path") -> bool:
        return not self.has_any(tags, match=match)
    
    def has_all(self, tags: TagsLike, *, match: TagMatch = "path") -> bool:
        tags = Tags.cast(tags)
        return all(self.has(tag, match=match) for tag in tags)
    
    def same_paths(self, other: TagsLike) -> bool:
        """
        Like `==`, but ignores the tags' metadata.
        """
        
        other = Tags.cast(other)
        return len(self) == len(other) and self.has_all(other)
    
    def find_pred(self, func: typing.Callable[[Tag], bool]) -> list[Tag]:
        return [tag for tag in self if func(tag)]
    
    def find_only_pred_or[Default](self, func: typing.Callable[[Tag], bool], default: Default) -> Tag | Default:
        tags = self.find_pred(func)
        if len(tags) == 1:
            return tags[0]
        if len(tags) == 0:
            return default
        raise ValueError(f"Found ambiguous matching tags in {self!r}: {tags!r}")
    
    def find_only_pred(self, func: typing.Callable[[Tag], bool]) -> Tag:
        result = self.find_only_pred_or(func, None)
        if result is None:
            raise ValueError(f"No matching tags in {self!r}")
        return result
    
    def count_pred(self, func: typing.Callable[[Tag], bool]) -> int:
        return sum(func(tag) for tag in self)
    
    def any_pred(self, func: typing.Callable[[Tag], bool]) -> bool:
        return any(func(tag) for tag in self)
    
    def none_pred(self, func: typing.Callable[[Tag], bool]) -> bool:
        return not self.any_pred(func)
    
    def all_pred(self, func: typing.Callable[[Tag], bool]) -> bool:
        return all(func(tag) for tag in self)
    
    def add_strict(self, tags: TagsLike, *, match: TagMatch = "path") -> typing.Self:
        tags = Tags.cast(tags)
        
        if self.has_any(tags, match=match):
            raise ValueError(f"One of {tags!r} is already present in {self!r}") from None
        
        self._tags.extend(tags)
        
        return self
    
    def add(self, tags: TagsLike, *, match: TagMatch = "path") -> typing.Self:
        tags = Tags.cast(tags)
        
        for tag in tags:
            if not self.has(tag, match=match):
                self._tags.add(tag)
        
        return self
    
    # TODO: Here and elsewhere, maybe add some handling for subtags simultaneously with the owner tag?
    def remove_strict(self, tags: TagsLike, *, match: TagMatch = "path") -> typing.Self:
        tags = Tags.cast(tags)
        
        if not self.has_all(tags, match=match):
            raise ValueError(f"One of {tags!r} is not present in {self!r}") from None
        
        for tag in tags:
            for existing_tag in self.find(tag, match=match):
                self._tags.remove(existing_tag)
        
        return self
    
    def remove(self, tags: TagsLike, *, match: TagMatch = "path") -> typing.Self:
        tags = Tags.cast(tags)
        
        for tag in tags:
            for existing_tag in self.find(tag, match=match):
                self._tags.remove(existing_tag)
        
        return self
    
    def clear(self) -> typing.Self:
        self._tags.clear()
        return self
    
    def replace(
        self,
        old: TagsLike,
        new: TagsLike,
        *,
        match: TagMatch = "path",
        partial: bool = False,
    ) -> typing.Self:
        old = Tags.cast(old)
        new = Tags.cast(new)
        
        present: bool
        if partial:
            present = self.has_any(old, match=match)
        else:
            present = self.has_all(old, match=match)
        
        if present:
            self.remove(old, match=match)
            self.add(new, match="path")
        
        return self
    
    def move(
        self,
        from_: TagLike,
        to: TagLike,
        *,
        match: TagMatch = "path",
        parent_only: bool = False,
        with_children: bool = True,
    ) -> typing.Self:
        from_ = self.find_only(from_, match=match)
        to_path = Tag.cast(to).path
        
        if not with_children:
            return self.replace(from_, from_.moved(to_path, parent_only=parent_only))
        
        from_path = from_.path
        if parent_only:
            to_path = to_path + (from_.tag,)
        
        def _move(tag: Tag) -> Tag:
            if tag.is_child_of(from_path):
                return tag.moved(to_path + tag.path[len(from_path):])
            return tag
        
        return self.map(_move)
    
    def move_all(
        self,
        to: TagLike,
        *,
        force: bool = False,
    ) -> typing.Self:
        to_path = Tag.cast(to).path
        
        return self.map(lambda tag: tag if not force and tag.is_child_of(to_path) else tag.moved(to_path + tag.path))
    
    def rename(
        self,
        from_: TagLike,
        to: str,
        *,
        match: TagMatch = "path",
        with_children: bool = True,
    ) -> typing.Self:
        from_ = Tag.cast(from_)
        return self.move(from_, from_.renamed(to), match=match, with_children=with_children)
    
    def flatten(
        self,
        pred: typing.Callable[[Tag], bool] = lambda tag: True,
    ) -> typing.Self:
        return self.map(lambda tag: tag.moved((), parent_only=True) if pred(tag) else tag)
    
    def apply_metadata(
        self,
        *updates: MetadataUpdate,
        pred: typing.Callable[[Tag], bool] = lambda tag: True,
    ) -> typing.Self:
        return self.map(lambda tag: tag.with_metadata(*updates) if pred(tag) else tag)
    
    def clear_metadata(
        self,
        pred: typing.Callable[[Tag], bool] = lambda tag: True,
    ) -> typing.Self:
        return self.apply_metadata(Metadata.clear, pred=pred)
    
    def mark_trigger(
        self,
        pred: typing.Callable[[Tag], bool] = lambda tag: True,
        clear_rest: bool = False,
    ) -> typing.Self:
        self.apply_metadata(tag_is_trigger.set(True), pred=pred)
        if clear_rest:
            self.apply_metadata(tag_is_trigger.unset(), pred=pred)
        return self
    
    def filter(self, func: typing.Callable[[Tag], bool]) -> typing.Self:
        new: list[Tag] = []
        
        for tag in self:
            if func(tag):
                new.append(tag)
        
        self._tags.clear()
        self._tags.extend(new)
        
        return self
    
    def filter_str(self, func: typing.Callable[[str], bool], *, affect_path: bool = False) -> typing.Self:
        if affect_path:
            return self.filter(lambda tag: any(func(part) for part in tag.path))
        return self.filter(lambda tag: func(tag.tag))
    
    def map(self, func: typing.Callable[[Tag], TagLike]) -> typing.Self:
        old: list[Tag] = list(self)
        self._tags.clear()
        
        for tag in old:
            self.add(Tag.cast(func(tag)))
        
        return self
    
    def map_str(self, func: typing.Callable[[str], str], *, affect_path: bool = False) -> typing.Self:
        if affect_path:
            return self.map(lambda tag: tag.moved(tuple(func(part) for part in tag.path)))
        return self.map(lambda tag: tag.renamed(func(tag.tag)))
    
    def flatmap(self, func: typing.Callable[[Tag], TagsLike]) -> typing.Self:
        new = Tags()
        
        for tag in self:
            new.add(func(tag))
        
        self._tags = new._tags
        
        return self
    
    def flatmap_str(self, func: typing.Callable[[str], str | typing.Iterable[str]]) -> typing.Self:
        return self.flatmap(lambda tag: (tag.renamed(new_tag.tag) for new_tag in Tags.cast(func(tag.tag))))
    
    # TODO: Update stuff to use view? Or don't, I guess evaluating the condition inline might be more efficient
    def view(self, pred: typing.Callable[[Tag], bool]) -> TagsView:
        return TagsView(
            base=self,
            initial=self.clone().filter(pred),
        )
    
    def promote_hierarchy(self, template: TagsLike) -> typing.Self:
        """
        Elevates flat tags to positions in the hierarchy corresponding to the template.
        Doesn't add new tags, except for duplicating a flat tag with multiple matching positions in the hierarchy.
        In particular, doesn't promote subtags if the parent tag is absent.
        
        :param template: The template hierarchy to promote to.
        :returns: The same Tags object, modified in-place.
        
        Examples
        ---
        
        >>> tags = Tags.cast("1, 2, 3, 4, 5")
        >>> tags.promote_hierarchy("1 { 2, 3, foo }, 5 { 1, 4, bar }, baz")
        Tags.cast('1 { 2, 3 }, 5 { 1, 4 }')
        
        >>> tags = Tags.cast("2, 3")
        >>> tags.promote_hierarchy("1 { 2, 3 }")
        Tags.cast('2, 3')
        
        >>> tags = Tags.cast("2, 3, 4")
        >>> tags.promote_hierarchy("1 { 2, 3 }, 4 { 2, 3 }")
        Tags.cast('4 { 2, 3 }')
        """
        
        template = Tags.cast(template)
        
        def _promote_tag(tag: Tag) -> TagsLike:
            if not tag.is_flat():
                return tag
            
            return [
                tag.moved(prototype.path)
                for prototype in template.find(tag, match="tag")
                if prototype.is_flat() or (
                    self.has(prototype.parent_path) or
                    self.has((prototype.path[-2],))
                ) 
            ] or tag
        
        self.flatmap(_promote_tag)
        
        return self
    
    def discard_flat_doubles(self) -> typing.Self:
        self.view(lambda tag: tag.is_flat()).filter(lambda tag: self.count(tag, match="tag") == 1).apply()
        
        return self
    
    def discard_implications(self, database: DanbooruTagDatabase | None = None) -> typing.Self:
        """
        Removes the tags implied by other tags (e.g. `panties` when there's `striped_panties`), whatever their style.
        
        :param database: Defaults to `Config.get().danbooru_tag_database`.
        """
        
        if database is None:
            database = self._default_tag_database()
        
        implied: set[str] = set()
        for tag in self:
            implied.update(database.implied(tag.tag))
        
        return self.filter(lambda tag: database.canonical(tag.tag) not in implied)
    
    _BAD_TAGS_RE: typing.ClassVar[typing.Final[re.Pattern]] = re.compile(
        r"""
        tagme |
        commentary |
        .*_commentary |
        .*_request |
        check_.* |
        .*_mismatch |
        commission |
        .*_commission |
        translated |
        bad_id |
        bad_.*_id |
        bad_link |
        bad_source |
        .*_sample
        """,
        re.VERBOSE,
    )
    _MULTI_SPACE_RE: typing.ClassVar[typing.Final[re.Pattern]] = re.compile(r"\s+")
    _ESCAPE_TRANSLATION_TABLE: typing.ClassVar[typing.Final[dict[int, str]]] = str.maketrans({
        "(": "\\(",
        ")": "\\)",
        "[": "\\[",
        "]": "\\]",
    })
    
    @staticmethod
    def _make_origin_matcher(
        match_origin: str | re.Pattern | typing.Callable[[Tag], bool],
    ) -> typing.Callable[[Tag], bool]:
        if isinstance(match_origin, str):
            match_origin = re.compile(match_origin)
        
        if isinstance(match_origin, re.Pattern):
            return lambda tag: bool(match_origin.fullmatch(tag_origin.of(tag)))
        
        return match_origin
    
    def convert_booru_to_ai(
        self,
        *,
        match_origin: str | re.Pattern | typing.Callable[[Tag], bool] | bool = False,
        remove_bad_tags: bool = True,
        remove_underscores: bool = True,
        normalize_space: bool = True,
        escape_weighted_captions: bool = False,
    ) -> typing.Self:
        if match_origin is not False:
            if match_origin is True:
                match_origin = r".*booru"
            
            with self.view(self._make_origin_matcher(match_origin)) as view:
                view.convert_booru_to_ai(
                    match_origin=False,
                    remove_bad_tags=remove_bad_tags,
                    remove_underscores=remove_underscores,
                    normalize_space=normalize_space,
                    escape_weighted_captions=escape_weighted_captions,
                )
            
            return self
        
        if remove_bad_tags:
            self.filter_str(lambda x: not self._BAD_TAGS_RE.fullmatch(x))
        
        if remove_underscores:
            self.map_str(lambda x: x.replace("_", " "), affect_path=True)
        
        if normalize_space:
            self.map_str(lambda x, regex=self._MULTI_SPACE_RE: regex.sub(" ", x), affect_path=True)
        
        if escape_weighted_captions:
            self.map_str(lambda x, trtab=self._ESCAPE_TRANSLATION_TABLE: x.encode("unicode_escape").decode().translate(trtab), affect_path=True)
        
        return self
    
    def convert_pixiv_to_booru(
        self,
        lookup: TagLookup | DanbooruTagDatabase | None = None,
        *,
        match_origin: str | re.Pattern | typing.Callable[[Tag], bool] | bool = False,
        missing: typing.Literal["keep", "drop"] = "keep",
        set_category: bool = True,
        new_origin: str | None = "pixiv_translate",
    ) -> typing.Self:
        """
        Translates pixiv tags to their danbooru equivalents.
        
        The actual resolution is delegated to a `TagLookup`. By default, the
        lookup is taken from the user configuration (`Config.danbooru_tag_database.pixiv_lookup`).
        
        :param lookup: The tag lookup to use (for a database, its `DanbooruTagDatabase.pixiv_lookup`). Defaults to
            `Config.get().danbooru_tag_database.pixiv_lookup`.
        :param match_origin: If not `False`, only convert tags whose origin matches
            this pattern/predicate. `True` is shorthand for `r"pixiv"`.
        :param missing: What to do with tags that the lookup doesn't know about:
            `"keep"` leaves them untranslated, `"drop"` removes them.
        :param set_category: Whether to populate `tag_category` metadata from the
            lookup result, if the lookup provides it and the tag doesn't have a
            category yet.
        :param new_origin: The origin to assign to converted tags. Pass `None` to
            clear the origin (which then reads as `"unknown"`).
        """
        
        if lookup is None:
            from sd_toolkit.config import Config
            lookup = Config.get().danbooru_tag_database.pixiv_lookup
        elif not callable(lookup):
            # Note: A `DanbooruTagDatabase` (not imported at runtime, to avoid the import cycle)
            lookup = lookup.pixiv_lookup
        
        if match_origin is not False:
            if match_origin is True:
                match_origin = r"pixiv"
            
            with self.view(self._make_origin_matcher(match_origin)) as view:
                view.convert_pixiv_to_booru(
                    lookup,
                    match_origin=False,
                    missing=missing,
                    set_category=set_category,
                    new_origin=new_origin,
                )
            
            return self
        
        def _convert(tag: Tag) -> TagsLike:
            result = lookup(tag.tag)
            
            if result is None:
                return tag if missing == "keep" else []
            
            result_tags = Tags.cast(result)
            if not result_tags:
                return tag if missing == "keep" else []
            
            converted_tags: list[Tag] = []
            
            for result_tag in result_tags:
                metadata_updates: list[MetadataUpdate] = [
                    tag_origin.unset() if new_origin is None else tag_origin.set(new_origin),
                ]
                
                result_category = tag_category.of(result_tag)
                if set_category and tag_category.of(tag) == "unknown" and result_category != "unknown":
                    metadata_updates.append(tag_category.set(result_category))
                
                converted_tags.append(
                    tag.moved(tag.parent_path + result_tag.path).with_metadata(*metadata_updates)
                )
            
            return converted_tags
        
        self.flatmap(_convert)
        
        return self
    
    def convert_ai_to_booru(
        self,
        *,
        match_origin: str | re.Pattern | typing.Callable[[Tag], bool] | bool = False,
    ) -> typing.Self:
        """
        Converts AI-generated tags to booru style: replaces spaces with
        underscores and unescapes parentheses and brackets.
        
        :param match_origin: If not `False`, only convert tags whose origin matches
            this pattern/predicate. `True` is shorthand for `r"unknown"`.
        """
        
        if match_origin is not False:
            if match_origin is True:
                match_origin = r"unknown"
            
            with self.view(self._make_origin_matcher(match_origin)) as view:
                view.convert_ai_to_booru(match_origin=False)
            
            return self
        
        # TODO: Something else?
        self.map_str(
            lambda tag: tag
                .replace(" ", "_")
                .replace("\\(", "(")
                .replace("\\)", ")")
                .replace("\\[", "[")
                .replace("\\]", "]"),
            affect_path=True,
        )
        
        return self
    
    @staticmethod
    def _default_tag_database() -> DanbooruTagDatabase:
        from sd_toolkit.config import Config
        
        return Config.get().danbooru_tag_database
    
    def infer_categories(self, database: DanbooruTagDatabase | None = None, *, overwrite: bool = False) -> typing.Self:
        """
        Sets the `tag_category` of the tags from the danbooru database.
        
        :param database: Defaults to `Config.get().danbooru_tag_database`.
        :param overwrite: Whether to also replace the categories the tags already have (if the database knows better
            than `"unknown"`).
        """
        
        if database is None:
            database = self._default_tag_database()
        
        def _infer(tag: Tag) -> Tag:
            if not overwrite and tag_category.of(tag) != "unknown":
                return tag
            category = database.category(tag.tag)
            return tag.with_metadata(tag_category.set(category)) if category != "unknown" else tag
        
        return self.map(_infer)
    
    def add_series(
        self,
        database: DanbooruTagDatabase | None = None,
        *,
        new_origin: str | None = "series_inference",
    ) -> typing.Self:
        """
        Adds the series (copyright tags) of the characters, if they aren't there yet. The characters are recognized by
        their `tag_category`, or else by the database. The new tags are in the same style as the character's (see
        `tag_database.styled_like`), next to it in the hierarchy.
        
        :param database: Defaults to `Config.get().danbooru_tag_database`.
        :param new_origin: The origin of the new tags. `None` leaves it unset.
        """
        
        from sd_toolkit.tag_database import styled_like
        
        if database is None:
            database = self._default_tag_database()
        
        present = {database.canonical(tag.tag) for tag in self}
        new: list[Tag] = []
        for tag in self:
            category = tag_category.of(tag)
            if category == "unknown":
                category = database.category(tag.tag)
            if category != "character":
                continue
            
            for series in database.series_of(tag.tag):
                if series in present:
                    continue
                present.add(series)
                new.append(Tag(tag.parent_path + (styled_like(series, tag.tag),)).with_metadata(
                    tag_category.set("copyright"),
                    tag_origin.unset() if new_origin is None else tag_origin.set(new_origin),
                ))
        
        return self.add(new)
    
    def resolve_aliases(self, database: DanbooruTagDatabase | None = None) -> typing.Self:
        """
        Renames the tags that are aliases of other tags (e.g. `cat_ear` -> `cat_ears`), keeping their style.
        
        :param database: Defaults to `Config.get().danbooru_tag_database`.
        """
        
        from sd_toolkit.tag_database import normalize_tag_name, styled_like
        
        if database is None:
            database = self._default_tag_database()
        
        def _resolve(tag: Tag) -> Tag:
            canonical = database.canonical(tag.tag)
            if canonical == normalize_tag_name(tag.tag):
                return tag
            return tag.renamed(styled_like(canonical, tag.tag))
        
        return self.map(_resolve)
    
    
    def prefix_artist_tags(self) -> typing.Self:
        return self.map(lambda tag: tag.renamed(f"@{tag.tag}") if tag_category.of(tag) == "artist" else tag)


@attrs.define(init=False, kw_only=True)
class TagsView(Tags):
    """
    A view into a subset of tags. Allows expressing changes as if no tags existed outside of the subset.
    
    To apply changes made to a `TagsView`, either call `apply` or use the view in a `with` block.
    In the latter case, `apply` will be called automatically upon exiting the block unless an exception occurred.
    
    To create a `TagsView`, use the `Tags.view` method.
    
    .. Note::
        Regarding the internal structure:
        - `_base` is a reference to the `Tags` object to which this is a view.
          It is expected to remain unchanged throughout the lifetime of the `TagsView`.
        - `_initial` is the initial state of the view.
          It is expected to remain unchanged throughout the lifetime of the `TagsView`.
        - The superclass is the current state of the view, with all the changes applied.
          It starts as a copy of `_initial`, and is what is ultimately applied to `_base`.
    """
    
    _base: Tags = attrs.field(validator=instance_of(Tags))
    _initial: Tags = attrs.field(validator=instance_of(Tags))
    
    def __init__(self, *, base: Tags, initial: Tags):
        # Skips the base constructor, unfortunately, but that's the best I could think of
        self.__attrs_init__(
            tags=initial.clone()._tags,
            base=base,
            initial=initial,
        )
    
    def apply(self) -> Tags:
        self._base.remove_strict(self._initial)
        self._base.add(self)
        return self._base
    
    def __enter__(self) -> typing.Self:
        return self
    
    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc is None:
            self.apply()
    
    @classmethod
    @typing.override
    def cast(cls, *args, **kwargs) -> typing.Never:
        raise NotImplementedError(f"Do not create {cls.__name__} instances directly. Use Tags.view() instead.")
    
    @classmethod
    @typing.override
    def parse_plain(cls, *args, **kwargs) -> typing.Never:
        raise NotImplementedError(f"Do not create {cls.__name__} instances directly. Use Tags.view() instead.")
    
    @classmethod
    @typing.override
    def parse_hierarchical(cls, *args, **kwargs) -> typing.Never:
        raise NotImplementedError(f"Do not create {cls.__name__} instances directly. Use Tags.view() instead.")
    
    @classmethod
    @typing.override
    def from_hierarchical_dict(cls, *args, **kwargs) -> typing.Never:
        raise NotImplementedError(f"Do not create {cls.__name__} instances directly. Use Tags.view() instead.")


@CBOR_CONVERTER.register_unstructure_hook
def _unstructure_Tags(data: Tags) -> list[typing.Any]:
    unstructure_tag = CBOR_CONVERTER.get_unstructure_hook(Tag)
    return [unstructure_tag(tag) for tag in data]


@CBOR_CONVERTER.register_structure_hook
def _structure_Tags(data: list[typing.Any], cls: typing.Type[Tags]) -> Tags:
    structure_tag = CBOR_CONVERTER.get_structure_hook(Tag)
    return cls([structure_tag(tag, Tag) for tag in data])


__all__ = [
    "TagLike",
    "Tag",
    "TagCategory",
    "tag_category",
    "tag_is_trigger",
    "tag_origin",
    "tag_confidence",
    "TagsLike",
    "TagMatch",
    "Tags",
    "TagsView",
]

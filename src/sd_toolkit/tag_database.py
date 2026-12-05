"""
Knowledge about danbooru tags (categories, aliases, implications, the series of characters, the wiki...), from a
local file in a format of its own. See `DanbooruTagDatabase`.
"""

import typing
import pathlib
import re
import functools

import numpy as np
if typing.TYPE_CHECKING:
    import pandas as pd
from attrs import define, field
from loguru import logger

from sd_toolkit.tags import Tag, Tags, TagCategory, tag_category
from sd_toolkit.tag_lookup import TagLookup


CATEGORIES: typing.Final[tuple[TagCategory, ...]] = ("general", "artist", "copyright", "character", "meta")


def normalize_tag_name(name: str) -> str:
    """
    The danbooru form of a tag name: lowercase, with underscores instead of spaces and without the escapes of
    the AI-style tags (e.g. `"Saber \\(Fate\\)"` -> `"saber_(fate)"`).
    """
    
    name = name.strip().replace("\\(", "(").replace("\\)", ")").replace("\\[", "[").replace("\\]", "]")
    return re.sub(r"\s+", "_", name).casefold()


def styled_like(name: str, template: str) -> str:
    """
    Converts a danbooru tag name to the style of `template`: with spaces instead of underscores if `template`
    uses spaces (AI-style tags), as is otherwise.
    """
    
    if " " in template and "_" not in template:
        return name.replace("_", " ")
    return name


_DTEXT_RULES: typing.Final[list[tuple[re.Pattern, str | typing.Callable[[re.Match], str]]]] = [
    (re.compile(r"\r\n?"), "\n"),
    # Embedded posts and assets (on lines of their own, usually as examples)
    (re.compile(r"^[*#]*\s*!(?:post|asset) #\d+.*$", re.MULTILINE), ""),
    # `[[tag|label]]`, `[[tag|]]` (the tag without its qualifier) and `[[tag]]`
    (re.compile(r"\[\[([^\]|]*)\|([^\]]*)\]\]"), lambda m: m[2] or re.sub(r"\s*\([^)]*\)$", "", m[1])),
    (re.compile(r"\[\[([^\]]*)\]\]"), r"\1"),
    # Tag searches
    (re.compile(r"\{\{([^}]*)\}\}"), r"\1"),
    # `"label":url` and `"label":[url]`
    (re.compile(r"\"([^\"\n]+)\":\s?\[[^\]\s]*\]"), r"\1"),
    (re.compile(r"\"([^\"\n]+)\":\s?(?:https?://|/|#)\S*"), r"\1"),
    (re.compile(r"<?https?://\S+>?"), ""),
    # Formatting tags, also in HTML (keeping their contents)
    (re.compile(r"[\[<]/?(?:b|i|u|s|tn|spoilers?|quote|code|nodtext|expand|br|table|thead|tbody|tr|th|td)(?:=[^\]>]*)?[\]>]", re.IGNORECASE), ""),
    # Footnote-like references (usually what's left of links)
    (re.compile(r"(?:\s*\[\d+\])+"), ""),
    # List items
    (re.compile(r"^\*+\s*", re.MULTILINE), "- "),
    (re.compile(r"[ \t]+$", re.MULTILINE), ""),
    (re.compile(r"\n{3,}"), "\n\n"),
]
_DTEXT_HEADING_RE: typing.Final[re.Pattern] = re.compile(r"^h[1-6](?:#[\w-]+)?\.\s*(.*)$", re.MULTILINE)


def dtext_to_text(text: str, *, headings: bool = True) -> str:
    """
    Converts danbooru's markup (DText) to plain text: links become their labels, embedded posts and formatting
    are removed.
    
    :param headings: Whether to keep the headings (without their markup), or to drop them.
    """
    
    for pattern, replacement in _DTEXT_RULES:
        text = pattern.sub(replacement, text)
    text = _DTEXT_HEADING_RE.sub(r"\1" if headings else "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()




def dtext_introduction(text: str) -> str:
    """
    The part of a wiki page before its first heading (which is usually where the examples, lists of related tags and
    so on start), still in DText.
    """
    
    heading = _DTEXT_HEADING_RE.search(text)
    return text[:heading.start()] if heading is not None else text


type CharacterKind = typing.Literal["character", "generic_character", "skin", "companion", "alias"]


@define(frozen=True)
class DanbooruTagInfo:
    """
    Everything the database knows about a tag (see `DanbooruTagDatabase` for the meaning of the fields).
    """
    
    name: str
    category: TagCategory
    post_count: int
    deprecated: bool
    aliases: tuple[str, ...]
    implies: tuple[str, ...]
    other_names: tuple[str, ...]
    series: tuple[str, ...]
    wiki: str | None
    character_kind: CharacterKind | None = None
    parent: str | None = None
    typical_tags: tuple[str, ...] = ()
    appearance: str | None = None
    
    @property
    def wiki_text(self) -> str | None:
        """
        The wiki page in plain text.
        """
        
        return dtext_to_text(self.wiki) if self.wiki is not None else None
    
    @property
    def wiki_summary(self) -> str | None:
        """
        The introduction of the wiki page in plain text (see `dtext_introduction`).
        """
        
        return dtext_to_text(dtext_introduction(self.wiki)) if self.wiki is not None else None


_LIST_COLUMNS: typing.Final[tuple[str, ...]] = ("aliases", "implies", "other_names", "series", "typical_tags")
_TEXT_COLUMNS: typing.Final[tuple[str, ...]] = ("wiki", "character_kind", "parent", "appearance")


@define(eq=False)
class DanbooruTagDatabase:
    """
    Knowledge about danbooru tags, from a single parquet file (loaded when first needed) with one row per tag and the
    following columns:
    
    - `name` (str, required): The tag, in the danbooru form (see `normalize_tag_name`). Unique.
    - `category` (str, required): One of `CATEGORIES`.
    - `post_count` (int): The number of posts with the tag. The tags with no posts (or deprecated) aren't used to
      translate tags (see `pixiv_lookup`), since they're usually obsolete. Defaults to 1.
    - `deprecated` (bool): Whether the tag shouldn't be used anymore. Defaults to `False`.
    - `aliases` (list of str): The names that are aliases of this tag (e.g. `cat_ear` for `cat_ears`).
    - `implies` (list of str): The tags directly implied by this one (e.g. `panties` for `striped_panties`).
    - `other_names` (list of str): Other names of the tag, as used e.g. on pixiv (`猫耳`), and in any form (not
      normalized). Several tags may share a name.
    - `series` (list of str): For characters, the copyright tags of their series.
    - `wiki` (str or null): The wiki page, in danbooru's markup (DText).
    - `character_kind` (str or null): For characters, one of `CharacterKind`: a `"character"` proper, a
      `"generic_character"` (e.g. a player character with variants), a `"skin"` (an outfit or form of the character
      `parent`), a `"companion"` (of `parent`) or an `"alias"` (another tag for `parent`).
    - `parent` (str or null): See `character_kind`.
    - `typical_tags` (list of str): For characters, the tags that usually come with them (their usual looks, series
      and so on). May include tags that aren't on danbooru, like `girl`.
    - `appearance` (str or null): For characters, a description of what they look like in plain text.
    
    The optional columns can be missing. The tag names may be given to the methods in any style (e.g.
    `"hatsune_miku"` or `"Hatsune Miku"`, see `normalize_tag_name`), while the results are in the danbooru form. The
    `Tags` methods that use the database (e.g. `Tags.infer_categories`, `Tags.add_series`) keep the style of the tags
    instead.
    
    Usually configured as `Config.danbooru_tag_database`.
    """
    
    path: pathlib.Path | None = field(default=None, converter=lambda value: None if value is None else pathlib.Path(value))
    """
    The file to load. `None` for a database built with `from_dataframe`.
    """
    _data: pd.DataFrame | None = field(default=None, alias="_data", repr=False)
    
    @classmethod
    def from_dataframe(cls, data: pd.DataFrame) -> typing.Self:
        """
        A database of the rows of `data` (see the class documentation for the columns).
        """
        
        return cls(None, _data=cls._validate(data))
    
    def to_parquet(self, path: pathlib.Path | str) -> None:
        self.data.to_parquet(path, index=False)
    
    @staticmethod
    def _validate(data: pd.DataFrame) -> pd.DataFrame:
        missing = {"name", "category"} - set(data.columns)
        if missing:
            raise ValueError(f"The tag database is missing the columns {sorted(missing)}")
        data = data.copy()
        if not data["name"].is_unique:
            raise ValueError(f"Duplicate tag names, e.g. {data["name"][data["name"].duplicated()].iloc[0]!r}")
        unknown = set(data["category"].unique()) - set(CATEGORIES)
        if unknown:
            raise ValueError(f"Unknown categories {sorted(unknown)} (expected one of {CATEGORIES})")
        if "post_count" not in data.columns:
            data["post_count"] = 1
        if "deprecated" not in data.columns:
            data["deprecated"] = False
        for column in _LIST_COLUMNS:
            if column not in data.columns:
                data[column] = [()] * len(data)
        for column in _TEXT_COLUMNS:
            if column not in data.columns:
                data[column] = None
        return data.reset_index(drop=True)
    
    @property
    def data(self) -> pd.DataFrame:
        """
        The whole table (see the class documentation). Don't modify it.
        """
        
        if self._data is None:
            if self.path is None:
                raise ValueError("The database has neither a path nor data")
            logger.debug(f"Loading the danbooru tag database from {self.path}")
            import pandas as pd
            self._data = self._validate(pd.read_parquet(self.path))
        return self._data
    
    @functools.cached_property
    def _rows(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.data["name"])}
    
    @functools.cached_property
    def _post_counts(self) -> np.ndarray:
        return self.data["post_count"].to_numpy()
    
    @functools.cached_property
    def _usable(self) -> np.ndarray:
        return (self._post_counts > 0) & ~self.data["deprecated"].to_numpy(dtype=bool)
    
    @functools.cached_property
    def _aliases(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for name, aliases in zip(self.data["name"], self.data["aliases"]):
            for alias in aliases if aliases is not None else ():
                result[alias] = name
        return result
    
    @functools.cached_property
    def _implications(self) -> dict[str, tuple[str, ...]]:
        return {
            name: tuple(implies)
            for name, implies in zip(self.data["name"], self.data["implies"])
            if implies is not None and len(implies)
        }
    
    @functools.cached_property
    def _implied_cache(self) -> dict[str, frozenset[str]]:
        return {}
    
    def _row(self, tag: str) -> int | None:
        """
        The row of the tag, or of the tag it's an alias of.
        """
        
        name = normalize_tag_name(tag)
        row = self._rows.get(name)
        if row is None and (target := self._aliases.get(name)) is not None:
            row = self._rows.get(target)
        return row
    
    def info(self, tag: str) -> DanbooruTagInfo | None:
        """
        :returns: Everything about the tag (or about the tag it's an alias of), or `None` if it's unknown.
        """
        
        row = self._row(tag)
        if row is None:
            return None
        data = self.data
        return DanbooruTagInfo(
            name=data["name"].iloc[row],
            category=data["category"].iloc[row],
            post_count=int(data["post_count"].iloc[row]),
            deprecated=bool(data["deprecated"].iloc[row]),
            **{column: tuple(data[column].iloc[row]) if data[column].iloc[row] is not None else () for column in _LIST_COLUMNS},
            **{column: value if isinstance(value := data[column].iloc[row], str) else None for column in _TEXT_COLUMNS},
        )
    
    def __contains__(self, tag: str) -> bool:
        return self._row(tag) is not None
    
    def __len__(self) -> int:
        return len(self.data)
    
    def category(self, tag: str) -> TagCategory:
        """
        :returns: The category of the tag (or of the tag it's an alias of), or `"unknown"`.
        """
        
        row = self._row(tag)
        return self.data["category"].iloc[row] if row is not None else "unknown"
    
    def post_count(self, tag: str) -> int:
        """
        :returns: The number of posts with the tag (or the tag it's an alias of), 0 if unknown.
        """
        
        row = self._row(tag)
        return int(self._post_counts[row]) if row is not None else 0
    
    def canonical(self, tag: str) -> str:
        """
        :returns: The tag that `tag` is an alias of (in the danbooru form), or `tag` itself (normalized) if it's not
            an alias.
        """
        
        name = normalize_tag_name(tag)
        if name in self._rows:
            return name
        return self._aliases.get(name, name)
    
    def implied(self, tag: str) -> frozenset[str]:
        """
        :returns: All the tags implied by `tag`, directly or not (e.g. `striped_panties` -> `panties`, `underwear`).
        """
        
        name = self.canonical(tag)
        result = self._implied_cache.get(name)
        if result is None:
            implications = self._implications
            found: set[str] = set()
            stack = [name]
            while stack:
                for implied in implications.get(stack.pop(), ()):
                    if implied not in found:
                        found.add(implied)
                        stack.append(implied)
            found.discard(name)
            result = self._implied_cache[name] = frozenset(found)
        return result
    
    def series_of(self, character: str) -> list[str]:
        """
        :returns: The series (copyright tags) of the character, or `[]` if unknown.
        """
        
        row = self._row(character)
        if row is None:
            return []
        series = self.data["series"].iloc[row]
        return list(series) if series is not None else []
    
    def describe(self, tag: str, *, max_length: int | None = 400, appearance: bool = True) -> str | None:
        """
        A short description of the tag in plain text (the introduction of its wiki page, cut after a sentence if it's
        longer than `max_length` characters), e.g. to explain the tags to an LLM.
        
        :param appearance: Whether to add the character's `appearance` (cut the same way), since the wiki pages of the
            characters rarely say what they look like.
        :returns: `None` if the tag has neither a wiki page (with an introduction) nor an appearance.
        """
        
        def cut(text: str) -> str:
            if max_length is not None and len(text) > max_length:
                text = text[:max_length]
                end = max(text.rfind(". "), text.rfind(".\n"), text.rfind("\n\n"))
                text = text[:end + 1] if end > max_length // 3 else text.rstrip() + "…"
            return text.strip()
        
        info = self.info(tag)
        if info is None:
            return None
        parts = [cut(info.wiki_summary or "")]
        if appearance and info.appearance:
            parts.append(f"Appearance: {cut(info.appearance)}")
        return " ".join(filter(None, parts)) or None
    
    @functools.cached_property
    def pixiv_lookup(self) -> TagLookup:
        """
        Translates pixiv tags (and other foreign names) to danbooru tags, using the other names of the tags. A name may
        translate to several tags, e.g. `黒髪ロング` -> `black_hair, long_hair`. Danbooru tags (and their aliases)
        translate to themselves.
        
        The tags carry their `tag_category`. See `pixiv_lookup_with` for the settings, and `Tags.convert_pixiv_to_booru`.
        """
        
        return _DatabaseTagLookup(self)
    
    def pixiv_lookup_with(self, *, min_relative_post_count: float = 0.01) -> TagLookup:
        """
        Same as `pixiv_lookup`, with other settings.
        
        :param min_relative_post_count: When a name is listed for several tags, the tags with fewer posts than this
            fraction of the most common one are dropped. This drops the homonyms (e.g. `ソロ` is listed both for
            `solo` and for `solo_(mega_man)`), while keeping the names of combinations (e.g. `黒髪ロング` ->
            `black_hair, long_hair`). Besides, the tags that only differ by their qualifiers are alternatives (e.g.
            `minazuki_(kancolle)` and `minazuki_(azur_lane)`): only the most common one is kept.
        """
        
        return _DatabaseTagLookup(self, min_relative_post_count=min_relative_post_count)


_QUALIFIERS_RE: typing.Final[re.Pattern] = re.compile(r"(?:_\([^)]*\))+$")


@define(eq=False)
class _DatabaseTagLookup(TagLookup):
    database: DanbooruTagDatabase
    min_relative_post_count: float = 0.01
    _names: dict[str, tuple[str, ...]] = field(init=False)
    """
    The tags of the other names (both as is and normalized).
    """
    
    def __attrs_post_init__(self) -> None:
        database = self.database
        data = database.data
        usable = database._usable
        counts = database._post_counts
        names: dict[str, set[int]] = {}
        for row, other_names in enumerate(data["other_names"]):
            if not usable[row] or other_names is None:
                continue
            for name in other_names:
                for key in {name.strip(), normalize_tag_name(name)}:
                    if key:
                        names.setdefault(key, set()).add(row)
        
        tag_names = data["name"]
        self._names = {}
        for key, rows in names.items():
            if len(rows) > 1:
                limit = max(counts[row] for row in rows) * self.min_relative_post_count
                rows = {row for row in rows if counts[row] >= limit}
                # Note: Alternatives that only differ by their qualifiers: the most common one
                best: dict[str, int] = {}
                for row in sorted(rows, key=lambda row: -counts[row]):
                    best.setdefault(_QUALIFIERS_RE.sub("", tag_names.iloc[row]), row)
                rows = set(best.values())
            self._names[key] = tuple(sorted(tag_names.iloc[row] for row in rows))
    
    @typing.override
    def __call__(self, tag: str) -> Tags | None:
        database = self.database
        normalized = normalize_tag_name(tag)
        if not normalized:
            return None
        
        # Note: A tag's own name (or alias) wins over the other names of other tags
        row = database._row(normalized)
        if row is not None and database._usable[row]:
            targets: tuple[str, ...] = (database.data["name"].iloc[row],)
        else:
            targets = self._names.get(tag.strip()) or self._names.get(normalized) or ()
        if not targets:
            return None
        
        result = Tags()
        for target in targets:
            result.add(Tag(target).with_metadata(tag_category.set(database.category(target))))
        return result


__all__ = [
    "CATEGORIES",
    "normalize_tag_name",
    "styled_like",
    "dtext_to_text",
    "dtext_introduction",
    "CharacterKind",
    "DanbooruTagInfo",
    "DanbooruTagDatabase",
]

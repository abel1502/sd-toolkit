"""
Generation prompts (e.g. the sample prompts used during training), made of named chunks so that they can be
tweaked conveniently (see `PromptChunks`), and converted into the formats of the various tools.
"""

import typing
import re

from attrs import define, field

from sd_toolkit.tags import Tags


@define
class PromptChunk:
    name: str
    text: str
    raw: bool = False
    """
    Whether the text is already in the prompt syntax (e.g. `(masterpiece:1.2)`), so it mustn't be escaped.
    """


type PromptChunksLike = PromptChunks | str | Tags | dict[str, str | Tags] | None
type PromptChunksChanges = dict[str, str | Tags | None] | typing.Callable[[PromptChunks], typing.Any]
"""
See `PromptChunks.update`.
"""


def _chunk_text(text: str | Tags) -> str:
    # TODO: Trailing commas are stripped and the chunks are always joined with ", ". Prompts that use other
    #       separators (e.g. natural language sentences, or `BREAK`) might need per-chunk separators at some point.
    if isinstance(text, Tags):
        return text.to_plain(trailing_comma=False)
    return text.strip().strip(",").strip()


@define
class PromptChunks:
    """
    An ordered list of named pieces of a prompt (tags or natural language), joined with commas. The editing methods
    return `self`, so they can be chained.
    """
    
    _chunks: list[PromptChunk] = field(factory=list)
    
    @classmethod
    def cast(cls, chunks: PromptChunksLike, *, clone: bool = False) -> PromptChunks:
        """
        A string or `Tags` becomes a single chunk named `"main"`, a dict becomes a chunk per item.
        
        :param clone: If `chunks` is a `PromptChunks` already, return a clone of it instead of itself.
        """
        
        match chunks:
            case PromptChunks():
                return chunks.clone() if clone else chunks
            case None:
                return cls()
            case str() | Tags():
                return cls().add("main", chunks)
            case dict():
                result = cls()
                for name, text in chunks.items():
                    result.add(name, text)
                return result
            case _:
                raise TypeError(f"Cannot convert {type(chunks)!r} to PromptChunks")
    
    def clone(self) -> PromptChunks:
        return PromptChunks([PromptChunk(chunk.name, chunk.text, chunk.raw) for chunk in self._chunks])
    
    def __iter__(self) -> typing.Iterator[PromptChunk]:
        return iter(self._chunks)
    
    def __len__(self) -> int:
        return len(self._chunks)
    
    def __contains__(self, name: str) -> bool:
        return self._find(name) is not None
    
    def __getitem__(self, name: str) -> str:
        return self._get(name).text
    
    def __setitem__(self, name: str, text: str | Tags) -> None:
        if name in self:
            self.set(name, text)
        else:
            self.add(name, text)
    
    def names(self) -> list[str]:
        return [chunk.name for chunk in self._chunks]
    
    def _find(self, name: str) -> int | None:
        return next((idx for idx, chunk in enumerate(self._chunks) if chunk.name == name), None)
    
    def _index(self, name: str) -> int:
        idx = self._find(name)
        if idx is None:
            raise KeyError(f"No chunk named {name!r} (the chunks are {self.names()})")
        return idx
    
    def _get(self, name: str) -> PromptChunk:
        return self._chunks[self._index(name)]
    
    def set(self, name: str, text: str | Tags, *, raw: bool | None = None) -> PromptChunks:
        """
        Replaces the text of an existing chunk.
        
        :param raw: See `PromptChunk.raw`. `None` keeps the current value.
        """
        
        chunk = self._get(name)
        chunk.text = _chunk_text(text)
        if raw is not None:
            chunk.raw = raw
        return self
    
    def add(
        self,
        name: str,
        text: str | Tags,
        *,
        before: str | None = None,
        after: str | None = None,
        start: bool = False,
        raw: bool = False,
    ) -> PromptChunks:
        """
        Adds a new chunk: before or after the given one, at the start, or at the end (by default).
        
        :param raw: See `PromptChunk.raw`.
        """
        
        if name in self:
            raise ValueError(f"There's already a chunk named {name!r}")
        if (before is not None) + (after is not None) + start > 1:
            raise ValueError("At most one of `before`, `after` and `start` can be specified")
        
        if before is not None:
            idx = self._index(before)
        elif after is not None:
            idx = self._index(after) + 1
        elif start:
            idx = 0
        else:
            idx = len(self._chunks)
        
        self._chunks.insert(idx, PromptChunk(name, _chunk_text(text), raw))
        return self
    
    def remove(self, name: str, *, full: bool = False, missing_ok: bool = False) -> PromptChunks:
        """
        Clears the text of a chunk (keeping its place, so it can be `set` later).
        
        :param full: Removes the chunk itself instead.
        :param missing_ok: Don't raise if there's no such chunk.
        """
        
        idx = self._find(name)
        if idx is None:
            if missing_ok:
                return self
            self._index(name)  # Raises
        
        assert idx is not None
        if full:
            del self._chunks[idx]
        else:
            self._chunks[idx].text = ""
        return self
    
    def replace(self, old: str, new: str) -> PromptChunks:
        """
        Replaces a piece of text wherever it is, e.g. in a prompt taken from an image, which is a single chunk.
        """
        
        if not any(old in chunk.text for chunk in self._chunks):
            raise ValueError(f"{old!r} isn't in the prompt: {self.to_str()!r}")
        for chunk in self._chunks:
            chunk.text = chunk.text.replace(old, new)
        return self
    
    def update(self, changes: PromptChunksChanges) -> PromptChunks:
        """
        Makes several changes at once.
        
        :param changes: The new texts of the chunks by their names: the existing ones are `set`, the new ones are added
            to the end, and `None` clears a chunk (see `remove`). For anything else, a function calling the other
            methods.
        """
        
        if callable(changes):
            changes(self)
            return self
        for name, text in changes.items():
            if text is None:
                self.remove(name)
            else:
                self[name] = text
        return self
    
    def to_str(
        self,
        escape: typing.Callable[[str], str] = lambda text: text,
        *,
        convert_raw: typing.Callable[[str], str] = lambda text: text,
    ) -> str:
        """
        The non-empty chunks joined with commas.
        
        :param escape: Applied to the chunks that aren't `raw`.
        :param convert_raw: Applied to the ones that are.
        """
        
        texts = ((convert_raw if chunk.raw else escape)(chunk.text) for chunk in self._chunks)
        return ", ".join(text for text in texts if text)
    
    def __str__(self) -> str:
        return self.to_str()


_KOHYA_WEIGHTING_CHARS: typing.Final[re.Pattern] = re.compile(r"([\\()\[\]])")


def escape_weighting(text: str) -> str:
    """
    Escapes the characters of the A1111-style weighting syntax (`(tag:1.2)`, `[tag]`), which kohya's sd-scripts
    (and most UIs) use too.
    """
    
    return _KOHYA_WEIGHTING_CHARS.sub(r"\\\1", text)


def strip_extra_networks(text: str) -> str:
    """
    Removes the `<lora:name:1>` tags (and the like) of the web UIs.
    """
    
    result = re.sub(r"<\w+:[^<>]*>", "", text)
    if result == text:
        return text
    # What was around them
    return re.sub(r",(\s*,)+", ",", result).strip().strip(",").strip()


def strip_weighting(text: str) -> str:
    """
    Turns a text in the A1111-style syntax into a plain one: the inverse of `escape_weighting`, which also drops the
    weights and the `<lora:name:1>` tags.
    """
    
    return re.sub(
        r"\\([\\()\[\]])|:\s*[+-]?[.\d]+\s*\)|[()\[\]]",
        lambda match: match[1] or "",
        strip_extra_networks(text),
    )


def _kohya_check_line(text: str) -> str:
    # In the sample prompts file, each line is split by " --" into the prompt and the options, with no way to
    # escape it. Line breaks are written as `\n` (sd-scripts converts them back).
    if re.search(r"\s--", text):
        raise ValueError(f"Kohya's prompt format can't contain ' --': {text!r}")
    return text.replace("\r\n", "\n").replace("\n", "\\n")


class PromptChanges(typing.TypedDict, total=False):
    """
    The arguments of `Prompt.edit`.
    """
    
    pos: PromptChunksChanges
    neg: PromptChunksChanges
    width: int | None
    height: int | None
    seed: int | None
    steps: int | None
    cfg_scale: float | None
    sampler: str | None
    kohya_extra: dict[str, str | int | float]


@define
class Prompt:
    """
    A generation prompt: the positive and the negative parts (see `PromptChunks`) and the generation parameters. Used
    both for the samples made during the training (`TrainingConfig.sample_prompts`) and for the previews of the trained
    LoRAs (`LoraFiles.generate_previews`).
    """
    
    pos: PromptChunks = field(factory=PromptChunks, converter=PromptChunks.cast)
    neg: PromptChunks = field(factory=PromptChunks, converter=PromptChunks.cast)
    width: int | None = None
    height: int | None = None
    seed: int | None = None
    steps: int | None = None
    cfg_scale: float | None = None
    sampler: str | None = None
    kohya_extra: dict[str, str | int | float] = field(factory=dict)
    """
    Other sd-scripts options, by their flags (e.g. `{"fs": 3.0}` for `--fs 3.0`).
    """
    
    def clone(self) -> Prompt:
        return Prompt(
            pos=self.pos.clone(),
            neg=self.neg.clone(),
            width=self.width,
            height=self.height,
            seed=self.seed,
            steps=self.steps,
            cfg_scale=self.cfg_scale,
            sampler=self.sampler,
            kohya_extra=dict(self.kohya_extra),
        )
    
    def edit(self, **changes: typing.Unpack[PromptChanges]) -> Prompt:
        """
        Returns a changed copy, e.g. `prompt.edit(pos=dict(outfit="swimsuit", quality=None), seed=5)`, or
        `prompt.edit(pos=lambda pos: pos.replace("day", "night").add("extra", "outdoors", after="trigger"))`.
        
        :param changes: The new values of the fields. For `pos` and `neg`, the changes to make (see
            `PromptChunks.update`). For `kohya_extra`, the options to add.
        """
        
        if unknown := changes.keys() - PromptChanges.__optional_keys__:
            raise TypeError(f"A prompt has no {sorted(unknown)}, only {sorted(PromptChanges.__optional_keys__)}")
        
        result = self.clone()
        for name, value in changes.items():
            if name in ("pos", "neg", "kohya_extra"):
                getattr(result, name).update(value)
            else:
                setattr(result, name, value)
        return result
    
    def pipe[T](self, func: typing.Callable[[Prompt], T]) -> T:
        """
        Returns `func(self)`. Useful for chaining.
        """
        
        return func(self)
    
    def apply(self, func: typing.Callable[[Prompt], typing.Any]) -> Prompt:
        """
        Calls `func(self)` (ignoring the result) and returns `self`. Useful for chaining, e.g.
        `prompt.apply(lambda p: p.pos.add("extra", "outdoors")).apply(lambda p: p.neg.remove("quality"))`.
        See `edit` for changing a copy instead.
        """
        
        func(self)
        return self
    
    def to_kohya(self) -> str:
        """
        A line of a sample prompts file of kohya's sd-scripts (`prompt --n negative --w 1024 ...`), with the
        weighting syntax escaped in the chunks that aren't `raw`.
        """
        
        pos, neg = (
            _kohya_check_line(chunks.to_str(escape_weighting, convert_raw=strip_extra_networks))
            for chunks in (self.pos, self.neg)
        )
        parts = [pos]
        
        options: dict[str, typing.Any] = dict(
            n=neg,
            w=self.width,
            h=self.height,
            d=self.seed,
            s=self.steps,
            l=self.cfg_scale,
            ss=self.sampler,
        )
        options.update(self.kohya_extra)
        
        for flag, value in options.items():
            if value is None or value == "":
                continue
            value = str(value)
            if "\n" in value or re.search(r"\s--", value):
                raise ValueError(f"Invalid value of --{flag}: {value!r}")
            parts.append(f"--{flag} {value}")
        
        line = " ".join(parts)
        if line.startswith("#"):
            # Lines starting with "#" are comments, unless indented (sd-scripts strips them afterwards)
            line = " " + line
        return line


__all__ = [
    "PromptChunk",
    "PromptChunksLike",
    "PromptChunksChanges",
    "PromptChunks",
    "escape_weighting",
    "strip_extra_networks",
    "strip_weighting",
    "PromptChanges",
    "Prompt",
]

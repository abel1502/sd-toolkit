import typing
import random

import pytest

from sd_toolkit.tags import *
from sd_toolkit.hierarchical_tags_format import format_hierarchical_dict, normalize_hierarchical_dict


class TestTags:
    def tags_to_str_set(self, tags: Tags) -> set[str]:
        assert isinstance(tags, Tags)
        return {
            str(tag)
            for tag in tags
        }
    
    def tags_to_tuple_set(self, tags: Tags) -> set[tuple[str, ...]]:
        assert isinstance(tags, Tags)
        return {
            tag.path
            for tag in tags
        }
    
    def test_parse_plain(self) -> None:
        assert self.tags_to_str_set(Tags.parse_plain("")) == set()
        assert self.tags_to_str_set(Tags.parse_plain("tag1, tag2")) == {"tag1", "tag2"}
        assert self.tags_to_str_set(Tags.parse_plain(" tag1,tag2  ")) == {"tag1", "tag2"}
        assert self.tags_to_str_set(Tags.parse_plain("tag1::tag2 { tag3 }")) == {"tag1::tag2 { tag3 }"}
    
    def test_parse_hierarchical(self) -> None:
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("")) == set()
        
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("tag1, tag2")) == {
            ("tag1",),
            ("tag2",),
        }
        
        assert self.tags_to_tuple_set(Tags.parse_hierarchical(" tag1,tag2  ")) == {
            ("tag1",),
            ("tag2",),
        }
        
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("tag1 { tag2 { tag3 } }")) == {
            ("tag1",),
            ("tag1", "tag2"),
            ("tag1", "tag2", "tag3"),
        }
        
        # `::` only scopes, without the parent tag itself
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("tag1::tag2 { tag3 }")) == {
            ("tag1", "tag2"),
            ("tag1", "tag2", "tag3"),
        }
        
        assert self.tags_to_tuple_set(Tags.parse_hierarchical(""" "foo bar"::"\\\\" """)) == {
            ("foo bar", "\\"),
        }
        
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("a::{ b::c, d }, a::{ e { f } }, x::{}")) == {
            ("a", "b", "c"),
            ("a", "d"),
            ("a", "e"),
            ("a", "e", "f"),
        }
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("a, a::{ b }")) == {("a",), ("a", "b")}
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("a::{ b }, a::{ c }")) == {("a", "b"), ("a", "c")}
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("a::b::{ c }")) == {("a", "b", "c")}
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("a { b::c }, d::e")) == {("a",), ("a", "b", "c"), ("d", "e")}
        assert self.tags_to_tuple_set(Tags.parse_hierarchical("a::b, a")) == {("a",), ("a", "b")}
        # Similar-looking tags that are fine
        assert self.tags_to_tuple_set(Tags.parse_hierarchical(".hack, ..., a.b::\".x\"")) == {(".hack",), ("...",), ("a.b", ".x")}
    
    @pytest.mark.parametrize("text", [".", "a, .", "a::.", "a { . }", "a::{ . }", '"."', "a::\".\""])
    def test_parse_self_key(self, text: str) -> None:
        with pytest.raises(ValueError, match="other than"):
            Tags.parse_hierarchical(text)
    
    def test_hierarchical_dict(self) -> None:
        # Only the tags marked with "." are present, whether they have children or not
        assert self.tags_to_tuple_set(Tags.cast({"a": {"b": {".": {}}}, "c": {".": {}, "d": {".": {}}}})) == {("a", "b"), ("c",), ("c", "d")}
        assert self.tags_to_tuple_set(Tags.cast({"a": {}, "b": {"c": {}, "d": {"e": {}}}})) == set()
        assert Tags([("a",), ("a", "b", "c")]).to_hierarchical_dict() == {"a": {".": {}, "b": {"c": {".": {}}}}}
        assert Tags().to_hierarchical_dict() == {}
        
        assert normalize_hierarchical_dict({"a": {}, "b": {"c": {}, "d": {".": {}}}}) == {"b": {"d": {".": {}}}}
        assert format_hierarchical_dict({"a": {}, "b": {"c": {}}, "d": {".": {}}}) == "d,"
        for invalid in [{".": {}}, {"a": {".": {"b": {".": {}}}}}]:
            with pytest.raises(ValueError, match="'.'"):
                Tags.cast(invalid)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Tags.cast({"a": {".": {}, "b": None}})  # type: ignore[dict-item]
    
    def test_self_key_tag(self) -> None:
        for path in [".", ("a", "."), (".", "a")]:
            with pytest.raises(ValueError, match="cannot be a tag"):
                Tag(path)
            with pytest.raises(ValueError, match="cannot be a tag"):
                Tags.cast([path])
        with pytest.raises(ValueError, match="cannot be a tag"):
            Tag("a").renamed(".")
        with pytest.raises(TypeError):
            Tag(("a", 1))  # type: ignore[arg-type]
    
    @pytest.mark.parametrize(("paths", "expected"), [
        ([], ""),
        ([("y",), ("y", "z")], "y { z }"),
        ([("wd", "1girl"), ("wd", "smile")], "wd::{ 1girl, smile }"),
        # The chain goes on through the absent tags with a single child only
        ([("pixai", "artist", "x")], "pixai::artist::x"),
        ([("a",), ("a", "b", "c")], "a { b::c }"),
        ([("a",), ("a", "b", "c"), ("a", "d")], "a { b::c, d }"),
        ([("a", "b"), ("a", "b", "c"), ("a", "b", "d")], "a::b { c, d }"),
        ([("a", "b"), ("a", "c", "d")], "a::{ b, c::d }"),
        ([("a", "b", "c"), ("a", "b", "d"), ("a", "e")], "a::{ b::{ c, d }, e }"),
        ([("a b", "c d")], '"a b"::"c d"'),
    ])
    def test_hierarchical_round_trip(self, paths: list[tuple[str, ...]], expected: str) -> None:
        tags = Tags(paths)
        assert tags.to_hierarchical_str(trailing_comma=False) == expected
        assert Tags.cast(tags.to_hierarchical_str()) == tags
        assert Tags.cast(tags.to_hierarchical_str(indent=2)) == tags
        assert Tags.cast(tags.to_hierarchical_dict()) == tags
        assert eval(repr(tags)) == tags
    
    def test_random_round_trip(self) -> None:
        rng = random.Random(0)
        for _ in range(200):
            paths = {
                tuple(rng.choice("abc") for _ in range(rng.randint(1, 4)))
                for _ in range(rng.randint(0, 8))
            }
            tags = Tags(paths)
            for text in [tags.to_hierarchical_str(), tags.to_hierarchical_str(indent=4)]:
                assert self.tags_to_tuple_set(Tags.parse_hierarchical(text)) == paths, text
    
    def test_format_hook(self) -> None:
        calls: list[tuple[str, ...]] = []
        
        def hook(formatted: str, path: tuple[str, ...], children: dict) -> str:
            calls.append(path)
            return f"<{formatted}>"
        
        tags = Tags([("a", "b"), ("c",), ("c", "d", "e")])
        # Only called for the present tags, not for the bare namespaces
        assert tags.to_hierarchical_str(trailing_comma=False, tag_format_hook=hook) == "a::<b>, <c> { d::<e> }"
        assert sorted(calls) == [("a", "b"), ("c",), ("c", "d", "e")]
    
    def test_single_tag_str(self) -> None:
        assert Tag(("wd", "1girl")).to_hierarchical_str() == "wd::1girl"
        assert Tag(("a", "b", "c")).to_hierarchical_str() == "a::b::c"
        assert Tag("1girl").to_hierarchical_str() == "1girl"


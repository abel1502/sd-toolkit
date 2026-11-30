import pathlib

import pandas as pd
import pytest

from sd_toolkit.tags import Tags, tag_category, tag_origin
from sd_toolkit.tag_database import DanbooruTagDatabase, dtext_to_text, normalize_tag_name, styled_like


_ROWS = [
    # name, category, post_count, aliases, implies, other_names, series, wiki
    ("1girl", "general", 1000, [], [], [], [], None),
    ("long_hair", "general", 900, [], [], ["ロングヘア", "黒髪ロング"], [], "Hair that is long."),
    ("black_hair", "general", 500, [], [], ["黒髪", "黒髪ロング"], [], "Black hair."),
    ("striped_panties", "general", 50, [], ["panties"], ["縞パン"], [], "[[Panties]] that are [b]striped[/b]."),
    ("panties", "general", 400, [], ["underwear"], [], [], None),
    ("underwear", "general", 450, [], [], [], [], None),
    ("cat_ears", "general", 300, ["cat_ear"], [], [], [], None),
    ("miku_hatsune_(singer)", "character", 200, [], [], ["ミク"], ["vocalist_series"],
     "A character from [[vocalist series]]. She has [[long hair|long]] hair.\r\n\r\nh4. Appearance\r\n\r\n* !post #1"),
    ("vocalist_series", "copyright", 250, [], [], [], [], None),
    ("solo", "general", 800, [], [], ["ソロ"], [], "Only one person."),
    ("solo_(robot)", "character", 3, [], [], ["ソロ"], [], "A robot named Solo."),
    ("mina_(game_a)", "character", 100, [], [], ["ミナ"], ["game_a"], None),
    ("mina_(game_b)", "character", 20, [], [], ["ミナ"], ["game_b"], None),
    ("game_a", "copyright", 150, [], [], [], [], None),
    ("game_b", "copyright", 60, [], [], [], [], None),
    ("sword", "general", 700, [], [], ["miekka"], [], None),
    ("empty_tag", "character", 0, [], [], ["削除"], [], "Was a character."),
]


@pytest.fixture
def database(tmp_path: pathlib.Path) -> DanbooruTagDatabase:
    data = pd.DataFrame(_ROWS, columns=["name", "category", "post_count", "aliases", "implies", "other_names", "series", "wiki"])
    DanbooruTagDatabase.from_dataframe(data).to_parquet(tmp_path / "database.parquet")
    return DanbooruTagDatabase(tmp_path / "database.parquet")


def test_format() -> None:
    minimal = DanbooruTagDatabase.from_dataframe(pd.DataFrame(dict(name=["a_b"], category=["general"])))
    assert minimal.info("A B").aliases == () and minimal.post_count("a_b") == 1 and minimal.describe("a_b") is None
    with pytest.raises(ValueError, match="columns"):
        DanbooruTagDatabase.from_dataframe(pd.DataFrame(dict(name=["a"])))
    with pytest.raises(ValueError, match="categories"):
        DanbooruTagDatabase.from_dataframe(pd.DataFrame(dict(name=["a"], category=["weird"])))
    with pytest.raises(ValueError, match="Duplicate"):
        DanbooruTagDatabase.from_dataframe(pd.DataFrame(dict(name=["a", "a"], category=["general", "meta"])))


def test_normalize_and_style() -> None:
    assert normalize_tag_name(" Saber \\(Fate\\) ") == "saber_(fate)"
    assert styled_like("long_hair", "black hair") == "long hair"
    assert styled_like("long_hair", "black_hair") == "long_hair"


def test_dtext() -> None:
    text = dtext_to_text('See [[foo bar|baz]], [[Qux (thing)|]], {{a b}} and "site":https://x.com [b]now[/b].\r\nh4. Head\r\n* item\r\n!post #5')
    assert text == "See baz, Qux, a b and site now.\nHead\n- item"


def test_lookups(database: DanbooruTagDatabase) -> None:
    assert database.category("Miku Hatsune \\(Singer\\)") == "character"
    assert database.category("unknown_thing") == "unknown"
    assert database.canonical("cat ear") == "cat_ears"
    assert database.canonical("unknown_thing") == "unknown_thing"
    assert database.implied("striped panties") == {"panties", "underwear"}
    assert database.series_of("miku_hatsune_(singer)") == ["vocalist_series"]
    assert database.series_of("mina_(game_b)") == ["game_b"]
    assert database.series_of("long_hair") == []
    assert "deleted_page" not in database and "cat_ear" in database
    assert database.info("striped_panties").implies == ("panties",)
    assert database.describe("miku_hatsune_(singer)") == "A character from vocalist series. She has long hair."
    assert database.describe("striped_panties") == "Panties that are striped."
    assert database.info("long_hair").appearance is None and database.info("long_hair").typical_tags == ()


def test_characters(tmp_path: pathlib.Path) -> None:
    data = pd.DataFrame(dict(
        name=["miku", "miku_(append)"],
        category=["character", "character"],
        character_kind=["character", "skin"],
        parent=[None, "miku"],
        typical_tags=[["girl", "twintails"], []],
        appearance=["A girl with long teal twintails.", None],
    ))
    DanbooruTagDatabase.from_dataframe(data).to_parquet(tmp_path / "database.parquet")
    database = DanbooruTagDatabase(tmp_path / "database.parquet")
    miku, append = database.info("miku"), database.info("miku_(append)")
    assert miku.character_kind == "character" and miku.typical_tags == ("girl", "twintails") and miku.appearance.startswith("A girl")
    assert append.character_kind == "skin" and append.parent == "miku" and append.appearance is None
    assert database.describe("miku") == "Appearance: A girl with long teal twintails."
    assert database.describe("miku", appearance=False) is None


def test_pixiv_lookup(database: DanbooruTagDatabase) -> None:
    lookup = database.pixiv_lookup
    
    def names(tag: str) -> list[str] | None:
        result = lookup(tag)
        return None if result is None else sorted(tag.tag for tag in result)
    
    assert names("ミク") == ["miku_hatsune_(singer)"]
    assert names("黒髪ロング") == ["black_hair", "long_hair"]
    # Homonyms: the much rarer tag is dropped
    assert names("ソロ") == ["solo"]
    # Alternatives that only differ by their qualifier: the most common one
    assert names("ミナ") == ["mina_(game_a)"]
    # Tags translate to themselves (or to what they're aliases of)
    assert names("long hair") == ["long_hair"]
    assert names("cat_ear") == ["cat_ears"]
    assert names("削除") is None
    assert names("miekka") == ["sword"]
    # Note: Only the names of tags with posts
    assert names("unknown") is None
    assert tag_category.of(next(iter(lookup("ミク")))) == "character"
    
    tags = Tags.cast(["ミク", "黒髪ロング", "unknown"]).convert_pixiv_to_booru(database)
    assert sorted(tag.tag for tag in tags) == ["black_hair", "long_hair", "miku_hatsune_(singer)", "unknown"]


def test_tags_methods(database: DanbooruTagDatabase) -> None:
    tags = Tags.parse_plain("miku hatsune \\(singer\\), striped panties, panties, cat ear, 1girl")
    tags.infer_categories(database).add_series(database).resolve_aliases(database).discard_implications(database)
    assert sorted(tag.tag for tag in tags) == ["1girl", "cat ears", "miku hatsune \\(singer\\)", "striped panties", "vocalist series"]
    series = tags.find_only("vocalist series")
    assert tag_category.of(series) == "copyright" and tag_origin.of(series) == "series_inference"
    assert tag_category.of(tags.find_only("1girl")) == "general"
    
    # Already present (in another style): not added again
    tags = Tags.parse_plain("miku_hatsune_(singer), Vocalist Series").add_series(database)
    assert len(tags) == 2

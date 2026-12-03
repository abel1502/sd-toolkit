import pathlib

import numpy as np
import pandas as pd
import pytest

from sd_toolkit.tags import Tags
from sd_toolkit.image import TaggedImage
from sd_toolkit.tag_database import DanbooruTagDatabase
from sd_toolkit.autotag.audit import audit
from sd_toolkit.autotag.correction import _Evidence, _Member


_LABELS = ["1girl", "2girls", "multiple_girls", "1boy", "solo", "no_humans", "long_hair", "short_hair", "alice", "bob"]
_CATEGORIES = ("general",) * 8 + ("character",) * 2


def _evidence(images: list[TaggedImage], predicted: list[set[str]], *, uncertain: dict[str, float] | None = None) -> _Evidence:
    """
    Two members agreeing on `predicted` (logit +4/-4), except for the `uncertain` labels: the first member puts them at
    the given logit, the second at its negation (a disagreement).
    """
    
    members = []
    for sign in (1, -1):
        logits = np.full((len(images), len(_LABELS)), -4.0, dtype=np.float32)
        for row, names in enumerate(predicted):
            for name in names:
                logits[row, _LABELS.index(name)] = 4.0
        for name, value in (uncertain or {}).items():
            logits[:, _LABELS.index(name)] = sign * value
        members.append(_Member(
            name=f"m{sign}",
            weight=1.0,
            index={name: idx for idx, name in enumerate(_LABELS)},
            categories=_CATEGORIES,
            shift=np.zeros(len(_LABELS), dtype=np.float32),
            logits=logits.astype(np.float16),
        ))
    return _Evidence(
        images=images,
        valid=np.ones(len(images), dtype=bool),
        embeddings=np.zeros((len(images), 1), dtype=np.float32),
        members=members,
    )


@pytest.fixture
def images(tmp_path: pathlib.Path) -> list[TaggedImage]:
    return [TaggedImage(tmp_path / f"{idx}.png", Tags.cast(["long hair"])) for idx in range(6)]


@pytest.fixture
def database() -> DanbooruTagDatabase:
    return DanbooruTagDatabase.from_dataframe(pd.DataFrame(dict(
        name=["alice", "bob"],
        category=["character", "character"],
        character_kind=["character", "character"],
        typical_tags=[["girl", "long_hair"], ["boy"]],
    )))


def test_conflicts(images: list[TaggedImage], database: DanbooruTagDatabase) -> None:
    predicted = [
        {"1girl", "solo"},  # Fine
        {"1girl", "2girls", "multiple_girls"},  # Two girl counts
        {"2girls", "multiple_girls", "solo"},  # Solo with two characters
        {"no_humans", "1boy"},  # A character without humans
        {"1girl", "alice", "bob", "long_hair", "short_hair"},  # Bob is a boy, and both hair lengths
        {"1girl", "multiple_girls"},  # 1girl with multiple girls
    ]
    result = audit(_evidence(images, predicted), exclusive=[["long_hair", "short_hair"]], database=database)
    
    kinds = {(images.index(conflict.image), conflict.kind) for conflict in result.conflicts}
    assert kinds == {(1, "counts"), (2, "solo"), (3, "no_humans"), (4, "character"), (4, "exclusive"), (5, "counts")}
    assert result.conflicting_images("character") == [images[4]]
    assert result.conflicting_images(tag="solo") == [images[2]]
    row = result.row("2girls")
    assert row is not None and row.predicted == 2 and row.conflicts == 2


def test_scores_and_review(images: list[TaggedImage]) -> None:
    predicted = [{"1girl"} for _ in images]
    # The reviewed images have 1boy instead
    for image in images[:2]:
        image.tags.clear().add(["1boy", "long hair"])
    # The members disagree about long_hair (one at +0.5, the other at -0.5: an average of 0)
    result = audit(_evidence(images, predicted, uncertain=dict(long_hair=0.5)), reviewed=images[:2])
    
    assert result.reviewed == 2
    long_hair = result.row("long_hair")
    assert long_hair is not None and long_hair.disagreements == 6 and long_hair.uncertain == 6
    assert long_hair.expected_errors == pytest.approx(3.0)
    girl, boy = result.row("1girl"), result.row("1boy")
    assert girl is not None and girl.false_positives == 2 and girl.false_negatives == 0
    assert boy is not None and boy.false_negatives == 2
    # The reviewed errors come first, then the expected errors (and conflicts)
    assert result.suggest(3) == ["1girl", "1boy", "long hair"]
    assert "Expected errors" in str(result) and "<table>" in result._repr_html_()

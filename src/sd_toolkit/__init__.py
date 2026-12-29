import os
import sys
import typing
import importlib

from loguru import logger

if os.environ.get("SD_TOOLKIT_SILENCE", "0") == "1":
    logger.disable(__name__)
else:
    logger.configure(
        handlers=[dict(sink=sys.stderr, level="INFO")],
    )

from sd_toolkit.tags import TagLike, Tag, TagCategory, TagsLike, TagMatch, Tags, tag_category, tag_is_trigger, tag_origin, tag_confidence
from sd_toolkit.tag_lookup import TagLookup, TableTagLookup, CompositeTagLookup
from sd_toolkit.image import TaggedImage, img_origin, img_derived_from, img_crop_box, img_frame_idx, img_resized
from sd_toolkit.roots import Root, RawRoot, GalleryDLRoot, MutableRoot, img_gallery_dl_post
from sd_toolkit.masks import Mask, MaskStore
from sd_toolkit.dataset import Dataset
from sd_toolkit.metadata import Metadata, MetadataField, MetadataUpdate
from sd_toolkit.naming_strategy import NamingStrategy, DefaultNaming, FlatNaming, SequentialNaming
from sd_toolkit.misc import ipython_show_multiline_strings, open_file
from sd_toolkit.gallery_dl import BaseGalleryDLPost, BaraagPost, DanbooruPost, GelbooruPost, GelbooruV01Post, KemonoPost, MastodonPost, PawchivePost, PixivPost, UnknownPost
from sd_toolkit.config import Config
from sd_toolkit.thumbnail_cache import ThumbnailCache
from sd_toolkit.timm_model import TimmModel
if typing.TYPE_CHECKING:
    from sd_toolkit.tag_database import DanbooruTagInfo, DanbooruTagDatabase
    from sd_toolkit.widgets import (
        TagReviewWidget,
        ConfidenceReviewWidget,
        TagGroup,
        PreviewWidget,
        SelectionWidget,
        QuickAction,
        TagEditorWidget,
        MaskWidget,
        ImageEditWidget,
        CropSize,
        CropWidget,
        FrameExtractWidget,
        TagCorrectionWidget,
        AITKTrainingWidget,
    )
    from sd_toolkit.features import Feature, FileHash, PixelHash, PerceptualHash, PhotoDNAHash, FeatureStore
    from sd_toolkit.embeddings import TimmEmbedding
    from sd_toolkit.similarity import Relation, Criterion, HASH_CRITERIA, DEFAULT_CRITERIA, SimilarityGroup, SimilarityResult, SimilarityFinder
    from sd_toolkit.autotag import (
        Autotagger,
        AutotaggerConfig,
        BDTMAutotagger,
        BDTMAutotaggerConfig,
        ClassifierAutotagger,
        ClassifierAutotaggerConfig,
        LLMTagger,
        LLMTaggerConfig,
        CorrectedTag,
        TagLabel,
        TagModel,
        TagCorrector,
    )
# Not re-exported here: sd_toolkit.diff, sd_toolkit.storage

# The heavy modules (ML, widgets) are only imported on first access, to keep `import sd_toolkit` fast. The names are
# also imported above for type checkers; `tests/test_lazy_exports.py` keeps both in sync.
_LAZY_MODULES: dict[str, tuple[str, ...]] = {
    "sd_toolkit.tag_database": (
        "DanbooruTagInfo",
        "DanbooruTagDatabase",
    ),
    "sd_toolkit.widgets": (
        "TagReviewWidget",
        "ConfidenceReviewWidget",
        "TagGroup",
        "PreviewWidget",
        "SelectionWidget",
        "QuickAction",
        "TagEditorWidget",
        "MaskWidget",
        "ImageEditWidget",
        "CropSize",
        "CropWidget",
        "FrameExtractWidget",
        "TagCorrectionWidget",
        "AITKTrainingWidget",
    ),
    "sd_toolkit.features": (
        "Feature",
        "FileHash",
        "PixelHash",
        "PerceptualHash",
        "PhotoDNAHash",
        "FeatureStore",
    ),
    "sd_toolkit.embeddings": (
        "TimmEmbedding",
    ),
    "sd_toolkit.similarity": (
        "Relation",
        "Criterion",
        "HASH_CRITERIA",
        "DEFAULT_CRITERIA",
        "SimilarityGroup",
        "SimilarityResult",
        "SimilarityFinder",
    ),
    "sd_toolkit.autotag": (
        "Autotagger",
        "AutotaggerConfig",
        "BDTMAutotagger",
        "BDTMAutotaggerConfig",
        "ClassifierAutotagger",
        "ClassifierAutotaggerConfig",
        "LLMTagger",
        "LLMTaggerConfig",
        "CorrectedTag",
        "TagLabel",
        "TagModel",
        "TagCorrector",
    ),
}
_LAZY_NAMES: dict[str, str] = {name: module for module, names in _LAZY_MODULES.items() for name in names}


def __getattr__(name: str) -> typing.Any:
    if (module := _LAZY_NAMES.get(name)) is not None:
        value = getattr(importlib.import_module(module), name)
    elif f"{__name__}.{name}" in _LAZY_MODULES:
        # The submodule itself, e.g. `sd_toolkit.widgets` (the import makes it an attribute of the package)
        value = importlib.import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Cached, so that `__getattr__` isn't called for it again
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(globals().keys() | _LAZY_NAMES.keys())


__all__ = [
    "TagLike",
    "Tag",
    "TagCategory",
    "TagsLike",
    "TagMatch",
    "Tags",
    "tag_category",
    "tag_is_trigger",
    "tag_origin",
    "tag_confidence",
    "TagLookup",
    "TableTagLookup",
    "CompositeTagLookup",
    "DanbooruTagInfo",
    "DanbooruTagDatabase",
    "TaggedImage",
    "img_origin",
    "img_derived_from",
    "img_crop_box",
    "img_frame_idx",
    "img_resized",
    "Root",
    "RawRoot",
    "GalleryDLRoot",
    "MutableRoot",
    "img_gallery_dl_post",
    "Mask",
    "MaskStore",
    "Dataset",
    "Metadata",
    "MetadataField",
    "MetadataUpdate",
    "NamingStrategy",
    "DefaultNaming",
    "FlatNaming",
    "SequentialNaming",
    "ipython_show_multiline_strings",
    "open_file",
    "TagReviewWidget",
    "ConfidenceReviewWidget",
    "TagGroup",
    "PreviewWidget",
    "SelectionWidget",
    "QuickAction",
    "TagEditorWidget",
    "MaskWidget",
    "ImageEditWidget",
    "CropSize",
    "CropWidget",
    "FrameExtractWidget",
    "TagCorrectionWidget",
    "AITKTrainingWidget",
    "BaseGalleryDLPost",
    "BaraagPost",
    "DanbooruPost",
    "GelbooruPost",
    "GelbooruV01Post",
    "KemonoPost",
    "MastodonPost",
    "PawchivePost",
    "PixivPost",
    "UnknownPost",
    "Config",
    "Autotagger",
    "AutotaggerConfig",
    "BDTMAutotagger",
    "BDTMAutotaggerConfig",
    "ClassifierAutotagger",
    "ClassifierAutotaggerConfig",
    "LLMTagger",
    "LLMTaggerConfig",
    "ThumbnailCache",
    "Feature",
    "FileHash",
    "PixelHash",
    "PerceptualHash",
    "PhotoDNAHash",
    "FeatureStore",
    "TimmModel",
    "TimmEmbedding",
    "Relation",
    "Criterion",
    "HASH_CRITERIA",
    "DEFAULT_CRITERIA",
    "SimilarityGroup",
    "SimilarityResult",
    "SimilarityFinder",
    "CorrectedTag",
    "TagLabel",
    "TagModel",
    "TagCorrector",
]

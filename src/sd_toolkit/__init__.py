import os
import sys

from loguru import logger

if os.environ.get("SD_TOOLKIT_SILENCE", "0") == "1":
    logger.disable(__name__)
else:
    logger.configure(
        handlers=[dict(sink=sys.stderr, level="INFO")],
    )

from sd_toolkit.tags import TagLike, Tag, TagCategory, TagsLike, TagMatch, Tags, tag_category, tag_is_trigger, tag_origin, tag_confidence
from sd_toolkit.tag_lookup import TagLookup, TableTagLookup, CompositeTagLookup
from sd_toolkit.tag_database import DanbooruTagInfo, DanbooruTagDatabase
from sd_toolkit.image import TaggedImage, img_origin, img_derived_from, img_crop_box, img_frame_idx, img_resized
from sd_toolkit.roots import Root, RawRoot, GalleryDLRoot, MutableRoot, img_gallery_dl_post
from sd_toolkit.masks import Mask, MaskStore
from sd_toolkit.dataset import Dataset
from sd_toolkit.metadata import Metadata, MetadataField, MetadataUpdate
from sd_toolkit.naming_strategy import NamingStrategy, DefaultNaming, FlatNaming, SequentialNaming
from sd_toolkit.misc import ipython_show_multiline_strings, open_file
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
)
from sd_toolkit.gallery_dl import BaseGalleryDLPost, BaraagPost, DanbooruPost, GelbooruPost, KemonoPost, MastodonPost, PawchivePost, PixivPost, UnknownPost
from sd_toolkit.config import Config
from sd_toolkit.thumbnail_cache import ThumbnailCache
from sd_toolkit.features import Feature, FileHash, PixelHash, PerceptualHash, PhotoDNAHash, FeatureStore
from sd_toolkit.timm_model import TimmModel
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
    "BaseGalleryDLPost",
    "BaraagPost",
    "DanbooruPost",
    "GelbooruPost",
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

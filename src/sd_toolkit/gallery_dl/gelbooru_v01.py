import typing
from datetime import datetime

from pydantic import HttpUrl

from sd_toolkit.gallery_dl.base import BaseGalleryDLPost
from sd_toolkit.tags import Tag, TagsLike


class GelbooruV01Post(BaseGalleryDLPost, name="gelbooru_v01"):
    id: int
    created_at: datetime
    uploader: str
    width: int
    height: int
    source: str
    rating: str
    score: int
    file_url: HttpUrl
    tags: str
    md5: str
    date: datetime

    filename: str
    extension: str

    # Optional fields added by specific extractors
    search_tags: str | None = None
    favorite_id: int | None = None

    category: str
    subcategory: str

    @typing.override
    def _extract_tags(self) -> TagsLike:
        # Gelbooru 0.1 doesn't expose tag categories
        return [Tag(tag) for tag in self.tags.split()]


__all__ = [
    "GelbooruV01Post",
]

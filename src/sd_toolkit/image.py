import typing
import pathlib

from attrs import define, field
if typing.TYPE_CHECKING:
    import ipywidgets

from sd_toolkit.tags import Tags, tag_confidence, tag_origin
from sd_toolkit.config import Config
from sd_toolkit import media
from sd_toolkit.misc import open_file
from sd_toolkit.metadata import Metadata, MetadataUpdate, MetadataField


@define()
class TaggedImage:
    path: pathlib.Path
    tags: Tags
    metadata: Metadata = field(factory=Metadata)
    
    def apply_metadata(self, *updates: typing.Callable[[Metadata], MetadataUpdate]) -> typing.Self:
        self.metadata = self.metadata.update(*updates)
        return self
    
    def clear_metadata(self) -> typing.Self:
        return self.apply_metadata(Metadata.clear)
    
    def preview(self) -> ipywidgets.Image | ipywidgets.Video:
        import ipywidgets
        
        match self.media_kind:
            case "video":
                return ipywidgets.Video(value=self.path.read_bytes(), format=self.path.suffix.removeprefix(".").lower())
            case "ugoira":
                return ipywidgets.Image(value=media.ugoira_to_webp(self.path), format="webp")
            case "image":
                return ipywidgets.Image(value=self.path.read_bytes())
    
    @property
    def media_kind(self) -> media.MediaKind:
        """
        Whether the file is a regular (possibly animated) image, a video or an ugoira. Note that the
        widgets and methods editing the pixels (e.g. masks and crops) only support regular images.
        """
        
        return media.media_kind(self.path)
    
    def is_animated(self) -> bool:
        """
        Whether the image has multiple frames (videos and ugoiras always count as animated).
        Frames can be extracted as new images (see `Dataset.extract_frame`).
        """
        
        return media.is_animated(self.path)
    
    def frame_count(self) -> int:
        return media.frame_count(self.path)
    
    def size(self) -> tuple[int, int]:
        """
        The `(width, height)` of the image (or of its frames).
        """
        
        return media.media_size(self.path)
    
    def open_viewer(self) -> None:
        open_file(self.path, command=Config.get().image_viewer_command)
    
    def open_editor(self) -> None:
        """
        Opens the image in the image editor (see `Config.image_editor_command`).
        
        .. Warning::
            This edits the image file itself. For an image of a dataset, it's usually the source file (e.g. a downloaded
            post) that you'd rather keep intact: consider editing a copy instead (see `Dataset.copy_for_edit`).
        """
        
        open_file(self.path, command=Config.get().image_editor_command, edit=True)
    
    @property
    def derived_from(self) -> tuple[pathlib.Path, ...]:
        """
        See `img_derived_from`. Empty for images that weren't made from other images.
        """
        
        return img_derived_from.of(self, ())
    
    def parent(self, idx: int = 0) -> pathlib.Path | None:
        """
        An image this one was made from (see `img_derived_from`), counting from the immediate parent.
        
        :param idx: `0` is the immediate parent, `1` is its parent, and so on. Negative indices count from the
            other end, like for sequences: `-1` is the original image (the root of the chain).
        :returns: The path of the image, or `None` if the chain has no such element (e.g. for images that weren't
            made from other images).
        """
        
        chain = self.derived_from[::-1]
        if not -len(chain) <= idx < len(chain):
            return None
        return chain[idx]
    
    def inherit_tags(
        self,
        dataset: typing.Iterable[TaggedImage],
        parent: int | TaggedImage | typing.Literal["all"] = 0,
        *,
        confidence: float | None = None,
        origin: str | None = None,
    ) -> typing.Self:
        """
        Adds the tags of an image this one was made from (new images start untagged, see `MutableRoot`).
        Only the tags are inherited, the image metadata never is.
        
        :param dataset: The images to look the parents up in (by path), usually the dataset.
        :param parent: Which image to inherit from. An index into the chain (see `parent`), the image itself
            (which must be one of the images this one was made from), or `"all"` for all the images of the chain
            found in `dataset`. For an index, the image must be in `dataset`.
        :param confidence: If specified, overrides the `tag_confidence` of the inherited tags.
        :param origin: If specified, overrides the `tag_origin` of the inherited tags.
        """
        
        for source in self._resolve_parents(dataset, parent):
            tags = source.tags.clone()
            if confidence is not None:
                tags.map(lambda tag: tag.with_metadata(tag_confidence.set(confidence)))
            if origin is not None:
                tags.map(lambda tag: tag.with_metadata(tag_origin.set(origin)))
            self.tags.add(tags)
        
        return self
    
    def _resolve_parents(
        self,
        dataset: typing.Iterable[TaggedImage],
        parent: int | TaggedImage | typing.Literal["all"],
    ) -> list[TaggedImage]:
        """
        See `inherit_tags`. Closest parents first.
        """
        
        if isinstance(parent, TaggedImage):
            if parent.path not in self.derived_from:
                raise ValueError(f"{self.path} wasn't made from {parent.path}")
            return [parent]
        
        by_path = {image.path: image for image in dataset}
        
        if parent == "all":
            return [by_path[path] for path in reversed(self.derived_from) if path in by_path]
        
        path = self.parent(parent)
        if path is None:
            raise ValueError(f"{self.path} has no parent with index {parent}")
        if path not in by_path:
            raise ValueError(f"The parent {path} of {self.path} isn't in the dataset")
        return [by_path[path]]


img_origin = MetadataField[str](
    "img_origin",
    str,
)
"""
The name of the root the image was loaded from (only set for roots that have a name).
"""

img_derived_from = MetadataField[tuple[pathlib.Path, ...]](
    "derived_from_chain",
    tuple[pathlib.Path, ...],
)
"""
For new images (see `MutableRoot`): the chain of images it was made from, starting with the original
and ending with the immediate parent. Having the whole chain allows to place the image correctly even if
some of its ancestors are excluded from the dataset.
"""

img_crop_box = MetadataField[tuple[int, int, int, int] | None](
    "crop_box",
    tuple[int, int, int, int] | None,
    default=lambda: None,
)
"""
For crops: the `(left, top, right, bottom)` rectangle the image was cut out of its immediate parent with.
`None` for other images (new images that aren't crops are arbitrary edits of their parents).
"""


img_frame_idx = MetadataField[int | None](
    "frame_idx",
    int | None,
    default=lambda: None,
)
"""
For frames extracted from animated images (see `Dataset.extract_frame`): the index of the frame in the immediate parent.
"""

img_resized = MetadataField[bool](
    "resized",
    bool,
    default=False,
)
"""
Whether the image is a resized copy of its immediate parent (see `Dataset.resize`).
"""


__all__ = [
    "TaggedImage",
    "img_origin",
    "img_derived_from",
    "img_crop_box",
    "img_frame_idx",
    "img_resized",
]

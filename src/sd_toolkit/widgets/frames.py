import typing
import pathlib
import io

import ipywidgets
import traitlets
from attrs import define, field
from loguru import logger

from sd_toolkit.dataset import Dataset, TaggedImage
from sd_toolkit.image import img_frame_idx
from sd_toolkit.storage import load, save
from sd_toolkit import media
from sd_toolkit.widgets.base import Buffers, Messages, command, use_cattrs
from sd_toolkit.widgets.viewer import InfoFunc, MarkStyle, image_key
from sd_toolkit.widgets.new_images import NewImagesWidget


@define()
class SavedFrames:
    """
    The frames extracted in a `FrameExtractWidget`, so that they can be added back to the dataset (and re-extracted,
    if their files are deleted).
    
    Note: this class is also used in `Dataset.prune_new_images` directly
    """
    
    # image path -> frame indices
    _frames: dict[pathlib.Path, list[int]] = field(factory=dict)
    
    @classmethod
    def load_or_create(cls, path: pathlib.Path | str) -> SavedFrames:
        path = pathlib.Path(path)
        return load(SavedFrames, path) if path.is_file() else cls()
    
    def save(self, path: pathlib.Path | str) -> None:
        save(self, path, overwrite=True)
    
    def parents(self) -> list[pathlib.Path]:
        return list(self._frames)
    
    def frames_of(self, image: TaggedImage | pathlib.Path) -> list[int]:
        path = image.path if isinstance(image, TaggedImage) else image
        return list(self._frames.get(path, ()))
    
    def has(self, frame: TaggedImage) -> bool:
        """
        Whether `frame` is one of the recorded frames.
        """
        
        parent = frame.parent()
        idx = img_frame_idx.of(frame)
        return parent is not None and idx is not None and idx in self.frames_of(parent)
    
    def add(self, image: TaggedImage, idx: int) -> None:
        frames = self._frames.setdefault(image.path, [])
        if idx not in frames:
            frames.append(idx)
            frames.sort()
    
    def remove(self, image: TaggedImage | pathlib.Path, idx: int) -> None:
        path = image.path if isinstance(image, TaggedImage) else image
        frames = [other for other in self._frames.get(path, ()) if other != idx]
        if frames:
            self._frames[path] = frames
        else:
            self._frames.pop(path, None)


@define
class FrameInfo:
    path: str
    frame: int
    locked: bool
    """
    Only the frames extracted in the widget can be deleted (see `NewImagesWidget`).
    """
    key: str


@define
class GetFrameRequest:
    frame: int


@define
class GetFrameResponse:
    key: str
    mime: str


@define
class ExtractFrameRequest:
    frame: int


@define
class ExtractFrameResponse:
    path: str


@define
class DeleteFrameMessage:
    path: str


class FrameExtractWidget(NewImagesWidget):
    """
    A widget for extracting frames of animated images, videos and ugoiras as new (still) images (see
    `Dataset.extract_frame`), stored in a mutable root (see `MutableRoot`), with the frame indices in the
    `img_frame_idx` metadata field. Only the animated images of the dataset are shown.
    """
    
    _component: str = traitlets.Unicode("frames").tag(sync=True)
    
    # Traitlets (Py -> JS)
    frame_times: list[float] = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    """
    The times (in seconds) of the current image's frames, so the frame count is the length.
    """
    frames: list[FrameInfo] = traitlets.List(default_value=[]).tag(
        sync=True,
        **use_cattrs(list[FrameInfo]),
    )
    
    _saved: SavedFrames
    _saved_path: pathlib.Path | None
    
    def __init__(
        self,
        dataset: Dataset,
        *,
        saved_frames: pathlib.Path | str | None,
        new_images_origin: str | None = None,
        dangerous_unlock_all: bool = False,
        info: InfoFunc | None = None,
        start_idx: int = 0,
        grid: bool = False,
        out: ipywidgets.Output | None = None,
    ):
        """
        :param dataset: The images to extract the frames from. Must have a mutable root (see `MutableRoot`).
        :param saved_frames: The path to a file where the frame indices will be saved to and restored from (see
            `SavedFrames`). If `None`, the frames are lost whenever the dataset is reloaded from a checkpoint
            saved before they were extracted.
        :param new_images_origin: The root to store the frames in. See `NewImagesWidget`.
        :param dangerous_unlock_all: Allows deleting any frame. See `NewImagesWidget`.
        :param info: Computes additional properties to display for each image.
        :param start_idx: The image to start at.
        :param grid: Whether to start in the grid view (it can be toggled in the widget).
        :param out: If specified, the output of event handlers will be captured into it.
        """
        
        self._saved_path = pathlib.Path(saved_frames) if saved_frames is not None else None
        self._saved = SavedFrames.load_or_create(self._saved_path) if self._saved_path is not None else SavedFrames()
        
        super().__init__(
            dataset,
            info=info,
            new_images_origin=new_images_origin,
            dangerous_unlock_all=dangerous_unlock_all,
            show_new_images=False,
            start_idx=start_idx,
            grid=grid,
            out=out,
            mark_styles=[None, MarkStyle("Has frames", "#d97706")],
        )
    
    @typing.override
    def _owns(self, image: TaggedImage) -> bool:
        return self._saved.has(image)
    
    def _frames_of(self, image: TaggedImage) -> list[TaggedImage]:
        return sorted(
            (child for child in self._children_of(image) if img_frame_idx.of(child) is not None),
            key=lambda child: img_frame_idx.of(child) or 0,
        )
    
    def _save(self) -> None:
        if self._saved_path is not None:
            self._saved.save(self._saved_path)
    
    def _require_image(self) -> TaggedImage:
        image = self.current_image
        if image is None:
            raise ValueError("No image is shown")
        return image
    
    messages: typing.ClassVar[Messages] = Messages()
    messages.register_messages(dict(
        delete_frame=DeleteFrameMessage,
    ))
    
    @command
    def get_frame(self, msg: GetFrameRequest, buffers: Buffers) -> tuple[GetFrameResponse, Buffers]:
        image = self._require_image()
        
        frame = media.read_frame(image.path, msg.frame)
        result = io.BytesIO()
        if frame.mode == "RGBA":
            frame.save(result, "PNG")
            mime = "image/png"
        else:
            frame.convert("RGB").save(result, "JPEG", quality=90)
            mime = "image/jpeg"
        
        return GetFrameResponse(key=image_key(image.path), mime=mime), [result.getvalue()]
    
    @command
    def extract_frame(self, msg: ExtractFrameRequest) -> ExtractFrameResponse:
        logger.debug(f"Extract frame {msg}")
        
        image = self._require_image()
        
        frame = self._source.extract_frame(image, msg.frame, origin=self._new_images_origin)
        self._saved.add(image, msg.frame)
        self._save()
        self.refresh()
        
        return ExtractFrameResponse(path=str(frame.path))
    
    @messages.register_handler
    def _do_delete_frame(self, msg: DeleteFrameMessage) -> None:
        logger.debug(f"Delete frame {msg}")
        
        image = self._require_image()
        frame = next((frame for frame in self._frames_of(image) if frame.path == pathlib.Path(msg.path)), None)
        if frame is None:
            raise ValueError(f"{msg.path} is not a frame of {image.path}")
        self._check_unlocked(frame)
        
        idx = img_frame_idx.of(frame)
        assert idx is not None
        
        self._source.remove_new_image(frame)
        self._saved.remove(image, idx)
        self._save()
        self.refresh()
    
    @typing.override
    def _include(self, image: TaggedImage) -> bool:
        try:
            return image.is_animated()
        except Exception:
            logger.opt(exception=True).warning(f"Failed to read {image.path}, skipping it")
            return False
    
    @typing.override
    def _prepare_images(self, images: list[TaggedImage]) -> None:
        for image in images:
            for idx in self._saved.frames_of(image):
                try:
                    self._source.extract_frame(image, idx, origin=self._new_images_origin)
                except Exception:
                    logger.exception(f"Failed to restore the frame {idx} of {image.path}")
    
    @typing.override
    def _on_show(self, image: TaggedImage | None) -> None:
        if image is None:
            self.frame_times = []
            self.frames = []
            return
        
        try:
            self.frame_times = media.frame_times(image.path)
        except Exception:
            logger.exception(f"Failed to read the frames of {image.path}")
            self.frame_times = []
        
        self.frames = [
            FrameInfo(
                path=str(frame.path),
                frame=idx,
                locked=self.is_locked(frame),
                key=image_key(frame.path),
            )
            for frame in self._frames_of(image)
            if (idx := img_frame_idx.of(frame)) is not None
        ]
    
    @typing.override
    def _mark(self, image: TaggedImage) -> int:
        return int(bool(self._frames_of(image)))


__all__ = [
    "FrameExtractWidget",
]

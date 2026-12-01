import typing
import pathlib

import ipywidgets
import traitlets
from attrs import define, field
from loguru import logger

from sd_toolkit.dataset import TaggedImage
from sd_toolkit.storage import load, save
from sd_toolkit.widgets.base import Messages
from sd_toolkit.widgets.viewer import ImageViewerWidget, InfoFunc, MarkStyle


type DefaultFunc = typing.Callable[[TaggedImage], bool]


@define
class SavedSelection:
    """
    The explicit choices made in a `SelectionWidget`.
    """
    
    _choices: dict[pathlib.Path, bool] = field(factory=dict)
    
    @classmethod
    def load_or_create(cls, path: pathlib.Path | str) -> SavedSelection:
        path = pathlib.Path(path)
        # Note: Saved as a plain dict, for compatibility with the files saved before this class existed
        return cls(load(dict[pathlib.Path, bool], path)) if path.is_file() else cls()
    
    def save(self, path: pathlib.Path | str) -> None:
        save(self._choices, path, as_type=dict[pathlib.Path, bool], overwrite=True)
    
    def get(self, image: TaggedImage) -> bool | None:
        """
        :returns: The explicit choice for the image, or `None` if there isn't one.
        """
        
        return self._choices.get(image.path)
    
    def set(self, image: TaggedImage, choice: bool | None) -> bool:
        """
        :param choice: The new choice. `None` removes it.
        :returns: Whether anything changed.
        """
        
        if self._choices.get(image.path) == choice:
            return False
        
        if choice is None:
            del self._choices[image.path]
        else:
            self._choices[image.path] = choice
        return True


@define
class LockInMessage:
    pass


@define
class SetChoiceMessage:
    choice: bool | None
    idx: int | None = None
    """
    The image to set the choice for (e.g. from the grid view). Defaults to the current one.
    """


class SelectionWidget(ImageViewerWidget):
    """
    A widget for choosing a subset of images.
    
    Get the results with `is_selected`, `selected` or `rejected`, e.g. `dataset.view(widget.is_selected)`.
    """
    
    _component: str = traitlets.Unicode("selection").tag(sync=True)
    _shows_tags: typing.ClassVar[bool] = True
    
    # Traitlets (Py -> JS)
    choice: bool | None = traitlets.Bool(None, allow_none=True).tag(sync=True)
    default_choice: bool = traitlets.Bool(True).tag(sync=True)
    auto_advance: bool = traitlets.Bool(True).tag(sync=True)
    
    _saved: SavedSelection
    _saved_path: pathlib.Path | None
    _default: bool | DefaultFunc
    
    def __init__(
        self,
        dataset: typing.Sequence[TaggedImage],
        *,
        saved_selection: pathlib.Path | str | None,
        default: bool | DefaultFunc = True,
        skip_reviewed: bool = True,
        auto_advance: bool = True,
        info: InfoFunc | None = None,
        show_new_images: bool = True,
        grid: bool = False,
        out: ipywidgets.Output | None = None,
    ):
        """
        :param dataset: The images to choose from.
        :param saved_selection: The path to a file where the choices will be saved to and restored from.
            Highly recommended, since it allows re-running the widget fully automatically.
        :param default: Whether images without an explicit choice are selected. Either a constant or a function of
            the image (e.g. a prediction to review).
        :param skip_reviewed: If `True`, the widget starts at the first image without an explicit choice.
        :param auto_advance: If `True`, making a choice advances to the next image.
        :param info: Computes additional properties to display for each image.
        :param show_new_images: Whether to show the new images made from the images. See `ImageViewerWidget`.
        :param grid: Whether to start in the grid view (it can be toggled in the widget).
        :param out: If specified, the output of event handlers will be captured into it.
        """
        
        self._saved_path = pathlib.Path(saved_selection) if saved_selection is not None else None
        self._saved = SavedSelection.load_or_create(self._saved_path) if self._saved_path is not None else SavedSelection()
        self._default = default
        
        super().__init__(
            dataset,
            info=info,
            show_new_images=show_new_images,
            skip_reviewed=skip_reviewed,
            grid=grid,
            out=out,
            auto_advance=auto_advance,
            has_done_screen=True,
            mark_styles=[
                None,
                MarkStyle("Selected", "#16a34a"),
                MarkStyle("Rejected", "#dc2626"),
                MarkStyle("Selected by default", "#16a34a", dashed=True),
                MarkStyle("Rejected by default", "#dc2626", dashed=True),
            ],
        )
    
    def default_for(self, image: TaggedImage) -> bool:
        return self._default(image) if callable(self._default) else self._default
    
    def is_selected(self, image: TaggedImage) -> bool:
        choice = self._saved.get(image)
        return self.default_for(image) if choice is None else choice
    
    def selected(self) -> list[TaggedImage]:
        return [image for image in self.dataset if self.is_selected(image)]
    
    def rejected(self) -> list[TaggedImage]:
        return [image for image in self.dataset if not self.is_selected(image)]
    
    def lock_in(self) -> int:
        """
        Turns the current default choices of the images in the widget without an explicit choice into explicit ones
        (e.g. once all of them have been reviewed, so that they stay as they are if the default changes, and are
        skipped like the reviewed images when the widget is re-run).
        
        :returns: The number of choices made.
        """
        
        count = 0
        for image in self.dataset:
            if self._saved.get(image) is None:
                self._saved.set(image, self.default_for(image))
                count += 1
        
        if count:
            self._save()
        with self.hold_sync():
            self.refresh_marks()
            self._on_show(self.current_image)
        return count
    
    messages: typing.ClassVar[Messages] = Messages()
    messages.register_messages(dict(
        set_choice=SetChoiceMessage,
        lock_in=LockInMessage,
    ))
    
    @messages.register_handler
    def _do_set_choice(self, msg: SetChoiceMessage) -> None:
        logger.debug(f"Set choice {msg}")
        
        image = self.current_image if msg.idx is None else self.dataset[msg.idx]
        if image is None:
            return
        
        if self._saved.set(image, msg.choice):
            self._save()
        
        with self.hold_sync():
            self._update_mark(image)
            if image is not self.current_image:
                return
            
            self.choice = msg.choice
            if self.auto_advance and msg.choice is not None:
                self.go_to(self.image_idx + 1)
    
    @messages.register_handler
    def _do_lock_in(self, msg: LockInMessage) -> None:
        count = self.lock_in()
        logger.info(f"Locked in the default choice for {count} images")
    
    def _save(self) -> None:
        if self._saved_path is not None:
            self._saved.save(self._saved_path)
    
    @typing.override
    def _is_reviewed(self, image: TaggedImage) -> bool:
        return self._saved.get(image) is not None
    
    @typing.override
    def _on_show(self, image: TaggedImage | None) -> None:
        self.choice = self._saved.get(image) if image is not None else None
        if image is not None:
            self.default_choice = self.default_for(image)
    
    @typing.override
    def _mark(self, image: TaggedImage) -> int:
        match self._saved.get(image):
            case True:
                return 1
            case False:
                return 2
            case None:
                return 3 if self.default_for(image) else 4


__all__ = [
    "SelectionWidget",
]

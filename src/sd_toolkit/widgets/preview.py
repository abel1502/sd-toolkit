import typing

import ipywidgets
import traitlets

from sd_toolkit.dataset import TaggedImage
from sd_toolkit.widgets.viewer import ImageViewerWidget, InfoFunc


class PreviewWidget(ImageViewerWidget):
    """
    A passive dataset preview: shows the images with all of their tags and some additional information.
    """
    
    _component: str = traitlets.Unicode("preview").tag(sync=True)
    _shows_tags: typing.ClassVar[bool] = True
    
    def __init__(
        self,
        dataset: typing.Sequence[TaggedImage],
        *,
        info: InfoFunc | None = None,
        show_new_images: bool = True,
        start_idx: int = 0,
        grid: bool = False,
        out: ipywidgets.Output | None = None,
    ):
        """
        :param dataset: The images to show.
        :param info: Computes additional properties to display for each image.
        :param show_new_images: Whether to show the new images made from the images. See `ImageViewerWidget`.
        :param start_idx: The image to start at.
        :param grid: Whether to start in the grid view (it can be toggled in the widget).
        :param out: If specified, the output of event handlers will be captured into it.
        """
        
        super().__init__(
            dataset,
            info=info,
            show_new_images=show_new_images,
            start_idx=start_idx,
            grid=grid,
            out=out,
        )


__all__ = [
    "PreviewWidget",
]

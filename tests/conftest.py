"""
Shared fixtures. All the test data is generated (into pytest's temporary directories), never taken from real datasets.
"""

import os

os.environ.setdefault("SD_TOOLKIT_SILENCE", "1")

import typing
import pathlib
import io
import json
import zipfile

import av
import numpy as np
import pytest
from PIL import Image

from sd_toolkit.dataset import Dataset
from sd_toolkit.roots import RawRoot, MutableRoot
from sd_toolkit.masks import Mask


def make_image(path: pathlib.Path, size: tuple[int, int] = (40, 30), *, seed: int = 0) -> pathlib.Path:
    """
    Writes an RGB image with a gradient (so that crops and resizes are distinguishable).
    """
    
    width, height = size
    xs = np.arange(width, dtype=np.uint32)[None, :]
    ys = np.arange(height, dtype=np.uint32)[:, None]
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[..., 0] = (xs * 6 + seed * 40) % 256
    pixels[..., 1] = (ys * 8) % 256
    pixels[..., 2] = (seed * 50) % 256
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, "RGB").save(path)
    return path


def make_gif(path: pathlib.Path, size: tuple[int, int] = (24, 16), *, frames: int = 4, delay: int = 50) -> pathlib.Path:
    """
    Writes an animated GIF whose frame `i` is filled with the gray level `i * 40`.
    """
    
    images = [Image.new("RGB", size, (idx * 40,) * 3) for idx in range(frames)]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=delay, loop=0)
    return path


def make_ugoira(
    path: pathlib.Path,
    size: tuple[int, int] = (24, 16),
    *,
    frames: int = 5,
    delays: list[int] | None = None,
    name_format: str = "{:06}.png",
    extra_files: typing.Mapping[str, bytes] = {},
) -> pathlib.Path:
    """
    Writes a zip of numbered PNG frames (`000000.png`, ...), frame `i` filled with the gray level `i * 20`
    (so at most 13 frames). The frames are written in reverse order, so that the zip order can't be relied on.
    
    :param delays: If specified, written into an `animation.json` inside the zip.
    """
    
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for idx in reversed(range(frames)):
            buffer = io.BytesIO()
            Image.new("RGB", size, (idx * 20,) * 3).save(buffer, "PNG")
            archive.writestr(name_format.format(idx), buffer.getvalue())
        if delays is not None:
            archive.writestr("animation.json", json.dumps({
                "frames": [{"file": name_format.format(idx), "delay": delay} for idx, delay in enumerate(delays)],
            }))
        for name, data in extra_files.items():
            archive.writestr(name, data)
    return path


def make_video(path: pathlib.Path, size: tuple[int, int] = (64, 48), *, frames: int = 30, fps: int = 10) -> pathlib.Path:
    """
    Writes an H.264 video whose frame `i` is filled with the gray level `i * 8`, with a keyframe every 5 frames
    (so that reading a frame has to seek and then decode up to it).
    """
    
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps, options={"g": "5", "bf": "0"})
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        for idx in range(frames):
            pixels = np.full((size[1], size[0], 3), idx * 8, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def rect_mask(size: tuple[int, int], box: tuple[int, int, int, int], *, tags: str = "face") -> Mask:
    """
    A mask that's white inside `box` (`(left, top, right, bottom)`, exclusive) and black elsewhere.
    """
    
    image = Image.new("L", size, 0)
    image.paste(255, box)
    return Mask(image, tags=tags)


def same_pixels(a: Image.Image, b: Image.Image) -> bool:
    return a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes()


class DatasetFactory(typing.Protocol):
    def __call__(self, images: typing.Mapping[str, tuple[int, int]] = ..., *, gifs: typing.Iterable[str] = ...) -> Dataset:
        ...


@pytest.fixture
def make_dataset(tmp_path: pathlib.Path) -> DatasetFactory:
    """
    Makes a dataset of generated images (by file name -> size) in `tmp_path / "src"`, each tagged with its stem,
    with a mutable root (`tmp_path / "new"`) and a mask store (`tmp_path / "masks"`).
    """
    
    def factory(
        images: typing.Mapping[str, tuple[int, int]] = {"a.png": (40, 30)},
        *,
        gifs: typing.Iterable[str] = (),
    ) -> Dataset:
        src = tmp_path / "src"
        for idx, (name, size) in enumerate(images.items()):
            make_image(src / name, size, seed=idx)
            (src / name).with_suffix(".txt").write_text(f"{pathlib.Path(name).stem}, generated")
        for name in gifs:
            make_gif(src / name)
        return Dataset(RawRoot(src), MutableRoot(tmp_path / "new"), masks=tmp_path / "masks")
    
    return factory

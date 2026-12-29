"""
Reading the files of a dataset regardless of their kind: still images, animated images (GIF, WebP),
videos and ugoiras (zips of numbered frames, as downloaded from pixiv).
"""

import typing
import pathlib
import re
import io
import json
import math
import zipfile
import functools
import fractions

from loguru import logger
from PIL import Image

from sd_toolkit.config import Config


IMAGE_FILE_EXT: typing.Final[re.Pattern] = re.compile(r"\.(jpg|jpeg|png|gif|webp)$", re.IGNORECASE)
VIDEO_FILE_EXT: typing.Final[re.Pattern] = re.compile(r"\.(mp4|m4v|webm|mkv|mov)$", re.IGNORECASE)
UGOIRA_FILE_EXT: typing.Final[re.Pattern] = re.compile(r"\.zip$", re.IGNORECASE)
MEDIA_FILE_EXT: typing.Final[re.Pattern] = re.compile(
    rf"(?:{IMAGE_FILE_EXT.pattern})|(?:{VIDEO_FILE_EXT.pattern})|(?:{UGOIRA_FILE_EXT.pattern})",
    re.IGNORECASE,
)
"""
The extensions of the files a dataset can hold. Note that not every zip is an ugoira (see `is_ugoira`).
"""

_ANIMATABLE_IMAGE_EXT: typing.Final[re.Pattern] = re.compile(r"\.(png|gif|webp)$", re.IGNORECASE)

_UGOIRA_FRAME_NAME: typing.Final[re.Pattern] = re.compile(r"\d+\.(jpg|jpeg|png|gif|webp)", re.IGNORECASE)
_UGOIRA_EXTRA_NAMES: typing.Final[frozenset[str]] = frozenset({"animation.json"})

UGOIRA_DEFAULT_DELAY: typing.Final[int] = 100
"""
The frame delay (in milliseconds) used when an ugoira's delays are unknown.
"""

type MediaKind = typing.Literal["image", "video", "ugoira"]


def _version(path: pathlib.Path) -> int:
    return path.stat().st_mtime_ns


def open_image(fp: pathlib.Path | typing.BinaryIO) -> Image.Image:
    """
    `Image.open`, but makes sure that the decompression bomb limit from `Config.max_image_pixels` is applied first.
    """
    
    Config.get()
    return Image.open(fp)


def is_video(path: pathlib.Path) -> bool:
    return VIDEO_FILE_EXT.search(path.name) is not None


def is_ugoira(path: pathlib.Path) -> bool:
    """
    Whether the file is a zip holding only numbered image files (plus, optionally, an `animation.json`
    with the frame delays).
    """
    
    if UGOIRA_FILE_EXT.search(path.name) is None or not path.is_file():
        return False
    return bool(_ugoira_frame_names(path, _version(path)))


def media_kind(path: pathlib.Path) -> MediaKind:
    if is_video(path):
        return "video"
    if is_ugoira(path):
        return "ugoira"
    return "image"


def is_media_file(path: pathlib.Path) -> bool:
    """
    Whether the file is something a dataset can hold (see `MEDIA_FILE_EXT`).
    """
    
    if IMAGE_FILE_EXT.search(path.name) is not None or is_video(path):
        return True
    return is_ugoira(path)


# Ugoira

@functools.lru_cache(maxsize=4096)
def _ugoira_frame_names(path: pathlib.Path, version: int) -> tuple[str, ...]:
    # Note: `version` is only here to invalidate the cache when the file changes. Empty for non-ugoira zips.
    
    try:
        with zipfile.ZipFile(path) as archive:
            names = [info.filename for info in archive.infolist() if not info.is_dir()]
    except zipfile.BadZipFile:
        return ()
    
    frames = [name for name in names if _UGOIRA_FRAME_NAME.fullmatch(name)]
    if not frames or len(frames) + sum(name in _UGOIRA_EXTRA_NAMES for name in names) != len(names):
        return ()
    
    return tuple(sorted(frames, key=lambda name: int(name.split(".")[0])))


def _read_frame_delays(data: typing.Any) -> dict[str, int]:
    frames = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(frames, list):
        return {}
    return {
        frame["file"]: int(frame["delay"])
        for frame in frames
        if isinstance(frame, dict) and "file" in frame and "delay" in frame
    }


def ugoira_delays(path: pathlib.Path) -> list[int]:
    """
    The delays of the ugoira's frames, in milliseconds. Taken from the `animation.json` inside the zip, or from the
    `frames` of the gallery-dl metadata file next to it (`name.zip.json`), whichever exists.
    Unknown delays are `UGOIRA_DEFAULT_DELAY`.
    """
    
    names = _ugoira_frame_names(path, _version(path))
    delays: dict[str, int] = {}
    
    with zipfile.ZipFile(path) as archive:
        if "animation.json" in archive.namelist():
            delays = _read_frame_delays(json.loads(archive.read("animation.json")))
    
    metadata_file = path.with_name(path.name + ".json")
    if not delays and metadata_file.is_file():
        try:
            delays = _read_frame_delays(json.loads(metadata_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            logger.opt(exception=True).debug(f"Failed to read the frame delays from {metadata_file}")
    
    return [delays.get(name, UGOIRA_DEFAULT_DELAY) for name in names]


def _read_ugoira_frame(path: pathlib.Path, idx: int) -> Image.Image:
    names = _ugoira_frame_names(path, _version(path))
    with zipfile.ZipFile(path) as archive:
        with open_image(io.BytesIO(archive.read(names[idx]))) as opened:
            opened.load()
            return opened.copy()


def ugoira_to_webp(path: pathlib.Path, *, quality: int = 80) -> bytes:
    """
    Converts an ugoira to an animated WebP (e.g. for displaying it).
    """
    
    frames = [_read_ugoira_frame(path, idx) for idx in range(frame_count(path))]
    result = io.BytesIO()
    frames[0].save(
        result,
        "WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=ugoira_delays(path),
        loop=0,
        quality=quality,
        method=0,
    )
    return result.getvalue()


# Video

@functools.lru_cache(maxsize=1024)
def _video_frame_pts(path: pathlib.Path, version: int) -> tuple[tuple[int, ...], fractions.Fraction]:
    # Note: `version` is only here to invalidate the cache when the file changes.
    # The timestamps come from demuxing (without decoding), so this is relatively cheap.
    
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        pts = sorted(packet.pts for packet in container.demux(stream) if packet.pts is not None)
        time_base = stream.time_base
        assert time_base is not None
    
    return tuple(pts), time_base


def _read_video_frame(path: pathlib.Path, idx: int) -> Image.Image:
    pts, _ = _video_frame_pts(path, _version(path))
    target = pts[idx]
    
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        container.seek(target, stream=stream, backward=True, any_frame=False)
        
        last = None
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            if frame.pts > target and last is not None:
                break
            last = frame
            if frame.pts == target:
                break
        
        if last is None:
            raise ValueError(f"Failed to decode frame {idx} of {path}")
        return last.to_image()


_COMPATIBLE_VIDEO_CODECS: typing.Final[frozenset[str]] = frozenset({"h264"})
_COMPATIBLE_AUDIO_CODECS: typing.Final[frozenset[str]] = frozenset({"mp3", "mp3float"})
_MP3_SAMPLE_RATES: typing.Final[frozenset[int]] = frozenset({32000, 44100, 48000})


def to_compatible_mp4(path: pathlib.Path) -> bytes:
    """
    Converts a video to the formats that even restricted players support: H.264 video and MP3 audio in an MP4.
    E.g. VS Code can't play WebM at all, nor AAC audio (the usual one in MP4s). Only the streams that aren't
    in these formats already are re-encoded, the rest are copied as is.
    """
    
    result = io.BytesIO()
    
    import av
    with av.open(str(path)) as source, av.open(result, "w", format="mp4") as dest:
        in_video = source.streams.video[0]
        in_audio = source.streams.audio[0] if source.streams.audio else None
        
        copy_video = in_video.codec_context.name in _COMPATIBLE_VIDEO_CODECS
        if copy_video:
            out_video = dest.add_stream_from_template(in_video)
        else:
            out_video = dest.add_stream("libx264", rate=in_video.average_rate or 30)
            # Note: yuv420p (the most compatible pixel format) requires even sizes
            out_video.width = max(2, in_video.codec_context.width // 2 * 2)
            out_video.height = max(2, in_video.codec_context.height // 2 * 2)
            out_video.pix_fmt = "yuv420p"
            out_video.codec_context.time_base = in_video.time_base
            out_video.options = {"preset": "veryfast", "crf": "20"}
        
        out_audio = None
        copy_audio = False
        if in_audio is not None:
            copy_audio = in_audio.codec_context.name in _COMPATIBLE_AUDIO_CODECS
            if copy_audio:
                out_audio = dest.add_stream_from_template(in_audio)
            else:
                rate = in_audio.rate if in_audio.rate in _MP3_SAMPLE_RATES else 44100
                layout = "mono" if in_audio.codec_context.channels == 1 else "stereo"
                # Note: PyAV resamples the frames to the encoder's format by itself
                out_audio = dest.add_stream("libmp3lame", rate=rate, layout=layout)
        
        streams = [in_video] + ([in_audio] if in_audio is not None else [])
        for packet in source.demux(*streams):
            is_video = packet.stream is in_video
            out_stream = out_video if is_video else out_audio
            assert out_stream is not None
            
            if copy_video if is_video else copy_audio:
                if packet.dts is None:
                    # The flushing packet
                    continue
                packet.stream = out_stream
                dest.mux(packet)
                continue
            
            for frame in packet.decode():
                if is_video:
                    frame = frame.reformat(width=out_video.width, height=out_video.height, format="yuv420p")
                else:
                    # Let the encoder assign the timestamps, since the resampling changes the frame sizes
                    frame.pts = None
                dest.mux(out_stream.encode(frame))
        
        for out_stream, copied in ((out_video, copy_video), (out_audio, copy_audio)):
            if out_stream is not None and not copied:
                dest.mux(out_stream.encode(None))
    
    return result.getvalue()


# Images

@functools.lru_cache(maxsize=65536)
def _image_is_animated(path: pathlib.Path, version: int) -> bool:
    # Note: `version` is only here to invalidate the cache when the file changes.
    # Unlike `n_frames`, `is_animated` doesn't have to go through all the frames of a GIF.
    
    if _ANIMATABLE_IMAGE_EXT.search(path.name) is None:
        return False
    
    with open_image(path) as opened:
        return bool(getattr(opened, "is_animated", False))


@functools.lru_cache(maxsize=4096)
def _image_frame_count(path: pathlib.Path, version: int) -> int:
    if not _image_is_animated(path, version):
        return 1
    
    with open_image(path) as opened:
        return getattr(opened, "n_frames", 1)


# General

def frame_count(path: pathlib.Path) -> int:
    """
    The number of frames in the file (1 for still images).
    """
    
    match media_kind(path):
        case "video":
            return len(_video_frame_pts(path, _version(path))[0])
        case "ugoira":
            return len(_ugoira_frame_names(path, _version(path)))
        case "image":
            return _image_frame_count(path, _version(path))


def frame_times(path: pathlib.Path) -> list[float]:
    """
    The times (in seconds, from the start) at which each frame of the file is shown.
    """
    
    match media_kind(path):
        case "video":
            pts, time_base = _video_frame_pts(path, _version(path))
            return [float((value - pts[0]) * time_base) for value in pts]
        case "ugoira":
            delays = ugoira_delays(path)
        case "image":
            delays = []
            with open_image(path) as opened:
                for idx in range(getattr(opened, "n_frames", 1)):
                    opened.seek(idx)
                    delays.append(opened.info.get("duration", 0))
    
    times: list[float] = []
    total = 0
    for delay in delays:
        times.append(total / 1000)
        total += delay
    return times


def read_frame(path: pathlib.Path, idx: int = 0) -> Image.Image:
    """
    Reads one frame of the file (for still images, only `0` is valid).
    """
    
    count = frame_count(path)
    if not 0 <= idx < count:
        raise IndexError(f"Frame {idx} is out of range for {path} ({count} frames)")
    
    match media_kind(path):
        case "video":
            return _read_video_frame(path, idx)
        case "ugoira":
            return _read_ugoira_frame(path, idx)
        case "image":
            with open_image(path) as opened:
                opened.seek(idx)
                return opened.convert("RGBA" if opened.mode in ("RGBA", "LA", "PA") or "transparency" in opened.info else "RGB")


def media_size(path: pathlib.Path) -> tuple[int, int]:
    """
    The `(width, height)` of the file's frames.
    """
    
    match media_kind(path):
        case "video":
            import av
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                return stream.codec_context.width, stream.codec_context.height
        case "ugoira":
            return _read_ugoira_frame(path, 0).size
        case "image":
            with open_image(path) as opened:
                return opened.size


def downscaled_size(
    size: tuple[int, int],
    *,
    max_side: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """
    The size to downscale an image to so that it fits the limits, keeping the aspect ratio. The same if it already does.
    
    :param max_side: The maximum width and height.
    :param max_pixels: The maximum width × height.
    """
    
    width, height = size
    scale = 1.0
    if max_side is not None:
        scale = min(scale, max_side / max(width, height))
    if max_pixels is not None:
        scale = min(scale, math.sqrt(max_pixels / (width * height)))
    if scale >= 1:
        return size
    # Note: Don't change the rounding, the resized copies in the datasets are identified by their size
    return max(1, int(width * scale)), max(1, int(height * scale))


def duration(path: pathlib.Path) -> float:
    """
    The duration of the file in seconds (0 for still images).
    """
    
    match media_kind(path):
        case "video":
            import av
            with av.open(str(path)) as container:
                if container.duration is not None:
                    return container.duration / av.time_base
            times = frame_times(path)
            return times[-1] if times else 0.0
        case "ugoira":
            return sum(ugoira_delays(path)) / 1000
        case "image":
            total = 0
            with open_image(path) as opened:
                for idx in range(getattr(opened, "n_frames", 1)):
                    opened.seek(idx)
                    total += opened.info.get("duration", 0)
            return total / 1000


def is_animated(path: pathlib.Path) -> bool:
    """
    Whether the file has multiple frames (videos and ugoiras always count as animated).
    """
    
    if media_kind(path) != "image":
        return True
    return _image_is_animated(path, _version(path))


__all__ = [
    "IMAGE_FILE_EXT",
    "VIDEO_FILE_EXT",
    "UGOIRA_FILE_EXT",
    "MEDIA_FILE_EXT",
    "UGOIRA_DEFAULT_DELAY",
    "MediaKind",
    "open_image",
    "is_video",
    "is_ugoira",
    "media_kind",
    "is_media_file",
    "ugoira_delays",
    "ugoira_to_webp",
    "to_compatible_mp4",
    "frame_count",
    "frame_times",
    "read_frame",
    "media_size",
    "downscaled_size",
    "duration",
    "is_animated",
]

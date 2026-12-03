"""
Per-image feature vectors (hashes and embeddings), and the store they're computed and kept in.

Used to find similar images (see `similarity`), but not specific to it.
"""

import typing
import pathlib
import functools
import sqlite3
import threading
import concurrent.futures
from abc import ABC, abstractmethod

import numpy as np
import imagehash
import photo_dna_rs
from attrs import define
from xxhash import xxh3_128
from PIL import Image
from loguru import logger

from sd_toolkit.image import TaggedImage
from sd_toolkit import media


type Metric = typing.Literal["exact", "hamming", "euclidean", "cosine"]
"""
How the feature vectors are compared:
- `"exact"`: equal or not (the distance is always 0);
- `"hamming"`: the number of differing bits;
- `"euclidean"`: the Euclidean distance;
- `"cosine"`: 1 minus the cosine similarity (0 for the same direction, 2 for the opposite one).
"""


class ImageSource:
    """
    The image a feature is computed from. The file is decoded lazily, at most once for all the features.
    """
    
    FRAME_SIZE: typing.ClassVar[int] = 512
    
    image: TaggedImage
    box: tuple[int, int, int, int] | None
    """
    If given, the features are computed for this part of the image (`(left, top, right, bottom)`) instead, see
    `FeatureStore.compute`.
    """
    _frames: dict[int, Image.Image]
    
    def __init__(self, image: TaggedImage, box: tuple[int, int, int, int] | None = None):
        self.image = image
        self.box = box
        self._frames = {}
    
    @property
    def path(self) -> pathlib.Path:
        return self.image.path
    
    @functools.cached_property
    def is_still(self) -> bool:
        return self.image.media_kind == "image" and not self.image.is_animated()
    
    @functools.cached_property
    def pixels(self) -> Image.Image | None:
        """
        The full-size image, as RGB or RGBA (only if the alpha channel isn't fully opaque). `None` for animated files.
        """
        
        if not self.is_still:
            return None
        
        result = media.read_frame(self.path)
        if self.box is not None:
            result = result.crop(self.box)
        if result.mode == "RGBA" and result.getchannel("A").getextrema() == (255, 255):
            result = result.convert("RGB")
        return result
    
    @functools.cached_property
    def _full_frame(self) -> Image.Image:
        """
        The representative frame in full size, as RGB composited over white.
        """
        
        if self.is_still:
            result = self.pixels
            assert result is not None
        else:
            result = media.read_frame(self.path, media.frame_count(self.path) // 2)
            if self.box is not None:
                result = result.crop(self.box)
        
        if result.mode == "RGBA":
            return Image.alpha_composite(Image.new("RGBA", result.size, (255, 255, 255, 255)), result).convert("RGB")
        return result.convert("RGB")
    
    @property
    def frame(self) -> Image.Image:
        """
        A representative frame (the middle one for animated files) as RGB composited over white, downscaled to
        fit into `FRAME_SIZE`. This is what the perceptual features and the embeddings are computed from.
        """
        
        return self.frame_of(self.FRAME_SIZE)
    
    def frame_of(self, size: int) -> Image.Image:
        """
        Like `frame`, but downscaled to fit into `size` instead (see `Feature.frame_size`).
        """
        
        result = self._frames.get(size)
        if result is None:
            # Note: `convert` makes a copy, which `thumbnail` then resizes in place
            result = self._full_frame.convert("RGB")
            result.thumbnail((size, size), Image.Resampling.BILINEAR)
            self._frames[size] = result
        return result
    
    def has_frame(self, size: int) -> bool:
        """
        Whether the frame of this size was decoded already.
        """
        
        return size in self._frames
    
    def release_pixels(self) -> None:
        """
        Frees the full-size image (keeping the downscaled frames computed so far).
        """
        
        self.__dict__.pop("pixels", None)
        self.__dict__.pop("_full_frame", None)


class Feature(ABC):
    """
    A vector computed for every image, so that similar images have close vectors.
    
    Features are identified by their `name` (they compare and hash by it), so it must not change after
    construction: freeze the fields it depends on (e.g. with `on_setattr=attrs.setters.frozen`, or a frozen class).
    Subclasses defined with attrs need `eq=False`, so that they keep this identity.
    
    Features are computed for one image at a time (in parallel threads). Override `compute_batch` and set
    `batch_size` instead for features that are much faster in batches (e.g. models running on a GPU). Batched
    features that come out of the same computation (e.g. the embeddings and the logits of a model) can also be
    computed together, see `joint_key`.
    """
    
    metric: typing.ClassVar[Metric]
    dtype: typing.ClassVar[type[np.generic]]
    batch_size: typing.ClassVar[int | None] = None
    """
    If not `None`, the feature is computed with `compute_batch` (in the main thread) instead of `compute`.
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """
        Identifies the feature (including its parameters) in the store. Must change whenever the values do.
        """
        ...
    
    @property
    def label(self) -> str:
        """
        How the feature is called in the widgets.
        """
        
        return self.name
    
    @property
    def frame_size(self) -> int:
        """
        The size of the frame that the batched features are computed from (see `ImageSource.frame_of`), e.g. for
        models with inputs larger than `ImageSource.FRAME_SIZE`.
        """
        
        return ImageSource.FRAME_SIZE
    
    @property
    def joint_key(self) -> typing.Hashable | None:
        """
        The batched features with the same key (other than `None`) are computed together, by the `compute_joint` of
        one of them, when they're computed by the same `FeatureStore.compute` call. They must have the same
        `batch_size` and `frame_size`.
        """
        
        return None
    
    def compute_joint(self, features: list[Feature], sources: list[ImageSource]) -> dict[Feature, list[np.ndarray | None]]:
        """
        Computes `features` (which share this feature's `joint_key`) for the sources, at once.
        """
        
        return {feature: feature.compute_batch(sources) for feature in features}
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Feature):
            return NotImplemented
        return self.name == other.name
    
    def __hash__(self) -> int:
        return hash(self.name)
    
    def compute(self, source: ImageSource) -> np.ndarray | None:
        """
        :returns: A 1D array of the same length for all the images, or `None` if the feature doesn't apply to
            the image.
        """
        
        return self.compute_batch([source])[0]
    
    def compute_batch(self, sources: list[ImageSource]) -> list[np.ndarray | None]:
        return [self.compute(source) for source in sources]
    
    def unload(self) -> None:
        """
        Frees the resources loaded to compute the feature, if any (e.g. a model). They're loaded again when needed.
        """
        
        pass


@define(frozen=True, eq=False)
class FileHash(Feature):
    """
    A hash of the file contents.
    """
    
    metric: typing.ClassVar[Metric] = "exact"
    dtype: typing.ClassVar[type[np.generic]] = np.uint8
    
    @property
    @typing.override
    def name(self) -> str:
        return "file_xxh3_128"
    
    @property
    @typing.override
    def label(self) -> str:
        return "file hash"
    
    @typing.override
    def compute(self, source: ImageSource) -> np.ndarray | None:
        hasher = xxh3_128()
        with source.path.open("rb") as file:
            while chunk := file.read(1 << 20):
                hasher.update(chunk)
        return np.frombuffer(hasher.digest(), dtype=np.uint8)


@define(frozen=True, eq=False)
class PixelHash(Feature):
    """
    A hash of the decoded pixels (for still images only).
    """
    
    metric: typing.ClassVar[Metric] = "exact"
    dtype: typing.ClassVar[type[np.generic]] = np.uint8
    
    @property
    @typing.override
    def name(self) -> str:
        return "pixels_xxh3_128"
    
    @property
    @typing.override
    def label(self) -> str:
        return "pixel hash"
    
    @typing.override
    def compute(self, source: ImageSource) -> np.ndarray | None:
        pixels = source.pixels
        if pixels is None:
            return None
        
        hasher = xxh3_128()
        hasher.update(f"{pixels.mode}|{pixels.width}|{pixels.height}|".encode())
        hasher.update(pixels.tobytes())
        return np.frombuffer(hasher.digest(), dtype=np.uint8)


@define(frozen=True, eq=False)
class PerceptualHash(Feature):
    """
    The pHash, the dHash and the vertical dHash of the image (see `imagehash`) together, as `3 * hash_size**2` bits.
    Combining them separates near-duplicates from unrelated images much better than any of them alone.
    
    Robust to re-encoding, resizing and small edits; less so to larger local edits and crops (they shift the image).
    Ignores the colors (grayscale versions match).
    """
    
    metric: typing.ClassVar[Metric] = "hamming"
    dtype: typing.ClassVar[type[np.generic]] = np.uint8
    
    hash_size: int = 8
    
    @property
    @typing.override
    def name(self) -> str:
        return f"perceptual_{self.hash_size}"
    
    @property
    @typing.override
    def label(self) -> str:
        return "perceptual hash"
    
    @typing.override
    def compute(self, source: ImageSource) -> np.ndarray | None:
        bits = np.concatenate([
            func(source.frame, hash_size=self.hash_size).hash.flatten()
            for func in (imagehash.phash, imagehash.dhash, imagehash.dhash_vertical)
        ])
        return np.packbits(bits)


@define(frozen=True, eq=False)
class PhotoDNAHash(Feature):
    """
    The PhotoDNA hash of the image (144 bytes, compared by the Euclidean distance).
    
    Robust to re-encoding, resizing and small edits, but not to color changes (grayscale versions don't match).
    """
    
    metric: typing.ClassVar[Metric] = "euclidean"
    dtype: typing.ClassVar[type[np.generic]] = np.uint8
    
    SIZE: typing.ClassVar[int] = 256
    """
    The image is downscaled to fit into this size first: the hash barely changes, and it's much faster.
    """
    
    @property
    @typing.override
    def name(self) -> str:
        return "photodna"
    
    @property
    @typing.override
    def label(self) -> str:
        return "PhotoDNA"
    
    @typing.override
    def compute(self, source: ImageSource) -> np.ndarray | None:
        frame = source.frame.copy()
        frame.thumbnail((self.SIZE, self.SIZE), Image.Resampling.BILINEAR)
        pixels = np.asarray(frame).reshape(-1, 3).tolist()
        hash = photo_dna_rs.Hash.from_rgb_pixels(frame.width, frame.height, pixels)
        return np.frombuffer(hash.as_bytes(), dtype=np.uint8)


class FeatureStore:
    """
    Computes the features of images and keeps them in an SQLite database, so that only new or changed files
    have to be processed again. The features are kept per file version (path and modification time).
    
    The store belongs to a project (like the dataset's checkpoints): by default, it's `features.sqlite` in the
    current directory.
    """
    
    DEFAULT_PATH: typing.ClassVar[pathlib.Path] = pathlib.Path("features.sqlite")
    
    path: pathlib.Path | None
    """
    `None` for a store that's only kept in memory.
    """
    _connection: sqlite3.Connection | None
    _lock: threading.RLock
    """
    Serializes the use of the connection, which is shared by the threads (e.g. the widgets' commands run in other
    threads than the notebook's code).
    """
    
    def __init__(self, path: pathlib.Path | str | None = DEFAULT_PATH):
        self.path = None if path is None else pathlib.Path(path)
        self._connection = None
        self._lock = threading.RLock()
    
    @classmethod
    def cast(cls, value: FeatureStore | pathlib.Path | str | None) -> FeatureStore:
        """
        Note: `None` makes an in-memory store.
        """
        
        if isinstance(value, FeatureStore):
            return value
        return cls(value)
    
    @property
    def connection(self) -> sqlite3.Connection:
        """
        Note: Use it while holding `_lock`.
        """
        
        with self._lock:
            if self._connection is None:
                if self.path is not None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(":memory:" if self.path is None else self.path, timeout=60, check_same_thread=False)
                with connection:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS features (feature TEXT, key TEXT, value BLOB, PRIMARY KEY (feature, key))"
                    )
                self._connection = connection
            return self._connection
    
    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
    
    @staticmethod
    def file_key(path: pathlib.Path) -> str | None:
        """
        Identifies the current version of the file. `None` if it doesn't exist.
        """
        
        try:
            return f"{path}|{path.stat().st_mtime_ns}"
        except FileNotFoundError:
            return None
    
    _BOX_SEPARATOR: typing.ClassVar[str] = "|box:"
    
    @classmethod
    def _key(cls, path: pathlib.Path, box: tuple[int, int, int, int] | None) -> str | None:
        key = cls.file_key(path)
        if key is None or box is None:
            return key
        return f"{key}{cls._BOX_SEPARATOR}{",".join(str(int(value)) for value in box)}"
    
    def _read(self, feature: Feature, keys: list[str]) -> dict[str, np.ndarray | None]:
        result: dict[str, np.ndarray | None] = {}
        with self._lock:
            # Note: SQLite limits the number of query parameters
            for start in range(0, len(keys), 500):
                chunk = keys[start:start + 500]
                rows = self.connection.execute(
                    f"SELECT key, value FROM features WHERE feature = ? AND key IN ({", ".join("?" * len(chunk))})",
                    [feature.name, *chunk],
                )
                for key, value in rows:
                    # An empty value means that the feature doesn't apply to the file
                    result[key] = np.frombuffer(value, dtype=feature.dtype) if value else None
        return result
    
    def _write(self, feature: Feature, values: list[tuple[str, np.ndarray | None]]) -> None:
        with self._lock, self.connection:
            self.connection.executemany(
                "INSERT OR REPLACE INTO features (feature, key, value) VALUES (?, ?, ?)",
                [(feature.name, key, b"" if value is None else value.tobytes()) for key, value in values],
            )
    
    def compute(
        self,
        images: typing.Sequence[TaggedImage],
        features: typing.Iterable[Feature],
        *,
        boxes: typing.Sequence[tuple[int, int, int, int] | None] | None = None,
        progressbar: typing.Callable[[list[TaggedImage]], typing.Iterable[TaggedImage]] = lambda x: x,
        workers: int | None = None,
    ) -> dict[Feature, list[np.ndarray | None]]:
        """
        Computes the features of the images that aren't in the store yet, and returns those of all the images.
        
        :param boxes: If given, the features are computed for these parts of the images (`(left, top, right,
            bottom)`, `None` for the whole image), e.g. for crops used as training examples, without saving them as
            images. They're kept in the store separately from the whole images.
        :param progressbar: Wraps the list of the images whose features aren't in the store (e.g. `tqdm`).
        :param workers: The number of threads computing the features. Defaults to the number of CPUs.
        :returns: For each feature, its value for each image (`None` where it doesn't apply or failed to compute).
        """
        
        features = list(dict.fromkeys(features))
        if boxes is not None and len(boxes) != len(images):
            raise ValueError(f"Expected a box for each of the {len(images)} images, got {len(boxes)}")
        keys = [self._key(image.path, boxes[idx] if boxes is not None else None) for idx, image in enumerate(images)]
        
        result: dict[Feature, list[np.ndarray | None]] = {feature: [None] * len(images) for feature in features}
        missing: dict[int, list[Feature]] = {}
        for feature in features:
            stored = self._read(feature, [key for key in keys if key is not None])
            for idx, key in enumerate(keys):
                if key is None:
                    continue
                if key in stored:
                    result[feature][idx] = stored[key]
                else:
                    missing.setdefault(idx, []).append(feature)
        
        if not missing:
            return result
        
        def prepare(idx: int) -> tuple[ImageSource, dict[Feature, np.ndarray | None]]:
            source = ImageSource(images[idx], boxes[idx] if boxes is not None else None)
            values: dict[Feature, np.ndarray | None] = {}
            for feature in missing[idx]:
                if feature.batch_size is not None:
                    continue
                try:
                    values[feature] = feature.compute(source)
                except Exception as e:
                    logger.warning(f"Failed to compute the {feature.label} of {source.path}: {type(e).__name__}: {e}")
            for size in {feature.frame_size for feature in missing[idx] if feature.batch_size is not None}:
                try:
                    # Decoded here, in parallel, rather than in the main thread
                    source.frame_of(size)
                except Exception as e:
                    logger.warning(f"Failed to read {source.path}: {type(e).__name__}: {e}")
                    break
            # Note: Only the downscaled frames are kept until the batched features are computed
            source.release_pixels()
            return source, values
        
        todo = list(missing)
        # Note: Usually a single index, but a dataset may hold the same file twice
        indices_by_key: dict[str, list[int]] = {}
        for idx in todo:
            indices_by_key.setdefault(keys[idx], []).append(idx)
        batched = [feature for feature in features if feature.batch_size is not None]
        # The features computed together (see `Feature.joint_key`)
        groups: dict[typing.Hashable, list[Feature]] = {}
        for feature in batched:
            groups.setdefault(feature if feature.joint_key is None else ("joint", feature.joint_key), []).append(feature)
        chunk_size = max([64, *(feature.batch_size for feature in batched)])
        chunks = [todo[start:start + chunk_size] for start in range(0, len(todo), chunk_size)]
        bar = iter(progressbar([images[idx] for idx in todo]))
        
        with concurrent.futures.ThreadPoolExecutor(workers) as executor:
            submit = lambda chunk: [executor.submit(prepare, idx) for idx in chunk]
            pending = submit(chunks[0])
            for chunk_idx, chunk in enumerate(chunks):
                prepared = [future.result() for future in pending]
                # Note: The next chunk is decoded while the batched features of this one are computed
                if chunk_idx + 1 < len(chunks):
                    pending = submit(chunks[chunk_idx + 1])
                
                computed: dict[Feature, list[tuple[str, np.ndarray | None]]] = {feature: [] for feature in features}
                for idx, (_, values) in zip(chunk, prepared):
                    for feature, value in values.items():
                        computed[feature].append((keys[idx], value))
                
                for group in groups.values():
                    lead = group[0]
                    assert lead.batch_size is not None
                    positions = [
                        pos for pos, idx in enumerate(chunk)
                        if any(feature in missing[idx] for feature in group) and prepared[pos][0].has_frame(lead.frame_size)
                    ]
                    for start in range(0, len(positions), lead.batch_size):
                        part = positions[start:start + lead.batch_size]
                        sources = [prepared[pos][0] for pos in part]
                        try:
                            values = lead.compute_joint(group, sources) if len(group) > 1 else {lead: lead.compute_batch(sources)}
                        except Exception as e:
                            labels = ", ".join(feature.label for feature in group)
                            logger.opt(exception=True).warning(f"Failed to compute the {labels} of {len(part)} images: {type(e).__name__}: {e}")
                            continue
                        for feature, feature_values in values.items():
                            for pos, value in zip(part, feature_values):
                                # Note: The other features of the group may be in the store already
                                if feature in missing[chunk[pos]]:
                                    computed[feature].append((keys[chunk[pos]], value))
                
                for feature, values in computed.items():
                    normalized = [
                        (key, None if value is None else np.ascontiguousarray(value, dtype=feature.dtype).ravel())
                        for key, value in values
                    ]
                    # Note: Failures aren't stored, in case they're transient
                    self._write(feature, normalized)
                    for key, value in normalized:
                        for idx in indices_by_key[key]:
                            result[feature][idx] = value
                
                for _ in chunk:
                    next(bar, None)
        
        # Lets the progress bar finish
        for _ in bar:
            pass
        
        return result
    
    def count(self) -> int:
        with self._lock:
            return self.connection.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    
    def prune(self) -> int:
        """
        Removes the features of the files that were changed or removed since.
        
        :returns: How many values were removed.
        """
        
        with self._lock:
            return self._prune()
    
    def _prune(self) -> int:
        keys = [key for key, in self.connection.execute("SELECT DISTINCT key FROM features")]
        
        def is_stale(key: str) -> bool:
            # Note: The keys of the parts of images (see `compute`) start with the file's
            file_key = key.partition(self._BOX_SEPARATOR)[0]
            return self.file_key(pathlib.Path(file_key.rpartition("|")[0])) != file_key
        
        stale = [key for key in keys if is_stale(key)]
        removed = 0
        with self.connection:
            for start in range(0, len(stale), 500):
                chunk = stale[start:start + 500]
                removed += self.connection.execute(
                    f"DELETE FROM features WHERE key IN ({", ".join("?" * len(chunk))})",
                    chunk,
                ).rowcount
        self.connection.execute("VACUUM")
        return removed
    
    def clear(self, feature: Feature | None = None) -> None:
        """
        Removes all the values (or only those of `feature`).
        """
        
        with self._lock:
            with self.connection:
                if feature is None:
                    self.connection.execute("DELETE FROM features")
                else:
                    self.connection.execute("DELETE FROM features WHERE feature = ?", [feature.name])
            self.connection.execute("VACUUM")
    
    def __repr__(self) -> str:
        if self.path is None:
            return f"<FeatureStore in memory, {self.count()} values>"
        
        size = self.path.stat().st_size if self.path.is_file() else 0
        return f"<FeatureStore at {self.path}, {self.count()} values, {size / 2**20:,.1f} MiB>"


__all__ = [
    "Metric",
    "ImageSource",
    "Feature",
    "FileHash",
    "PixelHash",
    "PerceptualHash",
    "PhotoDNAHash",
    "FeatureStore",
]

import typing
import pathlib
import os
import hashlib
import datetime
import threading
import shutil
import inspect
import warnings

from attrs import define
from loguru import logger

from sd_toolkit.config import Config


_MIME_SUFFIXES: typing.Final[dict[str, str]] = {"image/jpeg": ".jpg", "image/png": ".png"}
_SUFFIX_MIMES: typing.Final[dict[str, str]] = {suffix: mime for mime, suffix in _MIME_SUFFIXES.items()}
_LAST_PRUNED_FILE: typing.Final[str] = "last_pruned"
_AUTO_PRUNE_INTERVAL: typing.Final[datetime.timedelta] = datetime.timedelta(days=1)


@define
class CacheStats:
    count: int
    total_size: int
    """
    In bytes.
    """


class ThumbnailCache:
    """
    The on-disk cache of the thumbnails shown by the widgets (in `Config.thumbnail_cache_dir`), shared by all
    the datasets and kernels. Get it with `ThumbnailCache.get()`.
    
    The modification time of a thumbnail is updated whenever it's used, so pruning removes the least recently
    used ones. Pruning happens automatically (in the background, at most once a day) according to
    `Config.thumbnail_cache_max_age` and `Config.thumbnail_cache_max_size`, and can be done manually with `prune`.
    
    TODO: Maybe keep a cache per project (e.g. next to the dataset's checkpoints) instead of a global one?
        It would be easier to keep track of and clean up, but it'd have to be configured somewhere.
    """
    
    _instance: typing.ClassVar[ThumbnailCache | None] = None
    
    root: pathlib.Path | None
    """
    `None` if the cache is disabled.
    """
    _auto_prune_checked: bool
    
    def __init__(self, root: pathlib.Path | None):
        caller = inspect.currentframe().f_back
        if caller is None or pathlib.Path(caller.f_code.co_filename) != pathlib.Path(__file__):
            warnings.warn(
                "ThumbnailCache shouldn't be constructed directly, use ThumbnailCache.get() instead",
                stacklevel=2,
            )

        self.root = root
        self._auto_prune_checked = False
    
    @staticmethod
    def get() -> ThumbnailCache:
        root = Config.get().thumbnail_cache_dir
        if ThumbnailCache._instance is None or ThumbnailCache._instance.root != root:
            ThumbnailCache._instance = ThumbnailCache(root)
        return ThumbnailCache._instance
    
    def _file(self, key: str, size: int) -> pathlib.Path | None:
        if self.root is None:
            return None
        
        digest = hashlib.sha256(f"{key}|{size}".encode()).hexdigest()
        # Note: Split into subdirectories, so that no single directory gets too large
        return self.root / digest[:2] / digest[2:32]
    
    def read(self, key: str, size: int) -> tuple[str, bytes] | None:
        """
        :param key: Identifies the version of the image (see `widgets.viewer.image_key`).
        :returns: The mime type and the data of the thumbnail, or `None` if it isn't cached.
        """
        
        file = self._file(key, size)
        if file is None:
            return None
        
        self._maybe_auto_prune()
        
        for suffix, mime in _SUFFIX_MIMES.items():
            path = file.with_suffix(suffix)
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                continue
            
            try:
                # Marks it as recently used
                path.touch()
            except OSError:
                pass
            return mime, data
        
        return None
    
    def write(self, key: str, size: int, mime: str, data: bytes) -> None:
        file = self._file(key, size)
        if file is None:
            return
        
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            # Written under a temporary name first, so that other kernels never read a partial file
            tmp_file = file.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp_file.write_bytes(data)
            tmp_file.replace(file.with_suffix(_MIME_SUFFIXES[mime]))
        except OSError:
            logger.opt(exception=True).warning(f"Failed to cache a thumbnail in {file}")
    
    def _entries(self) -> list[tuple[pathlib.Path, os.stat_result]]:
        if self.root is None or not self.root.is_dir():
            return []
        
        result: list[tuple[pathlib.Path, os.stat_result]] = []
        for path in self.root.glob("*/*"):
            if path.suffix not in _SUFFIX_MIMES:
                continue
            try:
                result.append((path, path.stat()))
            except FileNotFoundError:
                # Pruned by another kernel in the meantime
                pass
        return result
    
    def stats(self) -> CacheStats:
        """
        Note: Goes through the whole cache, which may take a moment if it's large.
        """
        
        entries = self._entries()
        return CacheStats(count=len(entries), total_size=sum(stat.st_size for _, stat in entries))
    
    def prune(
        self,
        *,
        max_age: datetime.timedelta | None = None,
        max_size: int | None = None,
        dry_run: bool = False,
    ) -> CacheStats:
        """
        Removes the thumbnails that weren't used for longer than `max_age`, and then the least recently used ones
        until the cache fits into `max_size` bytes.
        
        :returns: What was (or, with `dry_run`, would be) removed.
        """
        
        entries = sorted(self._entries(), key=lambda entry: entry[1].st_mtime, reverse=True)
        
        removed: list[tuple[pathlib.Path, os.stat_result]] = []
        if max_age is not None:
            cutoff = (datetime.datetime.now() - max_age).timestamp()
            while entries and entries[-1][1].st_mtime < cutoff:
                removed.append(entries.pop())
        
        if max_size is not None:
            total = sum(stat.st_size for _, stat in entries)
            while entries and total > max_size:
                entry = entries.pop()
                total -= entry[1].st_size
                removed.append(entry)
        
        if not dry_run:
            for path, _ in removed:
                path.unlink(missing_ok=True)
            self._remove_empty_dirs()
        
        return CacheStats(count=len(removed), total_size=sum(stat.st_size for _, stat in removed))
    
    def clear(self) -> None:
        """
        Removes all the thumbnails.
        """
        
        if self.root is None or not self.root.is_dir():
            return
        
        for path in self.root.iterdir():
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
    
    def _remove_empty_dirs(self) -> None:
        if self.root is None or not self.root.is_dir():
            return
        
        for path in self.root.iterdir():
            if path.is_dir():
                try:
                    path.rmdir()
                except OSError:
                    # Not empty
                    pass
    
    def _maybe_auto_prune(self) -> None:
        if self._auto_prune_checked or self.root is None:
            return
        self._auto_prune_checked = True
        
        config = Config.get()
        max_age, max_size = config.thumbnail_cache_max_age, config.thumbnail_cache_max_size
        if max_age is None and max_size is None:
            return
        
        marker = self.root / _LAST_PRUNED_FILE
        try:
            last_pruned = datetime.datetime.fromtimestamp(marker.stat().st_mtime)
        except FileNotFoundError:
            last_pruned = None
        if last_pruned is not None and datetime.datetime.now() - last_pruned < _AUTO_PRUNE_INTERVAL:
            return
        
        def prune() -> None:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                marker.touch()
                removed = self.prune(max_age=max_age, max_size=max_size)
                if removed.count:
                    logger.info(f"Pruned {removed.count} thumbnails ({removed.total_size / 2**20:,.1f} MiB) from {self.root}")
            except Exception:
                logger.opt(exception=True).warning(f"Failed to prune the thumbnail cache in {self.root}")
        
        # Note: In the background, since going through a large cache takes a while
        threading.Thread(target=prune, name="thumbnail cache pruning", daemon=True).start()
    
    def __repr__(self) -> str:
        if self.root is None:
            return "ThumbnailCache(disabled)"
        
        stats = self.stats()
        return f"ThumbnailCache({str(self.root)!r}, {stats.count} thumbnails, {stats.total_size / 2**20:,.1f} MiB)"


__all__ = [
    "CacheStats",
    "ThumbnailCache",
]

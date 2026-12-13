import typing
import pathlib
import copy
import shutil
import collections
import math
import itertools
import contextlib
import functools
import weakref

from loguru import logger
from attrs import define, field
import rich.console
from PIL import Image

from sd_toolkit.tags import Tags, TagsLike, Tag, TagLike
from sd_toolkit.naming_strategy import NamingStrategy, DefaultNaming
from sd_toolkit.storage import CBOR_CONVERTER, save, load
from sd_toolkit.metadata import MetadataUpdate
from sd_toolkit.image import TaggedImage, img_derived_from, img_crop_box, img_frame_idx, img_resized
from sd_toolkit.roots import Root, RawRoot, GalleryDLRoot, MutableRoot, img_gallery_dl_post
from sd_toolkit.masks import Mask, MaskStore
from sd_toolkit import media
if typing.TYPE_CHECKING:
    from sd_toolkit.widgets.viewer import InfoFunc
    from sd_toolkit.diff import DatasetDiff
    from sd_toolkit.widgets import PreviewWidget


@define(repr=False, init=False, eq=False)
class Dataset(typing.Sequence[TaggedImage]):
    """
    A list of tagged images, loaded from one or more roots (see `Root`), plus the masks attached to them
    (see `Mask`).
    
    Some roots (see `MutableRoot`) can hold new images, made from the other images of the dataset
    (e.g. edited copies or crops). When a new image enters the dataset, it's placed right after the image
    it was made from (and its other new images). It doesn't inherit anything from it (neither the tags nor
    the metadata): new images start untagged (see `inherit_tags` and `inherit_masks` for adding the parents' ones).
    The dataset is the source of truth for which new images exist (loading a mutable root doesn't load any).
    
    Besides regular images, a dataset can hold videos and ugoiras (see `TaggedImage.media_kind`). The methods
    working with the pixels (e.g. masks, crops, resizing) only support regular images, extract the frames first
    (see `extract_frame`).
    """
    
    roots: list[Root]
    # Note: cannot realistically be a nanotable.Table, because the tags need to be mutable without an explicit `rekey`.
    contents: list[TaggedImage]
    masks: dict[pathlib.Path, list[Mask]]
    """
    The masks attached to each image, by its path.
    """
    mask_store: MaskStore | None
    _base: weakref.ref[Dataset] | None = field(default=None)
    """
    For views (see `view`): the dataset this one is a view of. New images and masks added to a view are
    added to its base as well.
    """
    
    CHECKPOINT_VERSION: typing.ClassVar[int] = 1
    """
    The version of the checkpoint format. Checkpoints without a version are version 0.
    Older checkpoints are converted when loaded (see `_CHECKPOINT_MIGRATIONS`).
    """
    
    def __init__(
        self,
        *roots: Root,
        masks: MaskStore | pathlib.Path | str | None = None,
        checkpoint: pathlib.Path | str | None = None,
        checkpoint_overwrite: bool = False,
        checkpoint_test: bool = False,
        checkpoint_diff: bool = False,
    ):
        """
        Loads a dataset from the given roots. With no roots, creates an empty dataset.
        
        :param masks: The directory to store the masks in (see `MaskStore`). Masks can't be added without one.
        :param checkpoint: If specified, the dataset is loaded from this checkpoint file instead of the roots
            (if the file exists), or saved to it after loading. See `checkpoint` (the `checkpoint_*` parameters
            are the same as its parameters). The roots and the mask store saved in the checkpoint take
            precedence over the specified ones.
        """
        
        self.__attrs_init__(
            roots=list(roots),
            contents=[],
            masks={},
            mask_store=MaskStore.cast(masks),
        )
        
        if checkpoint is not None:
            checkpoint = pathlib.Path(checkpoint)
            
            if checkpoint.exists() and not checkpoint_overwrite and not checkpoint_test:
                saved = self._read_checkpoint(checkpoint)
                if roots and saved.roots != self.roots:
                    logger.warning(
                        f"The roots saved in {checkpoint} are different from the specified ones, loading the checkpoint anyway. "
                        f"Saved roots: {saved.roots!r}, specified roots: {self.roots!r}"
                    )
                self._assign_from(saved)
                return
        
        self._load_roots()
        
        if checkpoint is not None:
            self.checkpoint(checkpoint, overwrite=checkpoint_overwrite, test=checkpoint_test, diff=checkpoint_diff)
    
    @classmethod
    def from_contents(
        cls,
        roots: typing.Iterable[Root],
        contents: typing.Iterable[TaggedImage],
        *,
        masks: typing.Mapping[pathlib.Path, typing.Iterable[Mask]] | None = None,
        mask_store: MaskStore | pathlib.Path | str | None = None,
    ) -> Dataset:
        """
        Creates a dataset from its fields directly (without loading anything).
        """
        
        result = cls.__new__(cls)
        result.__attrs_init__(
            roots=list(roots),
            contents=list(contents),
            masks={path: list(image_masks) for path, image_masks in (masks or {}).items()},
            mask_store=MaskStore.cast(mask_store),
        )
        result._bind_masks()
        return result
    
    def _load_roots(self) -> None:
        images = [image for root in self.roots for image in root.load()]
        logger.info(f"Loaded a dataset of {len(images)} images")
        
        self.contents = [image for image in images if not image.derived_from]
        # Shorter chains first, so that the parents are always placed before their new images
        for image in sorted((image for image in images if image.derived_from), key=lambda image: len(image.derived_from)):
            self._insert_new(image)
    
    # New images
    
    def mutable_root(self, origin: str | None = None) -> MutableRoot:
        """
        :param origin: The name of the root. If `None`, the first mutable root is used.
        :returns: The root to store new images in.
        """
        
        for root in self.roots:
            if root.is_mutable and (origin is None or root.name == origin):
                assert isinstance(root, MutableRoot)
                return root
        
        if origin is None:
            raise ValueError(f"{self!r} has no mutable root (see `MutableRoot`)")
        raise ValueError(f"{self!r} has no mutable root named {origin!r}")
    
    def has_mutable_root(self, origin: str | None = None) -> bool:
        return any(root.is_mutable and (origin is None or root.name == origin) for root in self.roots)
    
    def _root_of(self, path: pathlib.Path) -> MutableRoot:
        for root in self.roots:
            if isinstance(root, MutableRoot) and path.is_relative_to(root.path):
                return root
        raise ValueError(f"{path} is not in any mutable root")
    
    def _find(self, path: pathlib.Path) -> TaggedImage | None:
        found = [image for image in self.contents if image.path == path]
        if len(found) > 1:
            raise ValueError(f"{path} is in {self!r} {len(found)} times")
        return found[0] if found else None
    
    def _insert_new(self, image: TaggedImage) -> TaggedImage:
        """
        Places a new image after its closest ancestor in the dataset (and the ancestor's other new images).
        Images without ancestors in the dataset go to the end.
        If an image with the same path is in the dataset already, that one is returned instead.
        """
        
        existing = self._find(image.path)
        if existing is not None:
            return existing
        
        positions = {other.path: idx for idx, other in enumerate(self.contents)}
        
        for ancestor in reversed(image.derived_from):
            idx = positions.get(ancestor)
            if idx is None:
                continue
            
            idx += 1
            # Skip the ancestor's other new images, but not the ones made from this image (if it's re-added)
            while (
                idx < len(self.contents) and
                ancestor in self.contents[idx].derived_from and
                image.path not in self.contents[idx].derived_from
            ):
                idx += 1
            
            self.contents.insert(idx, image)
            return image
        
        self.contents.append(image)
        return image
    
    def _attach(self, image: TaggedImage) -> TaggedImage:
        base = self._base() if self._base is not None else None
        if base is not None:
            image = base._attach(image)
        
        return self._insert_new(image)
    
    def _detach(self, image: TaggedImage) -> None:
        base = self._base() if self._base is not None else None
        if base is not None:
            base._detach(image)
        
        self.contents = [other for other in self.contents if other.path != image.path]
        self.masks.pop(image.path, None)
    
    def attach_new_image(
        self,
        parent: TaggedImage,
        path: pathlib.Path,
        *,
        metadata: typing.Iterable[MetadataUpdate] = (),
    ) -> TaggedImage:
        """
        Adds an existing new image made from `parent` (e.g. in an earlier session) to the dataset, untagged.
        If it's in the dataset already, that image is returned instead. The file must be in a mutable root.
        
        :param metadata: The image's metadata (besides `img_derived_from`).
        """
        
        image = TaggedImage(
            path=path,
            tags=Tags(),
        ).apply_metadata(
            img_derived_from.set((*parent.derived_from, parent.path)),
            *metadata,
        )
        
        return self._attach(self._root_of(path).record(image))
    
    def add_new_image(
        self,
        parent: TaggedImage,
        write: typing.Callable[[pathlib.Path], None],
        *,
        label: str = "edit",
        suffix: str | None = None,
        key: str | None = None,
        origin: str | None = None,
        metadata: typing.Iterable[MetadataUpdate] = (),
    ) -> TaggedImage:
        """
        Creates a new image made from `parent`, stores it in a mutable root, and adds it to the dataset.
        The new image is untagged.
        
        :param write: Called with the new image's path, must write the file.
        :param label: Used in the new file's name.
        :param suffix: The new file's extension. Defaults to the parent's one.
        :param key: If specified, the image's path is determined by it (and the parent's path), and if such an
            image exists already, it's reused (without calling `write`). Meant for reproducible images, like crops.
        :param origin: The name of the root to store the image in. See `mutable_root`.
        :param metadata: The new image's metadata (besides `img_derived_from`).
        """
        
        root = self.mutable_root(origin)
        path = root.new_path(parent, label, suffix=suffix, key=key)
        
        if key is None or not path.is_file():
            write(path)
            if not path.is_file():
                raise RuntimeError(f"`write` did not create {path}")
        
        return self.attach_new_image(parent, path, metadata=metadata)
    
    def copy_for_edit(
        self,
        parent: TaggedImage,
        *,
        open_editor: bool = True,
        suffix: str | None = None,
        origin: str | None = None,
    ) -> TaggedImage:
        """
        Creates a copy of `parent` and (by default) opens it in the image editor (see `Config.image_editor_command`).
        
        :param suffix: The format to save the copy in (e.g. `".png"`). Defaults to the parent's format.
        :param origin: The name of the root to store the copy in. See `mutable_root`.
        """
        
        # TODO: Save the edits as layered `.kra`/`.ora` documents (and read `mergedimage.png` from them)?
        
        def _write(path: pathlib.Path) -> None:
            if path.suffix.lower() == parent.path.suffix.lower():
                shutil.copyfile(parent.path, path)
                return
            
            with media.open_image(parent.path) as opened:
                opened.save(path)
        
        image = self.add_new_image(parent, _write, label="edit", suffix=suffix, origin=origin)
        
        if open_editor:
            image.open_editor()
        
        return image
    
    @staticmethod
    def _check_still(image: TaggedImage, action: str) -> None:
        if image.media_kind != "image":
            raise ValueError(f"Cannot {action} {image.path}, it's a {image.media_kind} (extract a frame first, see `extract_frame`)")
    
    def crop(
        self,
        parent: TaggedImage,
        box: tuple[int, int, int, int],
        *,
        origin: str | None = None,
    ) -> TaggedImage:
        """
        Creates a cropped copy of `parent` (or reuses the existing one with the same box).
        
        :param box: The crop rectangle, as `(left, top, right, bottom)` in pixels.
            Must lie within the image. Recorded in the `img_crop_box` metadata field.
        :param origin: The name of the root to store the crop in. See `mutable_root`.
        """
        
        self._check_still(parent, "crop")
        
        box = tuple(int(x) for x in box)
        left, top, right, bottom = box
        
        def _write(path: pathlib.Path) -> None:
            with media.open_image(parent.path) as opened:
                if not (0 <= left < right <= opened.width and 0 <= top < bottom <= opened.height):
                    raise ValueError(f"Invalid crop box {box} for an image of size {opened.size}")
                opened.crop(box).save(path)
        
        return self.add_new_image(
            parent,
            _write,
            label="crop",
            key=f"crop{box}",
            origin=origin,
            metadata=[img_crop_box.set(box)],
        )
    
    def extract_frame(
        self,
        parent: TaggedImage,
        idx: int,
        *,
        origin: str | None = None,
    ) -> TaggedImage:
        """
        Saves a frame of an animated image, video or ugoira as a new (still) image (or reuses the existing one).
        
        :param idx: The index of the frame (see `TaggedImage.frame_count`). Recorded in the `img_frame_idx`
            metadata field.
        :param origin: The name of the root to store the frame in. See `mutable_root`.
        """
        
        idx = int(idx)
        
        def _write(path: pathlib.Path) -> None:
            media.read_frame(parent.path, idx).save(path)
        
        return self.add_new_image(
            parent,
            _write,
            label="frame",
            suffix=".png",
            key=f"frame{idx}",
            origin=origin,
            metadata=[img_frame_idx.set(idx)],
        )
    
    def extract_frames(
        self,
        parent: TaggedImage,
        indices: typing.Iterable[int] | None = None,
        *,
        step: int = 1,
        origin: str | None = None,
    ) -> list[TaggedImage]:
        """
        Saves several frames at once, see `extract_frame`.
        
        :param indices: The frames to save. Defaults to every `step`-th frame.
        """
        
        if indices is None:
            indices = range(0, parent.frame_count(), step)
        
        return [self.extract_frame(parent, idx, origin=origin) for idx in indices]
    
    def resize(
        self,
        parent: TaggedImage,
        size: tuple[int, int],
        *,
        resample: Image.Resampling = Image.Resampling.LANCZOS,
        origin: str | None = None,
    ) -> TaggedImage:
        """
        Creates a resized copy of `parent` (or reuses the existing one with the same size). The copy is marked
        with the `img_resized` metadata field, so that masks can be mapped onto it (see `inherit_masks`).
        
        :param size: The new `(width, height)`.
        :param origin: The name of the root to store the copy in. See `mutable_root`.
        """
        
        self._check_still(parent, "resize")
        
        size = (int(size[0]), int(size[1]))
        
        def _write(path: pathlib.Path) -> None:
            try:
                with media.open_image(parent.path) as opened:
                    if getattr(opened, "n_frames", 1) > 1:
                        raise ValueError(f"Cannot resize the animated image {parent.path} (extract a frame first, see `extract_frame`)")
                    # Note: the default quality of the lossy formats is too low for training data
                    opened.resize(size, resample).save(path, quality=95)
            except Exception as e:
                raise RuntimeError(f"Failed to resize {parent.path}") from e
        
        return self.add_new_image(
            parent,
            _write,
            label="resized",
            key=f"resize{size}",
            origin=origin,
            metadata=[img_resized.set(True)],
        )
    
    def downscale_all(
        self,
        *,
        max_side: int | None = None,
        max_pixels: int | None = None,
        replace: bool = True,
        inherit: bool = True,
        resample: Image.Resampling = Image.Resampling.LANCZOS,
        origin: str | None = None,
    ) -> list[TaggedImage]:
        """
        Makes downscaled copies (see `resize`) of the images exceeding the limits, keeping the aspect ratio.
        Animated images, videos and ugoiras are skipped.
        
        :param max_side: The maximum width and height.
        :param max_pixels: The maximum width × height.
        :param replace: Whether to remove the original images from the dataset (as with `filter`). They're kept in
            the copies' chains (`img_derived_from`).
        :param inherit: Whether to copy the originals' tags and masks to the copies (see `inherit_tags` and
            `inherit_masks`). Without it, the copies start untagged, like all new images.
        :returns: The copies.
        """
        
        if max_side is None and max_pixels is None:
            raise TypeError("Specify `max_side` and/or `max_pixels`")
        
        result: list[TaggedImage] = []
        replaced: set[pathlib.Path] = set()
        
        for image in list(self.contents):
            if image.is_animated():
                continue
            
            width, height = image.size()
            scale = 1.0
            if max_side is not None:
                scale = min(scale, max_side / max(width, height))
            if max_pixels is not None:
                scale = min(scale, math.sqrt(max_pixels / (width * height)))
            if scale >= 1:
                continue
            
            resized = self.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))), resample=resample, origin=origin)
            if inherit:
                resized.inherit_tags(self, image)
                self.inherit_masks_of(resized, image)
            
            result.append(resized)
            replaced.add(image.path)
        
        if replace:
            self.filter(lambda image: image.path not in replaced)
        
        logger.info(f"Downscaled {len(result)} images")
        
        return result
    
    def prune_new_images(
        self,
        *checkpoints: pathlib.Path | str,
        saved_crops: typing.Iterable[pathlib.Path | str] = (),
        saved_edits: typing.Iterable[pathlib.Path | str] = (),
        saved_frames: typing.Iterable[pathlib.Path | str] = (),
        wildcard: bool = True,
        dry_run: bool = False,
    ) -> list[pathlib.Path]:
        """
        Deletes the files in the dataset's mutable roots that aren't used by this dataset, the given checkpoints,
        or the saved states of the given new-image widgets (see `NewImagesWidget`), and removes them from the
        provenance files. The images that the used ones were made from are kept too.
        
        Make sure to list all the checkpoints and saved states that use the roots (e.g. of other notebooks sharing
        them), the images used only by the others are deleted otherwise.
        
        :param checkpoints: The paths of the dataset checkpoints. With `wildcard`, can be glob patterns
            (e.g. `"checkpoints/*.bin"`).
        :param saved_crops: The paths of the `SavedCrops` files (also glob patterns, with `wildcard`).
        :param saved_edits: The paths of the `SavedEdits` files.
        :param saved_frames: The paths of the `SavedFrames` files.
        :param wildcard: Whether to expand the glob patterns in the paths. A pattern matching nothing is an error.
        :param dry_run: Only log the files that would be deleted.
        :returns: The deleted files (or the ones that would be deleted).
        """
        
        from sd_toolkit.widgets.crop import SavedCrops
        from sd_toolkit.widgets.image_edit import SavedEdits
        from sd_toolkit.widgets.frames import SavedFrames
        
        roots = [root for root in self.roots if isinstance(root, MutableRoot)]
        if not roots:
            raise ValueError(f"{self!r} has no mutable root (see `MutableRoot`)")
        
        used_images = list(self.contents)
        for path in _expand_paths(checkpoints, wildcard=wildcard):
            used_images.extend(self._read_checkpoint(path).contents)
        
        used = {path for image in used_images for path in (image.path, *image.derived_from)}
        
        for path in _expand_paths(saved_edits, wildcard=wildcard):
            used.update(SavedEdits.load_or_create(path).all_edits())
        
        # Crops and frames are recorded by their parameters, their paths are deterministic (see `MutableRoot.new_path`)
        keyed: list[tuple[pathlib.Path, str, str, str | None]] = []
        for path in _expand_paths(saved_crops, wildcard=wildcard):
            saved = SavedCrops.load_or_create(path)
            keyed.extend((parent, "crop", f"crop{box}", None) for parent in saved.parents() for box in saved.boxes_of(parent))
        for path in _expand_paths(saved_frames, wildcard=wildcard):
            saved = SavedFrames.load_or_create(path)
            keyed.extend((parent, "frame", f"frame{idx}", ".png") for parent in saved.parents() for idx in saved.frames_of(parent))
        for root in roots:
            used.update(root.new_path(parent, label, key=key, suffix=suffix) for parent, label, key, suffix in keyed)
        
        unused: list[pathlib.Path] = []
        for root in roots:
            for file in root.files():
                if file in used:
                    continue
                
                unused.append(file)
                if dry_run:
                    logger.info(f"Would delete the unused new image {file}")
                else:
                    logger.debug(f"Deleting the unused new image {file}")
                    root.forget(file)
        
        logger.info(f"{"Would delete" if dry_run else "Deleted"} {len(unused)} unused new images")
        
        return unused
    
    def remove_new_image(self, image: TaggedImage, *, delete_file: bool = True) -> None:
        """
        Removes a new image from the dataset (and its base, for views) and from its root, along with its masks.
        The images made from it are kept.
        
        :param delete_file: Whether to also delete the file.
        """
        
        self._root_of(image.path).forget(image.path, delete_file=delete_file)
        self._detach(image)
    
    def children_of(self, image: TaggedImage | pathlib.Path) -> list[TaggedImage]:
        """
        :returns: The images of the dataset made directly from `image`.
        
        .. Note::
            Goes through the whole dataset, use `children_map` for many images.
        """
        
        path = image.path if isinstance(image, TaggedImage) else image
        return [other for other in self.contents if other.parent() == path]
    
    def children_map(self) -> dict[pathlib.Path, list[TaggedImage]]:
        """
        :returns: The images of the dataset made directly from each image (by its path). Images without
            children are omitted.
        """
        
        result: dict[pathlib.Path, list[TaggedImage]] = {}
        for image in self.contents:
            if (parent := image.parent()) is not None:
                result.setdefault(parent, []).append(image)
        return result
    
    # Masks
    
    def _bind_masks(self) -> None:
        if self.mask_store is None:
            return
        
        for image_masks in self.masks.values():
            for mask in image_masks:
                mask._attach(self.mask_store)
    
    def masks_of(self, image: TaggedImage | pathlib.Path) -> list[Mask]:
        path = image.path if isinstance(image, TaggedImage) else image
        return list(self.masks.get(path, ()))
    
    def add_mask(self, image: TaggedImage, mask: Mask) -> Mask:
        """
        Attaches a mask to an image of the dataset (and saves it to the dataset's mask store).
        The mask must have the same size as the image.
        """
        
        if self.mask_store is None:
            raise ValueError(f"{self!r} has no mask store, specify `masks` when creating it")
        
        self._check_still(image, "add masks to")
        
        if mask.size != (size := image.size()):
            raise ValueError(f"Mask size {mask.size} doesn't match the image size {size}")
        
        base = self._base() if self._base is not None else None
        if base is not None:
            base.add_mask(image, mask)
        
        mask._attach(self.mask_store)
        
        image_masks = self.masks.setdefault(image.path, [])
        if not any(other is mask for other in image_masks):
            image_masks.append(mask)
        
        return mask
    
    def remove_mask(self, image: TaggedImage | pathlib.Path, mask: Mask) -> None:
        path = image.path if isinstance(image, TaggedImage) else image
        
        base = self._base() if self._base is not None else None
        if base is not None:
            base.remove_mask(path, mask)
        
        image_masks = [other for other in self.masks.get(path, ()) if other is not mask]
        if image_masks:
            self.masks[path] = image_masks
        else:
            self.masks.pop(path, None)
    
    def inherit_tags(
        self,
        parent: int | typing.Literal["all"] = 0,
        *,
        confidence: float | None = None,
        origin: str | None = None,
        where: typing.Callable[[TaggedImage], bool] | None = None,
    ) -> typing.Self:
        """
        `TaggedImage.inherit_tags` for all the new images of the dataset (the ones whose parent is missing from
        the dataset are skipped). The images closer to the originals go first, so that the inherited tags pass
        down the chains.
        
        :param where: If specified, only the images it returns `True` for inherit the tags.
        """
        
        for image in self._new_images_in_order(where):
            try:
                image.inherit_tags(self, parent, confidence=confidence, origin=origin)
            except ValueError as e:
                logger.debug(f"Not inheriting the tags of {image.path}: {e}")
        
        return self
    
    def inherit_masks_of(
        self,
        image: TaggedImage,
        parent: int | TaggedImage | typing.Literal["all"] = 0,
        *,
        select: typing.Callable[[Mask], bool] | None = None,
    ) -> list[Mask]:
        """
        Copies the masks of an image `image` was made from (chosen as in `TaggedImage.inherit_tags`) onto it.
        The masks are mapped through the chain: cropped for crops, scaled for resized copies (see `resize`),
        and kept as-is for same-size edits and frames. Edits of a different size are an error. The images
        between the parent and `image` must be in the dataset. Masks `image` has already are skipped.
        
        :param select: If specified, only the masks it returns `True` for are copied.
        :returns: The added masks.
        """
        
        added: list[Mask] = []
        
        for source in image._resolve_parents(self, parent):
            for mask in self.masks_of(source):
                if select is not None and not select(mask):
                    continue
                
                mapped = self._map_mask(mask, source, image)
                if mapped in self.masks_of(image):
                    continue
                
                added.append(self.add_mask(image, mapped))
        
        return added
    
    def inherit_masks(
        self,
        parent: int | typing.Literal["all"] = 0,
        *,
        select: typing.Callable[[Mask], bool] | None = None,
        where: typing.Callable[[TaggedImage], bool] | None = None,
    ) -> typing.Self:
        """
        `inherit_masks_of` for all the new images of the dataset. The images whose masks can't be mapped (or whose
        parent is missing from the dataset) are skipped. The images closer to the originals go first, so that
        the inherited masks pass down the chains.
        
        :param where: If specified, only the images it returns `True` for inherit the masks.
        """
        
        for image in self._new_images_in_order(where):
            if image.media_kind != "image":
                continue
            
            try:
                self.inherit_masks_of(image, parent, select=select)
            except ValueError as e:
                logger.warning(f"Not inheriting the masks of {image.path}: {e}")
        
        return self
    
    def _new_images_in_order(self, where: typing.Callable[[TaggedImage], bool] | None) -> list[TaggedImage]:
        return sorted(
            (image for image in self.contents if image.derived_from and (where is None or where(image))),
            key=lambda image: len(image.derived_from),
        )
    
    def _map_mask(self, mask: Mask, source: TaggedImage, image: TaggedImage) -> Mask:
        chain = (*image.derived_from, image.path)
        current = mask.image
        
        for path in chain[chain.index(source.path) + 1:]:
            step = image if path == image.path else self._find(path)
            if step is None:
                raise ValueError(f"Cannot map the masks of {source.path} onto {image.path}: {path} isn't in the dataset")
            
            size = step.size()
            if (box := img_crop_box.of(step)) is not None:
                current = current.crop(box)
            elif img_resized.of(step):
                current = current.resize(size, Image.Resampling.BILINEAR)
            elif current.size != size:
                raise ValueError(f"Cannot map the masks of {source.path} onto {image.path}: {path} is an edit of a different size")
        
        return Mask(current, tags=mask.tags)
    
    def prune_masks(
        self,
        *checkpoints: pathlib.Path | str,
        saved_masks: typing.Iterable[pathlib.Path | str] = (),
        wildcard: bool = True,
        dry_run: bool = False,
    ) -> list[pathlib.Path]:
        """
        Deletes the mask files of the dataset's mask store that aren't used by this dataset, the given checkpoints,
        or the given saved masks files (see `SavedMasks`). The documents for editing masks externally are kept.
        
        Make sure to list all the checkpoints and saved masks files that use the mask store (e.g. of other
        notebooks sharing it), the masks used only by the others are deleted otherwise.
        
        :param checkpoints: The paths of the dataset checkpoints. With `wildcard`, can be glob patterns
            (e.g. `"checkpoints/*.bin"`).
        :param saved_masks: The paths of the `SavedMasks` files (also glob patterns, with `wildcard`).
        :param wildcard: Whether to expand the glob patterns in the paths. A pattern matching nothing is an error.
        :param dry_run: Only log the files that would be deleted.
        :returns: The deleted files (or the ones that would be deleted).
        """
        
        from sd_toolkit.widgets.mask import SavedMasks
        
        if self.mask_store is None:
            raise ValueError(f"{self!r} has no mask store")
        
        used = {mask.digest for image_masks in self.masks.values() for mask in image_masks}
        
        for path in _expand_paths(checkpoints, wildcard=wildcard):
            used.update(mask.digest for image_masks in self._read_checkpoint(path).masks.values() for mask in image_masks)
        
        for path in _expand_paths(saved_masks, wildcard=wildcard):
            used.update(SavedMasks.load_or_create(path).digests())
        
        unused = [file for file in sorted(self.mask_store.root.glob("*.png")) if file.stem not in used]
        
        for file in unused:
            if dry_run:
                logger.info(f"Would delete the unused mask {file}")
            else:
                logger.debug(f"Deleting the unused mask {file}")
                file.unlink()
        
        logger.info(f"{"Would delete" if dry_run else "Deleted"} {len(unused)} unused masks (kept {len(used)})")
        
        return unused
    
    # Misc
    
    @classmethod
    def merge(
        cls,
        *datasets: Dataset,
    ) -> Dataset:
        mask_stores = {dataset.mask_store.root: dataset.mask_store for dataset in datasets if dataset.mask_store is not None}
        if len(mask_stores) > 1:
            # TODO: Merge the mask directories (the masks are content-addressed, so it'd be just copying the files)?
            raise ValueError(f"Cannot merge datasets with different mask stores: {list(mask_stores)!r}")
        
        return Dataset.from_contents(
            roots=[root for dataset in datasets for root in dataset.roots],
            contents=[image for dataset in datasets for image in dataset.contents],
            masks={path: image_masks for dataset in datasets for path, image_masks in dataset.masks.items()},
            mask_store=next(iter(mask_stores.values()), None),
        )
    
    def preview(
        self,
        *,
        info: InfoFunc | None = None,
        grid: bool = False,
    ) -> PreviewWidget:
        """
        :param info: Computes additional properties to display for each image.
        :param grid: Whether to start in the grid view.
        """
        
        from sd_toolkit.widgets import PreviewWidget
        
        return PreviewWidget(self, info=info, grid=grid)
    
    def write_raw(
        self,
        dest: pathlib.Path | str,
        *,
        naming_strategy: NamingStrategy = DefaultNaming(),
        use_links: bool = True,
        overwrite: bool = False,
        then_zip: bool = False,
        dry_run: bool = False,
        masks: typing.Callable[[Mask], bool] | TagsLike | None = None,
        masks_dest: pathlib.Path | str | None = None,
        missing_masks: typing.Literal["full", "skip", "error"] = "skip",
    ) -> None:
        """
        Writes the images with their tags in plain text files next to them (as most trainers expect).
        
        :param naming_strategy: Determines the paths of the written images.
        :param use_links: Whether to hard-link the images instead of copying them.
        :param overwrite: Whether to clear `dest` (and `masks_dest`) if it's not empty.
        :param then_zip: Whether to also zip the result (next to `dest`).
        :param dry_run: Only log what would be done.
        :param masks: If specified, the masks are written too: the masks of each image it returns `True` for (or
            that have all of these tags) are combined into one (see `Mask.union`), and written as a PNG with the same
            relative path as the image (as AI-toolkit's `mask_path` expects, see also its `mask_min_value`).
        :param masks_dest: The directory to write the masks to. Defaults to `dest` with a `_masks` suffix.
        :param missing_masks: What to do with the images that have no matching masks: write a full (white) mask,
            write nothing, or raise an error. Videos and ugoiras never get masks.
        """
        
        if isinstance(dest, str):
            dest = pathlib.Path(dest)
        
        select_masks: typing.Callable[[Mask], bool] | None
        if masks is None or callable(masks):
            select_masks = masks
        else:
            select_masks = lambda mask, expected=Tags.cast(masks): mask.tags.has_all(expected)
        
        if select_masks is not None:
            masks_dest = pathlib.Path(masks_dest) if masks_dest is not None else dest.with_name(dest.name + "_masks")
            if masks_dest.is_dir() and len(list(masks_dest.iterdir())) > 0:
                if not overwrite:
                    raise FileExistsError(f"{masks_dest} is not empty and overwrite is not specified")
                if dry_run:
                    logger.warning(f"Would clear {masks_dest}")
                else:
                    logger.warning(f"Clearing {masks_dest}")
                    shutil.rmtree(masks_dest)
        
        if dest.is_dir() and len(list(dest.iterdir())) > 0:
            if not overwrite:
                raise FileExistsError(f"{dest} is not empty and overwrite is not specified")
            if dry_run:
                logger.warning(f"Would clear {dest}")
            else:
                logger.warning(f"Clearing {dest}")
                shutil.rmtree(dest)
        
        if not dry_run:
            dest.mkdir(parents=True, exist_ok=True)
        
        for img in self.contents:
            dest_img_path = naming_strategy(dest, self._rel_path(img.path))
            dest_tags_path = dest_img_path.with_suffix(".txt")
            
            assert not dest_img_path.exists()
            assert not dest_tags_path.exists()
            
            if select_masks is not None:
                assert masks_dest is not None
                self._write_mask(img, masks_dest / dest_img_path.relative_to(dest).with_suffix(".png"), select_masks, missing_masks, dry_run=dry_run)
            
            if dry_run:
                if use_links:
                    logger.info(f"Would link {img.path} to {dest_img_path}")
                else:
                    logger.info(f"Would copy {img.path} to {dest_img_path}")
                logger.info(f"Would write image tags ({len(img.tags)}) to {dest_tags_path}")
                continue
            
            dest_img_path.parent.mkdir(parents=True, exist_ok=True)
            
            if use_links:
                logger.debug(f"Linking {img.path} to {dest_img_path}")
                dest_img_path.hardlink_to(img.path)
            else:
                logger.debug(f"Copying {img.path} to {dest_img_path}")
                shutil.copyfile(img.path, dest_img_path)
            
            logger.debug(f"Writing image tags ({len(img.tags)}) to {dest_tags_path}")
            dest_tags_path.write_text(f"{img.tags.to_plain()}\n", encoding="utf-8")
        
        if then_zip:
            dest_zip = dest.with_name(dest.name + ".zip")
            if dest_zip.exists():
                if not overwrite:
                    raise FileExistsError(f"{dest_zip} already exists and overwrite is not specified")
                if dry_run:
                    logger.warning(f"Would delete previous {dest_zip}")
                else:
                    logger.warning(f"Deleting previous {dest_zip}")
                    shutil.rmtree(dest_zip)
            
            if dry_run:
                logger.info(f"Would zip {dest} to {dest_zip}")
            else:
                logger.debug(f"Zipping {dest} to {dest_zip}")
                shutil.make_archive(dest_zip, "zip", dest)
    
    def _write_mask(
        self,
        img: TaggedImage,
        path: pathlib.Path,
        select: typing.Callable[[Mask], bool],
        missing: typing.Literal["full", "skip", "error"],
        *,
        dry_run: bool,
    ) -> None:
        if img.media_kind != "image":
            return
        
        selected = [mask for mask in self.masks_of(img) if select(mask)]
        if not selected:
            match missing:
                case "skip":
                    return
                case "error":
                    raise ValueError(f"{img.path} has no matching masks")
                case "full":
                    pass
        
        if dry_run:
            logger.info(f"Would write a mask for {img.path} (combined from {len(selected)}) to {path}")
            return
        
        combined = Mask.empty(img.size()) if selected else Mask.full(img.size())
        for mask in selected:
            combined.union(mask)
        
        logger.debug(f"Writing a mask for {img.path} (combined from {len(selected)}) to {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        combined.image.save(path)
    
    def _rel_path(self, path: pathlib.Path) -> pathlib.Path:
        matches = [root.path for root in self.roots if path.is_relative_to(root.path)]
        if not matches:
            raise ValueError(f"Path {path} is not relative to any of {[root.path for root in self.roots]}")
        
        if len(matches) > 1:
            # Roots aren't expected to overlap, at least for now
            logger.warning(f"Path {path} is in multiple roots: {matches!r}, using the deepest one")
        
        return path.relative_to(max(matches, key=lambda root_path: len(root_path.parts)))
    
    def clone(self, deep: bool = True) -> Dataset:
        """
        Copies the dataset.
        
        :param deep: If `True`, the new dataset will be completely independent of the original.
            If `False`, the `TaggedImage` and `Mask` objects will be the same (so changes to them in the
            copy will reflect on the original).
        :returns: The created copy of the dataset.
        """
        
        if deep:
            result = copy.deepcopy(self)
            result._base = None
            return result
        
        return Dataset.from_contents(
            roots=self.roots,
            contents=self.contents,
            masks=self.masks,
            mask_store=self.mask_store,
        )
    
    # Checkpoints
    
    def save_checkpoint(self, path: pathlib.Path | str, *, overwrite: bool = False) -> None:
        if isinstance(path, str):
            path = pathlib.Path(path)
        
        logger.info(f"Saving dataset checkpoint to {path}")
        
        save(self, path, overwrite=overwrite)
    
    @staticmethod
    def _read_checkpoint(path: pathlib.Path | str) -> Dataset:
        if isinstance(path, str):
            path = pathlib.Path(path)
        
        result = load(Dataset, path)
        
        logger.info(f"Loaded dataset checkpoint from {path}")
        
        return result
    
    def load_checkpoint(self, path: pathlib.Path | str) -> None:
        """
        Replaces the dataset's contents (including the roots and the mask store) with the ones saved in a
        checkpoint. The current mask store is only kept if the checkpoint doesn't have one.
        """
        
        self._assign_from(self._read_checkpoint(path))
    
    def checkpoint(self, path: pathlib.Path | str, *, overwrite: bool = False, test: bool = False, diff: bool = False) -> None:
        """
        If the checkpoint file doesn't exist, saves the dataset to it. Otherwise, loads the dataset from it,
        so that the (potentially slow or non-deterministic) steps before the checkpoint aren't repeated.
        
        :param overwrite: Always save the dataset, overwriting the file.
        :param test: Raise an error if the saved dataset is different from the current one (or doesn't exist).
        :param diff: With `test`, print the differences.
        """
        
        if isinstance(path, str):
            path = pathlib.Path(path)
        
        if not path.exists():
            if test:
                raise ValueError(f"Checkpoint file {path} does not exist")
            
            return self.save_checkpoint(path)
        
        if overwrite:
            return self.save_checkpoint(path, overwrite=True)
        
        saved = self._read_checkpoint(path)
        
        if test and saved != self:
            if diff:
                rich.console.Console().print(self.diff(saved).pprint(hide_unchanged=True))
            raise ValueError(f"Saved checkpoint at {path} does not match the current dataset")
        
        self._assign_from(saved)
    
    def _assign_from(self, other: Dataset) -> None:
        if self._base is not None:
            raise ValueError("Cannot replace the contents of a view (see `view`), `clone` it to make it independent first")
        
        self.roots = other.roots
        self.contents = other.contents
        self.masks = other.masks
        if other.mask_store is not None:
            if self.mask_store is not None and other.mask_store != self.mask_store:
                logger.warning(f"Using the saved mask store {other.mask_store.root} instead of {self.mask_store.root}")
            self.mask_store = other.mask_store
        self._bind_masks()
    
    @typing.overload
    @classmethod
    def compute_checkpointed(
        cls,
        path: pathlib.Path | str,
        generator: typing.Callable[[], Dataset],
    ) -> Dataset:
        ...
    
    @typing.overload
    @classmethod
    def compute_checkpointed(
        cls,
        path: pathlib.Path | str,
    ) -> typing.Callable[[typing.Callable[[], Dataset]], Dataset]:
        ...
    
    @classmethod
    def compute_checkpointed(
        cls,
        path: pathlib.Path | str,
        generator: typing.Callable[[], Dataset] | None = None,
    ):
        if generator is None:
            return functools.partial(cls.compute_checkpointed, path)
        
        if isinstance(path, str):
            path = pathlib.Path(path)
        
        if path.exists():
            return cls._read_checkpoint(path)
        
        result = generator()
        result.save_checkpoint(path)
        return result
    
    @contextlib.contextmanager
    def temporary_changes(self) -> typing.Generator[typing.Self, None, None]:
        backup = self.clone()
        try:
            yield self
        finally:
            self._assign_from(backup)
    
    def diff(self, old: Dataset, *, flatten_tags: bool = False) -> DatasetDiff:
        from sd_toolkit.diff import DatasetDiff
        
        return DatasetDiff(old, self, flatten_tags=flatten_tags)
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Dataset):
            return NotImplemented
        
        return (
            self.roots == other.roots and
            self.mask_store == other.mask_store and
            self.contents == other.contents and
            {path: image_masks for path, image_masks in self.masks.items() if image_masks} ==
            {path: image_masks for path, image_masks in other.masks.items() if image_masks}
        )
    
    __hash__ = None
    
    def __repr__(self) -> str:
        return f"<Dataset of {len(self)} images at {", ".join(str(root.path) for root in self.roots)}>"
    
    @typing.overload
    def __getitem__(self, index: int) -> TaggedImage:
        ...
    
    @typing.overload
    def __getitem__(self, index: slice[int | None, int | None, int | None]) -> typing.Sequence[TaggedImage]:
        ...
    
    def __getitem__(self, index: int | slice[int | None, int | None, int | None]):
        return self.contents[index]
    
    def __iter__(self) -> typing.Iterator[TaggedImage]:
        return iter(self.contents)
    
    def __len__(self) -> int:
        return len(self.contents)
    
    def apply(self, func: typing.Callable[[TaggedImage], None]) -> typing.Self:
        for img in self.contents:
            func(img)
        return self
    
    def apply_to_tags(self, func: typing.Callable[[Tags], None]) -> typing.Self:
        return self.apply(lambda img: func(img.tags))
    
    def filter(self, pred: typing.Callable[[TaggedImage], bool]) -> typing.Self:
        """
        Discards all images for which `pred` returns `False` from the dataset (along with their masks).
        
        :param pred: The predicate to filter by.
        :returns: The same dataset instance, returned for convenient chaining.
        
        .. Note::
            If you want to keep the dataset as-is and get a new object, see `view`.
        """
        
        self.contents = [img for img in self.contents if pred(img)]
        kept = {img.path for img in self.contents}
        self.masks = {path: image_masks for path, image_masks in self.masks.items() if path in kept}
        return self
    
    def filter_on_tags(self, pred: typing.Callable[[Tags], bool]) -> typing.Self:
        return self.filter(lambda img: pred(img.tags))
    
    def view(self, pred: typing.Callable[[TaggedImage], bool]) -> Dataset:
        """
        Returns a new dataset with only the images for which `pred` returns `True`.
        The image objects are the same, so changes to their tags will reflect on the
        original dataset. New images and masks added to the view are added to the original dataset too.
        
        :param pred: The predicate to filter by.
        :returns: The new, filtered dataset.
        
        .. Note::
            If you want to change the original dataset, consider `filter` instead.
            If you want an independent copy, use `clone` additionally.
        """
        
        result = self.clone(deep=False).filter(pred)
        result._base = weakref.ref(self)
        return result
    
    def view_on_tags(self, pred: typing.Callable[[Tags], bool]) -> Dataset:
        return self.view(lambda img: pred(img.tags))
    
    def sort(self, key: typing.Callable[[TaggedImage], typing.Any]) -> typing.Self:
        self.contents.sort(key=key)
        return self
    
    # TODO: More tags accessor(s)
    def all_tags(self) -> Tags:
        """
        .. Note::
            This effectively only preserves the first instance of each tag.
            Use `iter_tags` instead if you need the duplicates.
        """
        tags = Tags()
        for img in self.contents:
            tags.add(img.tags.clone().flatten())
        return tags
    
    def iter_tags(self) -> typing.Generator[Tag, None, None]:
        for img in self.contents:
            yield from img.tags
    
    def tag_frequencies(
        self,
        where: typing.Callable[[Tags], bool] | TagsLike = lambda tags: True,
        *,
        top: int | None = None,
    ) -> dict[str, int]:
        if not callable(where):
            where = lambda tags, expected=where: tags.has_all(expected)
        
        result = collections.Counter()
        for img in self.contents:
            tags = img.tags
            if where(tags):
                result.update(tag.tag for tag in tags)
        
        return dict(result.most_common(top))
    
    def tag_cooccurence(
        self,
        target: typing.Callable[[Tags], bool] | TagsLike,
        *,
        top: int | None = None,
    ) -> dict[str, float]:
        """
        .. Note::
            Computes the PMI * frequency.
        """
        
        if not callable(target):
            target = lambda tags, expected=target: tags.has_all(expected)
        
        frequencies_target = self.tag_frequencies(where=target)
        count_target = sum(target(img.tags) for img in self.contents)
        frequencies_total = self.tag_frequencies()
        count_total = len(self)
        
        result: dict[str, float] = {}
        
        for tag, pair_freq in frequencies_target.items():
            p_tag_target = pair_freq / count_target
            p_tag_total = frequencies_total[tag] / count_total
            
            lift = p_tag_target / p_tag_total
            pmi = math.log(lift) * pair_freq
            result[tag] = pmi
        
        return {
            k: v
            for k, v in itertools.islice(sorted(
                result.items(),
                key=lambda item: item[1],
                reverse=True,
            ), top)
        }


def _expand_paths(paths: typing.Iterable[pathlib.Path | str], *, wildcard: bool) -> list[pathlib.Path]:
    result: list[pathlib.Path] = []
    
    for path in paths:
        path = pathlib.Path(path)
        
        if not wildcard or not any(char in str(path) for char in "*?["):
            if not path.is_file():
                raise FileNotFoundError(f"{path} does not exist")
            result.append(path)
            continue
        
        # `Path.glob` only takes relative patterns
        base = pathlib.Path(path.anchor) if path.anchor else pathlib.Path()
        pattern = pathlib.Path(*path.parts[1:]) if path.anchor else path
        matches = sorted(match for match in base.glob(str(pattern)) if match.is_file())
        if not matches:
            raise FileNotFoundError(f"{path} doesn't match any files")
        result.extend(matches)
    
    return result


@CBOR_CONVERTER.register_unstructure_hook
def _unstructure_Dataset(dataset: Dataset) -> dict[str, typing.Any]:
    return dict(
        version=Dataset.CHECKPOINT_VERSION,
        roots=CBOR_CONVERTER.unstructure(dataset.roots, list[Root]),
        contents=CBOR_CONVERTER.unstructure(dataset.contents, list[TaggedImage]),
        masks=CBOR_CONVERTER.unstructure(
            {path: image_masks for path, image_masks in dataset.masks.items() if image_masks},
            dict[pathlib.Path, list[Mask]],
        ),
        mask_store=str(dataset.mask_store.root) if dataset.mask_store is not None else None,
    )


def _migrate_checkpoint_v0(data: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """
    Version 0 covers two formats:
    - the original one: the roots are plain paths, and there are no masks;
    - the one from before the versioning: like version 1, except for the kind name of the mutable roots.
    
    Plain paths become `GalleryDLRoot`s if they contain a `gallery-dl` directory (with the parameters
    inferred from the images, see `_infer_gallery_dl_root`), and `RawRoot`s otherwise.
    """
    
    contents: list[dict[str, typing.Any]] = data["contents"]
    
    roots: list[typing.Any] = []
    for root in data["roots"]:
        if isinstance(root, str):
            path = pathlib.Path(root)
            migrated = _infer_gallery_dl_root(path, contents) if "gallery-dl" in path.parts else RawRoot(path)
            logger.info(f"Migrating the checkpoint root {path} to {migrated!r}")
            root = CBOR_CONVERTER.unstructure(migrated, Root)
        elif root.get("kind") == "new_images":
            root = root | {"kind": MutableRoot.KIND}
        
        roots.append(root)
    
    return dict(
        roots=roots,
        contents=contents,
        masks=data.get("masks", {}),
        mask_store=data.get("mask_store"),
    )


def _infer_gallery_dl_root(path: pathlib.Path, contents: list[dict[str, typing.Any]]) -> Root:
    """
    Infers the post type from the saved posts of the root's images (see `img_gallery_dl_post`), or, failing that,
    from the origins of their tags (`BaseGalleryDLPost.extract_tags` sets them to the post type's name).
    If there are several post types, `UnknownPost` is used. `save_full_metadata` is inferred from whether there
    are saved posts.
    """
    
    from sd_toolkit.gallery_dl import UnknownPost
    from sd_toolkit.gallery_dl.base import BaseGalleryDLPost, _TYPE_KEY
    from sd_toolkit.tags import tag_origin
    
    images = [image for image in contents if pathlib.Path(image["path"]).is_relative_to(path)]
    
    post_types = collections.Counter(
        post[_TYPE_KEY]
        for image in images
        if (post := image.get("metadata", {}).get(img_gallery_dl_post.key)) is not None
    )
    save_full_metadata = bool(post_types)
    
    if not post_types:
        post_types = collections.Counter(
            origin
            for image in images
            for tag in image.get("tags", ())
            if (origin := tag.get("metadata", {}).get(tag_origin.key)) in BaseGalleryDLPost.REGISTRY
        )
    
    if not post_types:
        logger.warning(f"Couldn't infer the post type of the gallery-dl root {path} (no saved posts or tag origins), migrating it as a `RawRoot`")
        return RawRoot(path)
    
    post_type: str
    if len(post_types) > 1:
        post_type = UnknownPost.ORIGIN_NAME
        logger.warning(f"The images of {path} have multiple post types: {dict(post_types)!r}, using {post_type!r}")
    else:
        [post_type] = post_types
    
    return GalleryDLRoot(path, post_type, save_full_metadata=save_full_metadata)


_CHECKPOINT_MIGRATIONS: typing.Final[dict[int, typing.Callable[[dict[str, typing.Any]], dict[str, typing.Any]]]] = {
    0: _migrate_checkpoint_v0,
}
"""
Version `n` -> a function converting the (unstructured) checkpoint data of version `n` to version `n + 1`.
"""


@CBOR_CONVERTER.register_structure_hook
def _structure_Dataset(data: dict[str, typing.Any], cls: type[Dataset]) -> Dataset:
    data = dict(data)
    version: int = data.pop("version", 0)
    if version > Dataset.CHECKPOINT_VERSION:
        raise ValueError(f"The checkpoint has version {version}, which is newer than the supported one ({Dataset.CHECKPOINT_VERSION})")
    
    while version < Dataset.CHECKPOINT_VERSION:
        logger.info(f"Migrating a dataset checkpoint from version {version} to {version + 1}")
        data = _CHECKPOINT_MIGRATIONS[version](data)
        version += 1
    
    return Dataset.from_contents(
        roots=CBOR_CONVERTER.structure(data["roots"], list[Root]),
        contents=CBOR_CONVERTER.structure(data["contents"], list[TaggedImage]),
        masks=CBOR_CONVERTER.structure(data["masks"], dict[pathlib.Path, list[Mask]]),
        mask_store=data["mask_store"],
    )


__all__ = [
    "Dataset",
]

import pathlib

import pytest

from sd_toolkit.dataset import Dataset
from sd_toolkit.roots import MutableRoot
from sd_toolkit.widgets.crop import SavedCrops
from sd_toolkit.widgets.image_edit import SavedEdits
from sd_toolkit.widgets.frames import SavedFrames
from sd_toolkit.widgets.mask import SavedMasks

from tests.conftest import rect_mask


def _drop(ds: Dataset, *images) -> None:
    """
    Removes images from the dataset without touching their files (like an older checkpoint would).
    """
    
    paths = {image.path for image in images}
    ds.filter(lambda image: image.path not in paths)


def _root_files(ds: Dataset) -> set[pathlib.Path]:
    return {file for root in ds.roots if isinstance(root, MutableRoot) for file in root.files()}


class TestPruneNewImages:
    def test_keeps_used(self, make_dataset) -> None:
        ds = make_dataset()
        [image] = ds
        kept = ds.crop(image, (0, 0, 10, 10))
        unused = ds.crop(image, (0, 0, 20, 20))
        _drop(ds, unused)
        
        assert ds.prune_new_images() == [unused.path]
        assert kept.path.exists()
        assert not unused.path.exists()
        assert unused.path not in _root_files(ds)
    
    def test_dry_run(self, make_dataset) -> None:
        ds = make_dataset()
        [image] = ds
        unused = ds.crop(image, (0, 0, 20, 20))
        _drop(ds, unused)
        
        assert ds.prune_new_images(dry_run=True) == [unused.path]
        assert unused.path.exists()
        assert unused.path in _root_files(ds)
    
    def test_keeps_ancestors(self, make_dataset) -> None:
        ds = make_dataset()
        [image] = ds
        crop = ds.crop(image, (0, 0, 20, 20))
        resized = ds.resize(crop, (10, 10))
        _drop(ds, crop)
        
        assert ds.prune_new_images() == []
        assert crop.path.exists()
        assert resized.path.exists()
    
    def test_checkpoints(self, make_dataset, tmp_path: pathlib.Path) -> None:
        ds = make_dataset()
        [image] = ds
        crop = ds.crop(image, (0, 0, 20, 20))
        (tmp_path / "checkpoints").mkdir()
        ds.save_checkpoint(tmp_path / "checkpoints" / "1.bin")
        _drop(ds, crop)
        
        assert ds.prune_new_images(tmp_path / "checkpoints" / "*.bin") == []
        assert crop.path.exists()
        
        assert ds.prune_new_images(tmp_path / "checkpoints" / "1.bin", wildcard=False, dry_run=True) == []
        
        # Without `wildcard`, a pattern is a literal path; with it, a pattern must match something
        with pytest.raises(FileNotFoundError):
            ds.prune_new_images(tmp_path / "checkpoints" / "*.bin", wildcard=False)
        with pytest.raises(FileNotFoundError):
            ds.prune_new_images(tmp_path / "missing" / "*.bin")
        
        assert ds.prune_new_images() == [crop.path]
    
    def test_saved_states(self, make_dataset, tmp_path: pathlib.Path) -> None:
        ds = make_dataset({"a.png": (40, 30)}, gifs=["anim.gif"])
        image, gif = ds
        crop = ds.crop(image, (0, 0, 20, 20))
        edit = ds.copy_for_edit(image, open_editor=False)
        frame = ds.extract_frame(gif, 1)
        
        crops = SavedCrops()
        crops.add(image, (0, 0, 20, 20))
        crops.save(tmp_path / "crops.bin")
        edits = SavedEdits()
        edits.add(image, edit.path)
        edits.save(tmp_path / "edits.bin")
        frames = SavedFrames()
        frames.add(gif, 1)
        frames.save(tmp_path / "frames.bin")
        
        _drop(ds, crop, edit, frame)
        
        assert ds.prune_new_images(
            saved_crops=[tmp_path / "crops.bin"],
            saved_edits=[tmp_path / "edits.bin"],
            saved_frames=[tmp_path / "frames.bin"],
        ) == []
        assert set(ds.prune_new_images(dry_run=True)) == {crop.path, edit.path, frame.path}
    
    def test_ignores_other_files(self, make_dataset, tmp_path: pathlib.Path) -> None:
        ds = make_dataset()
        [image] = ds
        ds.crop(image, (0, 0, 20, 20))
        notes = tmp_path / "new" / "notes.md"
        notes.write_text("not an image")
        
        ds.prune_new_images()
        assert notes.exists()
        assert (tmp_path / "new" / MutableRoot.PROVENANCE_FILE_NAME).exists()
    
    def test_requires_mutable_root(self, make_dataset) -> None:
        ds = make_dataset()
        ds.roots = [root for root in ds.roots if not isinstance(root, MutableRoot)]
        
        with pytest.raises(ValueError, match="no mutable root"):
            ds.prune_new_images()


class TestPruneMasks:
    def test_keeps_used(self, make_dataset) -> None:
        ds = make_dataset()
        [image] = ds
        kept = ds.add_mask(image, rect_mask((40, 30), (0, 0, 10, 10)))
        removed = ds.add_mask(image, rect_mask((40, 30), (0, 0, 20, 20)))
        kept_path, removed_path = kept.path, removed.path
        ds.remove_mask(image, removed)
        
        assert ds.prune_masks(dry_run=True) == [removed_path]
        assert removed_path.exists()
        
        assert ds.prune_masks() == [removed_path]
        assert kept_path.exists()
        assert not removed_path.exists()
    
    def test_checkpoints_and_saved_masks(self, make_dataset, tmp_path: pathlib.Path) -> None:
        ds = make_dataset()
        [image] = ds
        in_checkpoint = ds.add_mask(image, rect_mask((40, 30), (0, 0, 10, 10)))
        ds.save_checkpoint(tmp_path / "1.bin")
        ds.remove_mask(image, in_checkpoint)
        
        in_saved = ds.add_mask(image, rect_mask((40, 30), (0, 0, 20, 20)))
        saved = SavedMasks()
        saved.record(image, in_saved.digest)
        saved.save(tmp_path / "masks.bin")
        ds.remove_mask(image, in_saved)
        
        assert ds.prune_masks(tmp_path / "1.bin", saved_masks=[tmp_path / "masks.bin"]) == []
        assert set(ds.prune_masks(dry_run=True)) == {in_checkpoint.path, in_saved.path}
    
    def test_keeps_documents(self, make_dataset) -> None:
        ds = make_dataset()
        [image] = ds
        mask = ds.add_mask(image, rect_mask((40, 30), (0, 0, 10, 10)))
        document = ds.mask_store.export_document(image.path, mask)
        ds.remove_mask(image, mask)
        
        ds.prune_masks()
        assert document.exists()

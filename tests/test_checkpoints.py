import pathlib

import pytest

from sd_toolkit.dataset import Dataset
from sd_toolkit.roots import RawRoot, GalleryDLRoot, MutableRoot
from sd_toolkit.image import TaggedImage, img_crop_box
from sd_toolkit.tags import Tags, tag_origin
from sd_toolkit.storage import CBOR_CONVERTER, save

from tests.conftest import make_image, rect_mask, same_pixels


def _populated(make_dataset) -> Dataset:
    ds = make_dataset({"a.png": (40, 30), "b.png": (20, 20)})
    a, b = ds
    ds.add_mask(a, rect_mask((40, 30), (10, 5, 20, 15)))
    crop = ds.crop(a, (5, 0, 25, 20))
    ds.inherit_masks_of(crop)
    crop.tags.add("cropped")
    b.tags.add("extra")
    return ds


def test_round_trip(make_dataset, tmp_path: pathlib.Path) -> None:
    ds = _populated(make_dataset)
    ds.save_checkpoint(tmp_path / "ds.bin")
    
    loaded = Dataset(checkpoint=tmp_path / "ds.bin")
    assert loaded == ds
    assert [image.path for image in loaded] == [image.path for image in ds]
    assert img_crop_box.of(loaded[1]) == (5, 0, 25, 20)
    assert loaded.mask_store is not None and loaded.mask_store.root == ds.mask_store.root
    
    # The masks are bound to the store again, so their pixels can be read
    for image in ds:
        for original, restored in zip(ds.masks_of(image), loaded.masks_of(image), strict=True):
            assert same_pixels(restored.image, original.image)
            assert restored.path is not None and restored.path.exists()


def test_checkpoint_saves_then_loads(make_dataset, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "ds.bin"
    ds = _populated(make_dataset)
    ds.checkpoint(path)
    assert path.exists()
    
    expected = ds.clone()
    ds[0].tags.add("changed after the checkpoint")
    ds.checkpoint(path)
    assert ds == expected
    
    ds[0].tags.add("changed again")
    with pytest.raises(ValueError, match="does not match"):
        ds.checkpoint(path, test=True)
    ds.checkpoint(path, overwrite=True)
    ds.checkpoint(path, test=True)
    
    with pytest.raises(ValueError, match="does not exist"):
        ds.checkpoint(tmp_path / "missing.bin", test=True)


def test_constructor_prefers_checkpoint(make_dataset, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "ds.bin"
    ds = _populated(make_dataset)
    ds.save_checkpoint(path)
    
    # A new file in the root doesn't show up, since the checkpoint wins
    make_image(tmp_path / "src" / "c.png")
    loaded = Dataset(*ds.roots, masks=ds.mask_store, checkpoint=path)
    assert loaded == ds
    assert len(Dataset(*ds.roots)) == 3


def _raw(ds: Dataset) -> dict:
    return CBOR_CONVERTER.unstructure(ds)


def test_newer_version_fails(make_dataset, tmp_path: pathlib.Path) -> None:
    data = _raw(make_dataset())
    data["version"] = Dataset.CHECKPOINT_VERSION + 1
    save(data, tmp_path / "ds.bin")
    
    with pytest.raises(ValueError, match="newer"):
        Dataset(checkpoint=tmp_path / "ds.bin")


def test_migrate_v0_mutable_root_kind(make_dataset, tmp_path: pathlib.Path) -> None:
    ds = _populated(make_dataset)
    data = _raw(ds)
    del data["version"]
    for root in data["roots"]:
        if root["kind"] == MutableRoot.KIND:
            root["kind"] = "new_images"
    save(data, tmp_path / "ds.bin")
    
    assert Dataset(checkpoint=tmp_path / "ds.bin") == ds


def test_migrate_v0_plain_roots(tmp_path: pathlib.Path) -> None:
    raw_dir = tmp_path / "raw"
    gallery_dir = tmp_path / "gallery-dl" / "pixiv" / "someone"
    raw_image = make_image(raw_dir / "a.png")
    gallery_image = make_image(gallery_dir / "b.png")
    
    data = _raw(Dataset.from_contents([], []))
    del data["version"]
    del data["masks"]
    del data["mask_store"]
    data["roots"] = [str(raw_dir), str(gallery_dir)]
    data["contents"] = [
        CBOR_CONVERTER.unstructure(TaggedImage(raw_image, Tags.cast("a"))),
        CBOR_CONVERTER.unstructure(TaggedImage(gallery_image, Tags.cast("b").apply_metadata(tag_origin.set("pixiv")))),
    ]
    save(data, tmp_path / "ds.bin")
    
    loaded = Dataset(checkpoint=tmp_path / "ds.bin")
    assert loaded.roots == [RawRoot(raw_dir), GalleryDLRoot(gallery_dir, "pixiv")]
    assert [image.path for image in loaded] == [raw_image, gallery_image]
    assert loaded.masks == {}
    assert loaded.mask_store is None

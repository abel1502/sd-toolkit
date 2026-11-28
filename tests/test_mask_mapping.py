import pytest
from PIL import Image

from sd_toolkit.tags import Tags
from sd_toolkit.image import img_crop_box

from tests.conftest import make_image, rect_mask, same_pixels


def test_crop(make_dataset) -> None:
    ds = make_dataset()
    [image] = ds
    mask = ds.add_mask(image, rect_mask((40, 30), (10, 5, 20, 15)))
    
    crop = ds.crop(image, (5, 0, 25, 20))
    assert img_crop_box.of(crop) == (5, 0, 25, 20)
    
    [added] = ds.inherit_masks_of(crop)
    assert added.size == (20, 20)
    assert same_pixels(added.image, mask.image.crop((5, 0, 25, 20)))
    assert added.tags == mask.tags
    assert ds.masks_of(crop) == [added]
    # The original is untouched
    assert ds.masks_of(image) == [mask]


def test_resize(make_dataset) -> None:
    ds = make_dataset()
    [image] = ds
    mask = ds.add_mask(image, rect_mask((40, 30), (10, 5, 20, 15)))
    
    resized = ds.resize(image, (20, 15))
    assert resized.size() == (20, 15)
    
    [added] = ds.inherit_masks_of(resized)
    assert same_pixels(added.image, mask.image.resize((20, 15), Image.Resampling.BILINEAR))


def test_same_size_edit(make_dataset) -> None:
    ds = make_dataset()
    [image] = ds
    mask = ds.add_mask(image, rect_mask((40, 30), (10, 5, 20, 15)))
    
    edit = ds.copy_for_edit(image, open_editor=False)
    [added] = ds.inherit_masks_of(edit)
    assert added == mask


def test_frame(make_dataset) -> None:
    ds = make_dataset({}, gifs=["anim.gif"])
    [gif] = ds
    mask = ds.add_mask(gif, rect_mask((24, 16), (0, 0, 8, 8)))
    
    frame = ds.extract_frame(gif, 2)
    [added] = ds.inherit_masks_of(frame)
    assert added == mask


def test_chain(make_dataset) -> None:
    ds = make_dataset()
    [image] = ds
    mask = ds.add_mask(image, rect_mask((40, 30), (10, 5, 20, 15)))
    expected = mask.image.crop((5, 0, 25, 20)).resize((10, 10), Image.Resampling.BILINEAR)
    
    crop = ds.crop(image, (5, 0, 25, 20))
    resized = ds.resize(crop, (10, 10))
    
    # Directly from the original (through the crop)
    [direct] = ds.inherit_masks_of(resized, parent=1)
    assert same_pixels(direct.image, expected)
    assert ds.masks_of(crop) == []
    
    ds.remove_mask(resized, direct)
    
    # Dataset-wide: the crop inherits first, then passes the mask down
    ds.inherit_masks()
    assert len(ds.masks_of(crop)) == 1
    [passed] = ds.masks_of(resized)
    assert same_pixels(passed.image, expected)


def test_existing_masks_are_skipped(make_dataset) -> None:
    ds = make_dataset()
    [image] = ds
    ds.add_mask(image, rect_mask((40, 30), (10, 5, 20, 15)))
    crop = ds.crop(image, (5, 0, 25, 20))
    
    assert len(ds.inherit_masks_of(crop)) == 1
    assert ds.inherit_masks_of(crop) == []
    assert len(ds.masks_of(crop)) == 1


def test_select(make_dataset) -> None:
    ds = make_dataset()
    [image] = ds
    ds.add_mask(image, rect_mask((40, 30), (10, 5, 20, 15), tags="face"))
    ds.add_mask(image, rect_mask((40, 30), (0, 0, 5, 5), tags="hand"))
    crop = ds.crop(image, (0, 0, 30, 30))
    
    [added] = ds.inherit_masks_of(crop, select=lambda mask: mask.tags.same_paths(Tags.cast("hand")))
    assert added.tags.same_paths(Tags.cast("hand"))


def test_different_size_edit_fails(make_dataset) -> None:
    ds = make_dataset()
    [image] = ds
    ds.add_mask(image, rect_mask((40, 30), (10, 5, 20, 15)))
    
    edit = ds.copy_for_edit(image, open_editor=False)
    make_image(edit.path, (30, 30))
    
    with pytest.raises(ValueError, match="different size"):
        ds.inherit_masks_of(edit)
    
    # The dataset-wide version skips it instead
    ds.inherit_masks()
    assert ds.masks_of(edit) == []


def test_missing_intermediate_fails(make_dataset) -> None:
    ds = make_dataset()
    [image] = ds
    ds.add_mask(image, rect_mask((40, 30), (10, 5, 20, 15)))
    
    crop = ds.crop(image, (5, 0, 25, 20))
    resized = ds.resize(crop, (10, 10))
    ds.filter(lambda other: other.path != crop.path)
    
    with pytest.raises(ValueError, match="isn't in the dataset"):
        ds.inherit_masks_of(resized, parent=image)

import pathlib
import json
import io
import os

import numpy as np
import pytest
from PIL import Image

from sd_toolkit import media

from tests.conftest import make_image, make_gif, make_ugoira, make_video


def _gray(image: Image.Image) -> float:
    return float(np.asarray(image.convert("L"), dtype=np.float32).mean())


class TestKinds:
    def test_kinds(self, tmp_path: pathlib.Path) -> None:
        still = make_image(tmp_path / "still.png")
        gif = make_gif(tmp_path / "anim.gif")
        ugoira = make_ugoira(tmp_path / "ugoira.zip", delays=[10] * 5)
        video = make_video(tmp_path / "clip.mp4")
        
        assert [media.media_kind(path) for path in (still, gif, ugoira, video)] == ["image", "image", "ugoira", "video"]
        assert [media.is_animated(path) for path in (still, gif, ugoira, video)] == [False, True, True, True]
        assert all(media.is_media_file(path) for path in (still, gif, ugoira, video))
    
    def test_non_ugoira_zips(self, tmp_path: pathlib.Path) -> None:
        other = make_ugoira(tmp_path / "other.zip", extra_files={"readme.txt": b"hi"})
        assert not media.is_ugoira(other)
        assert not media.is_media_file(other)
        
        empty = make_ugoira(tmp_path / "empty.zip", frames=0)
        assert not media.is_ugoira(empty)
        
        (tmp_path / "notes.txt").write_text("not media")
        assert not media.is_media_file(tmp_path / "notes.txt")


class TestUgoira:
    def test_delays_inside(self, tmp_path: pathlib.Path) -> None:
        path = make_ugoira(tmp_path / "u.zip", frames=3, delays=[10, 20, 30])
        assert media.ugoira_delays(path) == [10, 20, 30]
        assert media.frame_times(path) == pytest.approx([0, 0.01, 0.03])
        assert media.duration(path) == pytest.approx(0.06)
    
    def test_delays_from_gallery_dl_metadata(self, tmp_path: pathlib.Path) -> None:
        path = make_ugoira(tmp_path / "u.zip", frames=3)
        path.with_name("u.zip.json").write_text(json.dumps({
            "frames": [{"file": "000000.png", "delay": 70}, {"file": "000002.png", "delay": 90}],
        }))
        assert media.ugoira_delays(path) == [70, media.UGOIRA_DEFAULT_DELAY, 90]
    
    def test_default_delays(self, tmp_path: pathlib.Path) -> None:
        path = make_ugoira(tmp_path / "u.zip", frames=2)
        assert media.ugoira_delays(path) == [media.UGOIRA_DEFAULT_DELAY] * 2
    
    def test_frames(self, tmp_path: pathlib.Path) -> None:
        path = make_ugoira(tmp_path / "u.zip", (24, 16), frames=5)
        assert media.frame_count(path) == 5
        assert media.media_size(path) == (24, 16)
        for idx in range(5):
            assert _gray(media.read_frame(path, idx)) == pytest.approx(idx * 20, abs=1)
    
    def test_frame_order_is_numeric(self, tmp_path: pathlib.Path) -> None:
        # The frames are stored in reverse, and "10.png" must come after "9.png"
        path = make_ugoira(tmp_path / "u.zip", frames=12, name_format="{}.png")
        assert [round(_gray(media.read_frame(path, idx)) / 20) for idx in range(12)] == list(range(12))
    
    def test_webp(self, tmp_path: pathlib.Path) -> None:
        path = make_ugoira(tmp_path / "u.zip", frames=3, delays=[10, 20, 30])
        with Image.open(io.BytesIO(media.ugoira_to_webp(path))) as webp:
            assert webp.format == "WEBP"
            assert webp.n_frames == 3


class TestGif:
    def test_frames(self, tmp_path: pathlib.Path) -> None:
        path = make_gif(tmp_path / "a.gif", (24, 16), frames=4, delay=50)
        assert media.frame_count(path) == 4
        assert media.frame_times(path) == pytest.approx([0, 0.05, 0.1, 0.15])
        assert media.duration(path) == pytest.approx(0.2)
        assert media.media_size(path) == (24, 16)
        for idx in range(4):
            assert _gray(media.read_frame(path, idx)) == pytest.approx(idx * 40, abs=2)
    
    def test_still(self, tmp_path: pathlib.Path) -> None:
        path = make_image(tmp_path / "a.png", (40, 30))
        assert media.frame_count(path) == 1
        assert media.duration(path) == 0
        assert media.read_frame(path).size == (40, 30)
        with pytest.raises(IndexError):
            media.read_frame(path, 1)


class TestVideo:
    def test_frames(self, tmp_path: pathlib.Path) -> None:
        path = make_video(tmp_path / "v.mp4", (64, 48), frames=30, fps=10)
        assert media.frame_count(path) == 30
        assert media.media_size(path) == (64, 48)
        assert media.frame_times(path) == pytest.approx([idx / 10 for idx in range(30)])
        assert media.duration(path) == pytest.approx(3.0, abs=0.15)
    
    def test_seeking(self, tmp_path: pathlib.Path) -> None:
        path = make_video(tmp_path / "v.mp4", frames=30)
        # Out of order, so that reading has to seek back and forth between the keyframes (every 5 frames)
        for idx in (17, 3, 29, 0, 5, 4, 12):
            assert _gray(media.read_frame(path, idx)) == pytest.approx(idx * 8, abs=4), idx
        
        with pytest.raises(IndexError):
            media.read_frame(path, 30)
    
    def test_changed_file_invalidates_cache(self, tmp_path: pathlib.Path) -> None:
        path = make_video(tmp_path / "v.mp4", frames=30)
        assert media.frame_count(path) == 30
        
        stat = path.stat()
        make_video(path, frames=10)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        assert media.frame_count(path) == 10

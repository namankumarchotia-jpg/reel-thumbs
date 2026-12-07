"""Tests for reel-thumbs. Video tests need ffmpeg; they skip
gracefully when it is absent. No network is used: face tests force
the no-cv2 path."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from reel_thumbs import pick_thumbnails, score_frame
from reel_thumbs import __main__ as cli
from reel_thumbs import thumbs
from reel_thumbs.thumbs import _face_bonus, _overlay_title, _sharpness

NEEDS_FFMPEG = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg not available")


def _checkerboard(size=320, squares=16):
    """A high-contrast checkerboard — very sharp by Laplacian."""
    tile = np.zeros((squares, squares), dtype=np.uint8)
    tile[::2, ::2] = 255
    tile[1::2, 1::2] = 255
    img = np.kron(tile, np.ones((size // squares, size // squares),
                                dtype=np.uint8))
    return Image.fromarray(img, mode="L").convert("RGB")


def _save(img, path):
    img.save(path, format="JPEG", quality=92)
    return path


@pytest.fixture()
def sharp_jpg(tmp_path):
    return _save(_checkerboard(), tmp_path / "sharp.jpg")


@pytest.fixture()
def blurred_jpg(tmp_path):
    img = _checkerboard().filter(ImageFilter.GaussianBlur(radius=10))
    return _save(img, tmp_path / "blurred.jpg")


@pytest.fixture()
def dark_jpg(tmp_path):
    return _save(Image.new("RGB", (320, 180), (20, 20, 20)),
                 tmp_path / "dark.jpg")


@pytest.fixture()
def mid_jpg(tmp_path):
    return _save(Image.new("RGB", (320, 180), (120, 120, 120)),
                 tmp_path / "mid.jpg")


@pytest.fixture()
def blown_jpg(tmp_path):
    return _save(Image.new("RGB", (320, 180), (245, 245, 245)),
                 tmp_path / "blown.jpg")


@pytest.fixture(scope="module")
def test_video(tmp_path_factory):
    """A 6-second test-pattern video, generated with ffmpeg."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not available")
    path = tmp_path_factory.mktemp("video") / "test.mp4"
    r = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "testsrc=duration=6:size=320x180:rate=10",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return path


# --- score_frame ---

def test_score_frame_keys(sharp_jpg):
    result = score_frame(sharp_jpg)
    assert set(result) == {"score", "sharpness", "exposure", "face",
                           "mean_brightness", "reason"}
    assert isinstance(result["score"], float)
    assert isinstance(result["reason"], str)


def test_score_in_range(sharp_jpg, dark_jpg, blown_jpg):
    for p in (sharp_jpg, dark_jpg, blown_jpg):
        assert 0 <= score_frame(p)["score"] <= 10


def test_sharp_beats_blurred(sharp_jpg, blurred_jpg):
    assert score_frame(sharp_jpg)["score"] > score_frame(blurred_jpg)["score"]
    assert score_frame(sharp_jpg)["sharpness"] > \
        score_frame(blurred_jpg)["sharpness"]


def test_sharpness_ordering(sharp_jpg, blurred_jpg):
    def gray(p):
        return np.asarray(Image.open(p).convert("L")
                          .resize((160, 90)), dtype=float)
    assert _sharpness(gray(sharp_jpg)) > _sharpness(gray(blurred_jpg))


def test_well_exposed_beats_dark(mid_jpg, dark_jpg):
    assert score_frame(mid_jpg)["exposure"] == 2.0
    assert score_frame(dark_jpg)["exposure"] < 2.0
    assert score_frame(mid_jpg)["score"] > score_frame(dark_jpg)["score"]


def test_well_exposed_beats_blown_out(mid_jpg, blown_jpg):
    assert score_frame(blown_jpg)["exposure"] < 2.0
    assert score_frame(mid_jpg)["score"] > score_frame(blown_jpg)["score"]


def test_mean_brightness_dark(dark_jpg):
    assert score_frame(dark_jpg)["mean_brightness"] == pytest.approx(20, abs=3)


def test_mean_brightness_mid(mid_jpg):
    assert score_frame(mid_jpg)["mean_brightness"] == pytest.approx(120, abs=3)


def test_mean_brightness_blown(blown_jpg):
    assert score_frame(blown_jpg)["mean_brightness"] == pytest.approx(245, abs=3)


def test_sharp_reason(sharp_jpg):
    assert "sharp" in score_frame(sharp_jpg)["reason"]


def test_dark_reason_not_well_exposed(dark_jpg):
    assert "well exposed" not in score_frame(dark_jpg)["reason"]


# --- face bonus ---

def test_yunet_model_path_is_checked_once(tmp_path, monkeypatch):
    model = tmp_path / thumbs._MODEL_FILENAME
    model.write_bytes(b"test model")
    monkeypatch.setattr(thumbs, "_MODEL_CACHE_DIR", tmp_path)
    monkeypatch.setattr(thumbs, "_CACHED_YUNET_MODEL", None)
    original_exists = Path.exists
    checked = []

    def track_model_lookup(path):
        if path == model:
            checked.append(path)
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", track_model_lookup)

    assert thumbs._ensure_yunet_model() == model
    assert thumbs._ensure_yunet_model() == model
    assert checked == [model]


def test_yunet_model_download_retries_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(thumbs, "_MODEL_CACHE_DIR", tmp_path)
    monkeypatch.setattr(thumbs, "_CACHED_YUNET_MODEL", None)
    downloads = []

    def download(_url, destination):
        downloads.append(destination)
        if len(downloads) == 1:
            raise OSError("download failed")
        destination.write_bytes(b"test model")

    monkeypatch.setattr(thumbs.urllib.request, "urlretrieve", download)

    assert thumbs._ensure_yunet_model() is None
    model = thumbs._ensure_yunet_model()
    assert model == tmp_path / thumbs._MODEL_FILENAME
    assert model.read_bytes() == b"test model"
    assert thumbs._ensure_yunet_model() == model
    assert len(downloads) == 2


def test_face_bonus_zero_without_cv2(sharp_jpg, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert _face_bonus(sharp_jpg) == 0.0


def test_score_frame_face_zero_without_cv2(sharp_jpg, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert score_frame(sharp_jpg)["face"] == 0.0


# --- title overlay ---

def test_overlay_title_writes_file(sharp_jpg):
    before = Image.open(sharp_jpg).convert("RGB")
    _overlay_title(sharp_jpg, "Hello world")
    after = Image.open(sharp_jpg).convert("RGB")
    assert after.size == before.size
    # Bottom band is now black.
    w, h = after.size
    assert after.getpixel((w // 2, h - 2)) == (0, 0, 0)


def test_overlay_title_truncates_long_title(sharp_jpg):
    _overlay_title(sharp_jpg, "x" * 200)
    assert Image.open(sharp_jpg).size == (320, 320)


# --- pick_thumbnails ---

@NEEDS_FFMPEG
def test_pick_thumbnails_returns_count(test_video, tmp_path):
    picks = pick_thumbnails(test_video, count=4, out_dir=tmp_path)
    assert len(picks) == 4


@NEEDS_FFMPEG
def test_pick_thumbnails_sorted_descending(test_video, tmp_path):
    picks = pick_thumbnails(test_video, count=4, out_dir=tmp_path)
    scores = [p["score"] for p in picks]
    assert scores == sorted(scores, reverse=True)


@NEEDS_FFMPEG
def test_pick_thumbnails_times_deduplicated(test_video, tmp_path):
    picks = pick_thumbnails(test_video, count=4, out_dir=tmp_path)
    times = [p["time"] for p in picks]
    for i in range(len(times)):
        for j in range(i + 1, len(times)):
            assert abs(times[i] - times[j]) >= 1.0


@NEEDS_FFMPEG
def test_pick_thumbnails_paths_exist(test_video, tmp_path):
    picks = pick_thumbnails(test_video, count=2, out_dir=tmp_path)
    for p in picks:
        assert set(p) == {"path", "score", "reason", "time", "detail"}
        import os
        assert os.path.exists(p["path"])


@NEEDS_FFMPEG
def test_pick_thumbnails_with_title(test_video, tmp_path):
    picks = pick_thumbnails(test_video, count=2, out_dir=tmp_path,
                            title="Test title")
    img = Image.open(picks[0]["path"]).convert("RGB")
    w, h = img.size
    assert img.getpixel((w // 2, h - 2)) == (0, 0, 0)


def test_pick_thumbnails_missing_video(tmp_path):
    with pytest.raises(FileNotFoundError):
        pick_thumbnails(tmp_path / "nope.mp4", out_dir=tmp_path)


@NEEDS_FFMPEG
def test_pick_thumbnails_accepts_path_objects(test_video, tmp_path):
    """video_path and out_dir accept pathlib.Path, not just strings."""
    assert isinstance(test_video, Path)
    assert isinstance(tmp_path, Path)
    picks = pick_thumbnails(test_video, count=2, out_dir=tmp_path)
    assert len(picks) == 2
    for p in picks:
        assert Path(p["path"]).exists()
        assert Path(p["path"]).parent.parent == tmp_path


@NEEDS_FFMPEG
def test_pick_thumbnails_unreadable_file(tmp_path):
    bad = tmp_path / "not-a-video.mp4"
    bad.write_text("this is not a video")
    with pytest.raises(RuntimeError):
        pick_thumbnails(bad, out_dir=tmp_path)


# --- CLI ---

@NEEDS_FFMPEG
def test_cli_picks_and_prints_json(test_video, tmp_path, capsys):
    rc = cli.main([str(test_video), "--count", "2", "--out", str(tmp_path)])
    assert rc == 0
    picks = json.loads(capsys.readouterr().out)
    assert len(picks) == 2
    assert all("score" in p for p in picks)


@NEEDS_FFMPEG
def test_cli_accepts_path_arguments(test_video, tmp_path, capsys):
    """main() also accepts pathlib.Path entries in argv."""
    rc = cli.main([test_video, "--count", "2", "--out", tmp_path])
    assert rc == 0
    picks = json.loads(capsys.readouterr().out)
    assert len(picks) == 2
    assert all("score" in p for p in picks)


def test_cli_missing_video_nonzero(tmp_path, capsys):
    rc = cli.main([str(tmp_path / "nope.mp4")])
    assert rc == 1
    assert "error" in capsys.readouterr().err

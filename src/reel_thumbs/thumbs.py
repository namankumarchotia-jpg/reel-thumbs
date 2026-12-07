"""reel-thumbs — pick the best thumbnail frames from a video.

Frames are scored, not guessed: sharpness (Laplacian variance via
numpy), exposure (mean brightness in the good band), and face
presence (YuNet face detection when opencv is available). The best
frames win, near-identical times are de-duplicated, and an optional
plain title band can be overlaid on the winner.

No AI image cost — the score comes from the pixels in the video.
ffmpeg is required at runtime (frame extraction via subprocess).
"""

import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = ["score_frame", "pick_thumbnails"]

_YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
_MODEL_CACHE_DIR = Path.home() / ".cache" / "reel-thumbs" / "models"
_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"


def _ensure_yunet_model():
    """Download the YuNet ONNX model on first use; return its path or None."""
    _MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model_path = _MODEL_CACHE_DIR / _MODEL_FILENAME
    if model_path.exists():
        return model_path
    try:
        tmp_path = model_path.with_suffix(".onnx.download")
        urllib.request.urlretrieve(_YUNET_URL, tmp_path)
        tmp_path.replace(model_path)
        return model_path
    except Exception:
        return None


def _face_bonus(jpg_path):
    """Face bonus 0-3, or 0.0 when opencv is missing, the model cannot
    be downloaded, or no face is found. Never raises."""
    try:
        import cv2
    except ImportError:
        return 0.0
    try:
        model = _ensure_yunet_model()
        if model is None:
            return 0.0
        det = cv2.FaceDetectorYN.create(str(model), "", (320, 320),
                                        0.9, 0.3, 5000)
        img = cv2.imread(str(jpg_path))
        if img is None:
            return 0.0
        small = cv2.resize(img, (320, 320))
        det.setInputSize((320, 320))
        _, faces = det.detect(small)
        if faces is None or len(faces) == 0:
            return 0.0
        # Biggest face area fraction, capped — a face near the camera wins.
        best = max(float(f[2]) * float(f[3]) for f in faces) / (320 * 320)
        return min(3.0, best * 10)
    except Exception:
        return 0.0


def _extract_short_frames(video_path, count, out_dir):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video_path)],
        capture_output=True, text=True, timeout=30,
    )
    if probe.returncode != 0:
        return []
    try:
        times = [float(frame["best_effort_timestamp_time"])
                 for frame in json.loads(probe.stdout)["frames"]]
    except (KeyError, TypeError, ValueError):
        return []

    sample_count = min(len(times), count * 2)
    if sample_count < 1:
        return []
    indexes = [0] if sample_count == 1 else [
        round(slot * (len(times) - 1) / (sample_count - 1))
        for slot in range(sample_count)
    ]
    # Select decoded frame numbers in one pass so nearby seek times cannot pick the same frame twice.
    select = "+".join(f"eq(n\\,{index})" for index in indexes)
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-map", "0:v:0",
         "-vf", f"select={select}", "-fps_mode", "passthrough", "-q:v", "3", "-start_number", "0",
         str(out_dir / "short-%04d.jpg")],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        return []
    frames = []
    for slot, index in enumerate(indexes):
        path = out_dir / f"short-{slot:04d}.jpg"
        if path.is_file():
            frames.append((times[index] - times[0], path))
    return frames


def _extract_frames(video_path, count, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", str(video_path)],
                       capture_output=True, text=True, timeout=30)
    try:
        dur = float(r.stdout.strip())
    except Exception:
        dur = 0.0
    if dur <= 0:
        return [], False
    if dur < 1.0:
        frames = _extract_short_frames(video_path, count, out_dir)
        if frames:
            return frames, True
    times = [dur * (i + 1) / (count + 1) for i in range(count * 2)]
    frames = []
    for i, t in enumerate(times):
        p = out_dir / f"frame-{i:02d}.jpg"
        rr = subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(t),
                             "-i", str(video_path), "-frames:v", "1",
                             "-q:v", "3", str(p)],
                            capture_output=True, text=True, timeout=60)
        if rr.returncode == 0 and p.exists():
            frames.append((t, p))
    return frames, False


def _sharpness(gray):
    # Laplacian variance via numpy (no cv2 needed). Edge padding, not
    # zero padding: zero padding inflates the variance of any
    # near-uniform frame (a blank wall would score as "sharp").
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
    pad = np.pad(gray, 1, mode="edge")
    lap = (k[0, 1] * pad[:-2, 1:-1] + k[1, 0] * pad[1:-1, :-2]
           + k[1, 1] * pad[1:-1, 1:-1] + k[1, 2] * pad[1:-1, 2:]
           + k[2, 1] * pad[2:, 1:-1])
    return float(np.var(lap))


def score_frame(jpg_path):
    """Score one frame 0-10: sharpness 0-5, exposure 0-2, face 0-3.

    Returns {"score", "sharpness", "exposure", "face",
    "mean_brightness", "reason"}. Face is 0.0 when opencv is not
    installed or no face is found — the score still works without it.
    """
    img = Image.open(jpg_path).convert("L")
    small = img.resize((160, 90))
    gray = np.asarray(small, dtype=float)
    sharp = _sharpness(gray)
    sharp_s = min(5.0, sharp / 40.0)  # Laplacian var ~200 = very sharp
    mean = float(np.mean(gray))
    if 70 <= mean <= 190:
        expo_s = 2.0
    elif 40 <= mean < 70 or 190 < mean <= 220:
        expo_s = 1.0
    else:
        expo_s = 0.3
    face_s = _face_bonus(jpg_path)
    total = round(sharp_s + expo_s + face_s, 1)
    reasons = []
    if sharp_s >= 4:
        reasons.append("sharp")
    if expo_s >= 2:
        reasons.append("well exposed")
    if face_s > 0.5:
        reasons.append("face present")
    if not reasons:
        reasons.append("usable frame")
    return {"score": total, "sharpness": round(sharp_s, 1),
            "exposure": round(expo_s, 1), "face": round(face_s, 1),
            "mean_brightness": round(mean, 1),
            "reason": ", ".join(reasons)}


def _overlay_title(jpg_path, title):
    """Plain white bold text on a dark band at the bottom of the image.
    No gradient, no template look."""
    from PIL import ImageDraw, ImageFont
    img = Image.open(jpg_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            max(24, w // 16))
    except Exception:
        font = ImageFont.load_default()
    text = title[:60]
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    band_h = th + 24
    draw.rectangle([0, h - band_h, w, h], fill=(0, 0, 0))
    draw.text(((w - tw) / 2, h - band_h + 12), text, font=font,
              fill=(255, 255, 255))
    img.save(jpg_path, quality=90)


def pick_thumbnails(video_path, count=4, out_dir=".", title=None):
    """Extract 2x frames, score them, return the best `count` as
    [{path, score, reason, time, detail}]. Title overlay is applied
    to the winner only when title is given.

    `video_path` and `out_dir` accept a plain string or a
    `pathlib.Path` — both are converted with `Path()` first, so an
    existing `Path` works unchanged.

    Requires ffmpeg and ffprobe on PATH. Raises FileNotFoundError
    when the video does not exist and RuntimeError when ffmpeg is
    missing or the video cannot be probed.
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError(
            "ffmpeg is required but was not found on PATH. "
            "Install it first: https://ffmpeg.org/download.html "
            "(e.g. `sudo apt-get install -y ffmpeg` on Ubuntu).")
    frames, is_short = _extract_frames(video_path, count, out_dir / "frames")
    if not frames:
        raise RuntimeError(
            f"could not probe or extract frames from {video_path} — "
            "the file may not be a readable video.")
    scored = []
    for t, p in frames:
        s = score_frame(p)
        scored.append({"path": str(p), "score": s["score"],
                       "reason": s["reason"], "time": round(t, 6 if is_short else 2),
                       "detail": s})
    scored.sort(key=lambda x: x["score"], reverse=True)
    # Keep one-second spacing for long videos. Short videos already use distinct decoded frames.
    kept = []
    for s in scored:
        if not is_short and any(abs(s["time"] - k["time"]) < 1.0 for k in kept):
            continue
        kept.append(s)
        if len(kept) >= count:
            break
    if title and kept:
        _overlay_title(kept[0]["path"], title)
    return kept

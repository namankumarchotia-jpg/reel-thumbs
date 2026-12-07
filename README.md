# reel-thumbs

Pick the best thumbnail frames from a video — scored, not guessed.
Each frame gets a score out of 10: sharpness (Laplacian variance,
up to 5), exposure (mean brightness in the good band, up to 2), and
face presence (up to 3, when opencv is available). The best frames
win, near-identical times are de-duplicated, and an optional plain
title band can be overlaid on the winner. No AI image cost — the
score comes from the pixels in the video.

## Install

Not on PyPI yet — install from GitHub:

```bash
pip install git+https://github.com/namankumarchotia-jpg/reel-thumbs.git
```

**ffmpeg is required at runtime.** The package calls `ffmpeg` and
`ffprobe` as subprocesses to extract frames. Install it first:

- Ubuntu / Debian: `sudo apt-get install -y ffmpeg`
- macOS: `brew install ffmpeg`
- Windows: download from https://ffmpeg.org/download.html and put it
  on your PATH

If ffmpeg is missing, `pick_thumbnails` and the CLI fail with a
clear error instead of silently returning nothing.

## Example

From a checkout, create a six-second test video and run the CLI on it:

```bash
python examples/make_test_video.py reel-thumbs-demo.mp4
python -m reel_thumbs reel-thumbs-demo.mp4 --count 2 --out demo-thumbs
```

The first command uses ffmpeg to generate a test pattern. The second prints two
ranked picks as JSON and saves the extracted images under `demo-thumbs/frames/`.

## Python API

```python
from reel_thumbs import score_frame, pick_thumbnails

# Score a single frame (example output for one frame —
# your frame's numbers will differ)
print(score_frame("frame.jpg"))
# {'score': 6.8, 'sharpness': 4.8, 'exposure': 2.0, 'face': 0.0,
#  'mean_brightness': 118.4, 'reason': 'sharp, well exposed'}

# Pick the 4 best thumbnails from a video
picks = pick_thumbnails("my-video.mp4", count=4, out_dir="thumbs",
                        title="Why most savers lose")
for p in picks:
    print(p["time"], p["score"], p["reason"], p["path"])
# e.g. 12.5 7.2 sharp, well exposed thumbs/frames/frame-05.jpg
# ...

# Both path arguments also accept a pathlib.Path
from pathlib import Path
picks = pick_thumbnails(Path("my-video.mp4"), count=4,
                        out_dir=Path("thumbs"),
                        title="Why most savers lose")
```

`pick_thumbnails` converts `video_path` and `out_dir` with `Path()`
first, so a plain string and a `pathlib.Path` work interchangeably.

## CLI

```bash
reel-thumbs my-video.mp4 --count 4 --out thumbs --title "Why most savers lose"
```

Prints the picked thumbnails as JSON (example — paths, times and
scores depend on your video):

```json
[
  {
    "path": "thumbs/frames/frame-05.jpg",
    "score": 7.2,
    "reason": "sharp, well exposed",
    "time": 12.5,
    "detail": {"score": 7.2, "sharpness": 5.0, "exposure": 2.0,
               "face": 0.0, "mean_brightness": 118.4,
               "reason": "sharp, well exposed"}
  }
]
```

Exit code is non-zero with a plain error message when ffmpeg is
missing or the video cannot be probed. The `video` and `--out`
paths are strings on the command line; when `reel_thumbs.__main__.main()`
is called from Python instead, `pathlib.Path` arguments work too.

## Who this is for

If you make YouTube videos, Instagram Reels, TikTok videos, or
YouTube Shorts, you already know the failure mode: you scrub through
a video, grab whatever frame looks fine at a glance, and later
realise the thumbnail is blurry, blown out, or a face caught
mid-blink. This package is the check that stops that.

A creator uses it after the edit is done: run it on the finished
video, get the four sharpest, best-exposed frames with a score and a
reason for each, and pick the thumbnail from those instead of
guessing. The title overlay puts plain white bold text on a dark
band on the winning frame — no gradient, no template look — so the
thumbnail is ready to upload. It is also useful inside a bigger
pipeline: feed it the video your editor or AI tool produced and it
will return scored candidate frames before you spend an hour
screenshotting.

## Honest limits

- **Face bonus needs opencv and a ~1 MB model download.** The face
  score uses OpenCV's YuNet detector. If `opencv-python` is not
  installed, or the model cannot be downloaded on first use (into
  `~/.cache/reel-thumbs/models`), the face score is 0.0 and the rest
  of the scoring still works — sharpness and exposure do not need
  opencv at all. Install it with `pip install opencv-python` if you
  want the face bonus.
- **The score is a heuristic, not taste.** A sharp, well-exposed
  frame of a blank wall can outscore a slightly soft frame of the
  perfect moment. Read the `reason` field and use your judgement.
- **It extracts 2x the requested frames** and picks the best, so
  very short videos (under a second or so) may return fewer frames
  than asked for.
- **The title overlay is plain by design** — white bold text on a
  black band, no styling options in v0.1.0.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Good first issues are
labelled `good first issue`.

## Licence

MIT. See [LICENSE](LICENSE).

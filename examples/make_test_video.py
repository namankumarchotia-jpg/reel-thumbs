"""Generate a small video for trying reel-thumbs without a source clip."""

import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path for the generated MP4")
    args = parser.parse_args()

    try:
        result = subprocess.run(
            ["ffmpeg", "-n", "-v", "error", "-f", "lavfi",
             "-i", "testsrc=duration=6:size=320x180:rate=10",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(args.output)],
            check=False,
        )
    except FileNotFoundError:
        parser.error("ffmpeg is required. Install it and add it to your PATH.")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

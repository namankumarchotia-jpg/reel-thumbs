"""Command line: reel-thumbs video.mp4 [--count 4] [--out DIR] [--title "text"]

Prints the picked thumbnails as JSON. Exits non-zero with a clear
error when ffmpeg is missing or the video cannot be probed.

Path arguments may be plain strings or `pathlib.Path` objects —
`main()` converts any `Path` in argv to a string before parsing,
and `pick_thumbnails` itself converts with `Path()` first.
"""

import argparse
import json
import sys
from pathlib import Path

from .thumbs import pick_thumbnails


def main(argv=None):
    if argv is not None:
        # argparse only understands strings; accept pathlib.Path too
        # (handy when main() is called from Python, not a shell).
        argv = [str(a) if isinstance(a, Path) else a for a in argv]
    parser = argparse.ArgumentParser(
        prog="reel-thumbs",
        description="Pick the best thumbnail frames from a video.")
    parser.add_argument("video", help="video file to pick thumbnails from")
    parser.add_argument("--count", type=int, default=4,
                        help="how many thumbnails to pick (default: 4)")
    parser.add_argument("--out", default=".",
                        help="directory for extracted frames (default: .)")
    parser.add_argument("--title", default=None,
                        help="optional title text overlaid on the winner")
    parser.add_argument("--quiet", action="store_true",
                        help="print only the winning thumbnail path")
    args = parser.parse_args(argv)
    try:
        picks = pick_thumbnails(args.video, count=args.count,
                                out_dir=args.out, title=args.title)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"reel-thumbs: error: {exc}", file=sys.stderr)
        return 1
    if args.quiet:
        print(picks[0]["path"])
    else:
        print(json.dumps(picks, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

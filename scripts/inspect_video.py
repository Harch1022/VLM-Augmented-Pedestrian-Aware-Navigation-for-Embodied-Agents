"""Inspect video duration, frame count, FPS, and basic readability."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Inspect video metadata with OpenCV.")
    parser.add_argument("--video", type=Path, required=True, help="Path to the video file.")
    return parser.parse_args()


def main() -> None:
    """Print video metadata as JSON."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from visualization.make_demo import inspect_video_info

    print(json.dumps(inspect_video_info(args.video), indent=2))


if __name__ == "__main__":
    main()

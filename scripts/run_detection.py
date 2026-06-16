"""Run Stage 2 YOLO pedestrian detection on a single video file."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for pedestrian detection."""
    parser = argparse.ArgumentParser(description="Run YOLO pedestrian detection on a video.")
    parser.add_argument("--video", required=True, type=Path, help="Path to the input video file.")
    parser.add_argument(
        "--output-video",
        type=Path,
        default=Path("outputs/videos/detection_result.mp4"),
        help="Path to the annotated output video.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/predictions/detections.csv"),
        help="Path to the output detection CSV.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Ultralytics YOLO model name or local weights path.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "mps", "cpu"],
        help="Inference device. Use 'auto' for MPS when available, otherwise CPU.",
    )
    return parser.parse_args()


def main() -> None:
    """Run detection, export CSV, and render an annotated video."""
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from detection.yolo_detector import YOLOPedestrianDetector, write_detections_csv
    from visualization.draw_video import draw_video_with_detections

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("run_detection")

    detector = YOLOPedestrianDetector(model=args.model, device=args.device)
    logger.info("Running detection on %s.", args.video)
    detections = detector.detect_video(args.video)

    write_detections_csv(detections=detections, output_csv=args.output_csv)
    logger.info("Wrote detection CSV to %s.", args.output_csv)

    frames_written = draw_video_with_detections(
        video_path=args.video,
        detections_csv=args.output_csv,
        output_video=args.output_video,
    )
    logger.info("Wrote annotated video to %s (%s frames).", args.output_video, frames_written)


if __name__ == "__main__":
    main()

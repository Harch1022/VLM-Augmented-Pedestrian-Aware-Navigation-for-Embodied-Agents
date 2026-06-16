"""Run Stage 3 SimpleIoUTracker and export pedestrian trajectories."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for tracking."""
    parser = argparse.ArgumentParser(description="Run SimpleIoUTracker on detection CSV data.")
    parser.add_argument(
        "--detections",
        type=Path,
        required=True,
        help="Path to Stage 2 detections CSV.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to the source video for annotated tracking output.",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=Path("outputs/videos/tracking_result.mp4"),
        help="Path to the annotated tracking video.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/predictions/trajectories.csv"),
        help="Path to the output trajectory CSV.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/predictions/trajectories.json"),
        help="Path to the output trajectory JSON.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="Minimum IoU required to keep the same track ID.",
    )
    parser.add_argument(
        "--max-missing",
        type=int,
        default=30,
        help="Number of consecutive missing frames to keep an unmatched track alive.",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=30,
        help="Number of recent center points to draw for each track.",
    )
    return parser.parse_args()


def main() -> None:
    """Run tracking, export trajectories, and render an annotated video."""
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from detection.yolo_detector import DETECTION_CSV_COLUMNS, Detection
    from tracking.simple_tracker import SimpleIoUTracker
    from tracking.trajectory_buffer import TrajectoryBuffer
    from visualization.draw_video import draw_video_with_tracks

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("run_tracking")

    detections_by_frame = load_detections_by_frame(
        detections_csv=args.detections,
        detection_columns=DETECTION_CSV_COLUMNS,
        detection_cls=Detection,
    )
    tracker = SimpleIoUTracker(iou_threshold=args.iou_threshold, max_missing=args.max_missing)
    trajectory_buffer = TrajectoryBuffer()

    max_frame_id = max(detections_by_frame, default=-1)
    for frame_id in range(max_frame_id + 1):
        frame_tracks = tracker.update(
            frame_id=frame_id,
            detections=detections_by_frame.get(frame_id, []),
        )
        trajectory_buffer.add_tracks(frame_tracks)

    trajectory_buffer.export_csv(args.output_csv)
    trajectory_buffer.export_json(args.output_json)
    logger.info("Wrote trajectory CSV to %s.", args.output_csv)
    logger.info("Wrote trajectory JSON to %s.", args.output_json)

    frames_written = draw_video_with_tracks(
        video_path=args.video,
        trajectories_csv=args.output_csv,
        output_video=args.output_video,
        trail_length=args.trail_length,
    )
    logger.info("Wrote tracking video to %s (%s frames).", args.output_video, frames_written)


def load_detections_by_frame(
    detections_csv: Path,
    detection_columns: list[str],
    detection_cls: type,
) -> dict[int, list]:
    """Load Stage 2 detections grouped by frame id."""
    detections_csv = detections_csv.expanduser()
    if not detections_csv.is_file():
        raise FileNotFoundError(f"Detection CSV does not exist: {detections_csv}")

    grouped: dict[int, list] = defaultdict(list)
    with detections_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = set(detection_columns) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Detection CSV is missing columns: {sorted(missing_columns)}")

        for row in reader:
            detection = detection_cls(
                frame_id=int(row["frame_id"]),
                x1=float(row["x1"]),
                y1=float(row["y1"]),
                x2=float(row["x2"]),
                y2=float(row["y2"]),
                confidence=float(row["confidence"]),
                class_id=int(row["class_id"]),
                class_name=row["class_name"],
            )
            grouped[detection.frame_id].append(detection)

    return dict(grouped)


if __name__ == "__main__":
    main()

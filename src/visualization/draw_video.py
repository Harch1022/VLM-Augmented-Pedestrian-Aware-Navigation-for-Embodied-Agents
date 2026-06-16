"""Draw pedestrian detections and tracks on video frames.

The visualization stage reads Stage 2 or Stage 3 CSV artifacts and creates
annotated videos with bounding boxes, confidence labels, track IDs, and trails.
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

from detection.yolo_detector import DETECTION_CSV_COLUMNS, Detection
from tracking.trajectory_buffer import TRAJECTORY_COLUMNS, TrajectoryRecord

LOGGER = logging.getLogger(__name__)


def load_detections_by_frame(detections_csv: Path) -> dict[int, list[Detection]]:
    """Load detection records grouped by frame id."""
    detections_csv = detections_csv.expanduser()
    if not detections_csv.is_file():
        raise FileNotFoundError(f"Detection CSV does not exist: {detections_csv}")

    grouped: dict[int, list[Detection]] = defaultdict(list)
    with detections_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = set(DETECTION_CSV_COLUMNS) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Detection CSV is missing columns: {sorted(missing_columns)}")

        for row in reader:
            detection = Detection(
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


def draw_detections_on_frame(frame: Any, detections: list[Detection]) -> Any:
    """Draw bounding boxes and confidence labels on one OpenCV frame."""
    for detection in detections:
        x1 = int(round(detection.x1))
        y1 = int(round(detection.y1))
        x2 = int(round(detection.x2))
        y2 = int(round(detection.y2))
        label = f"{detection.class_name} {detection.confidence:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)

        text_size, baseline = cv2.getTextSize(
            label,
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            thickness=1,
        )
        text_width, text_height = text_size
        label_y1 = max(0, y1 - text_height - baseline - 6)
        label_y2 = max(text_height + baseline + 6, y1)
        cv2.rectangle(
            frame,
            (x1, label_y1),
            (x1 + text_width + 6, label_y2),
            color=(0, 255, 0),
            thickness=-1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 3, label_y2 - baseline - 3),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=(0, 0, 0),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    return frame


def load_trajectories_by_frame(trajectories_csv: Path) -> dict[int, list[TrajectoryRecord]]:
    """Load trajectory records grouped by frame id."""
    trajectories_csv = trajectories_csv.expanduser()
    if not trajectories_csv.is_file():
        raise FileNotFoundError(f"Trajectory CSV does not exist: {trajectories_csv}")

    grouped: dict[int, list[TrajectoryRecord]] = defaultdict(list)
    with trajectories_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = set(TRAJECTORY_COLUMNS) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Trajectory CSV is missing columns: {sorted(missing_columns)}")

        for row in reader:
            record = TrajectoryRecord(
                frame_id=int(row["frame_id"]),
                track_id=int(row["track_id"]),
                x1=float(row["x1"]),
                y1=float(row["y1"]),
                x2=float(row["x2"]),
                y2=float(row["y2"]),
                cx=float(row["cx"]),
                cy=float(row["cy"]),
                confidence=float(row["confidence"]),
            )
            grouped[record.frame_id].append(record)

    return dict(grouped)


def draw_tracks_on_frame(
    frame: Any,
    tracks: list[TrajectoryRecord],
    track_history: dict[int, list[tuple[int, int]]],
    trail_length: int,
) -> Any:
    """Draw tracked boxes, track IDs, confidence values, and recent trails."""
    for track in tracks:
        x1 = int(round(track.x1))
        y1 = int(round(track.y1))
        x2 = int(round(track.x2))
        y2 = int(round(track.y2))
        center = (int(round(track.cx)), int(round(track.cy)))
        label = f"id {track.track_id} {track.confidence:.2f}"

        history = track_history.setdefault(track.track_id, [])
        history.append(center)
        if len(history) > trail_length:
            del history[:-trail_length]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color=(255, 180, 0), thickness=2)
        cv2.circle(frame, center, radius=3, color=(255, 180, 0), thickness=-1)
        for start, end in zip(history[:-1], history[1:], strict=False):
            cv2.line(frame, start, end, color=(0, 220, 255), thickness=2)

        text_size, baseline = cv2.getTextSize(
            label,
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            thickness=1,
        )
        text_width, text_height = text_size
        label_y1 = max(0, y1 - text_height - baseline - 6)
        label_y2 = max(text_height + baseline + 6, y1)
        cv2.rectangle(
            frame,
            (x1, label_y1),
            (x1 + text_width + 6, label_y2),
            color=(255, 180, 0),
            thickness=-1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 3, label_y2 - baseline - 3),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=(0, 0, 0),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    return frame


def draw_video_with_detections(
    video_path: Path,
    detections_csv: Path,
    output_video: Path,
) -> int:
    """Render an annotated video from raw video frames and a detection CSV."""
    video_path = video_path.expanduser()
    output_video = output_video.expanduser()
    output_video.parent.mkdir(parents=True, exist_ok=True)

    detections_by_frame = load_detections_by_frame(detections_csv)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"Could not determine video dimensions for: {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_video}")

    frame_id = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            annotated_frame = draw_detections_on_frame(
                frame=frame,
                detections=detections_by_frame.get(frame_id, []),
            )
            writer.write(annotated_frame)
            frame_id += 1
    finally:
        capture.release()
        writer.release()

    LOGGER.info("Wrote %s annotated frames to %s.", frame_id, output_video)
    return frame_id


def draw_video_with_tracks(
    video_path: Path,
    trajectories_csv: Path,
    output_video: Path,
    trail_length: int = 30,
) -> int:
    """Render an annotated video from raw frames and trajectory CSV data."""
    video_path = video_path.expanduser()
    output_video = output_video.expanduser()
    output_video.parent.mkdir(parents=True, exist_ok=True)

    trajectories_by_frame = load_trajectories_by_frame(trajectories_csv)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"Could not determine video dimensions for: {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_video}")

    frame_id = 0
    track_history: dict[int, list[tuple[int, int]]] = {}
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            annotated_frame = draw_tracks_on_frame(
                frame=frame,
                tracks=trajectories_by_frame.get(frame_id, []),
                track_history=track_history,
                trail_length=trail_length,
            )
            writer.write(annotated_frame)
            frame_id += 1
    finally:
        capture.release()
        writer.release()

    LOGGER.info("Wrote %s annotated tracking frames to %s.", frame_id, output_video)
    return frame_id

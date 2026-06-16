"""Render BEV/world-space pedestrian trajectories as images and videos."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from calibration.bev_mapper import BEV_TRAJECTORY_COLUMNS, BevTrajectoryRecord

LOGGER = logging.getLogger(__name__)


def load_bev_records(bev_csv: Path) -> list[BevTrajectoryRecord]:
    """Load BEV trajectory records from CSV."""
    bev_csv = bev_csv.expanduser()
    if not bev_csv.is_file():
        raise FileNotFoundError(f"BEV trajectory CSV does not exist: {bev_csv}")

    records: list[BevTrajectoryRecord] = []
    with bev_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = set(BEV_TRAJECTORY_COLUMNS) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"BEV CSV is missing columns: {sorted(missing_columns)}")

        for row in reader:
            records.append(
                BevTrajectoryRecord(
                    frame_id=int(row["frame_id"]),
                    track_id=int(row["track_id"]),
                    image_x=float(row["image_x"]),
                    image_y=float(row["image_y"]),
                    world_x=float(row["world_x"]),
                    world_y=float(row["world_y"]),
                    confidence=float(row["confidence"]),
                )
            )

    return records


def world_to_pixel(
    world_x: float,
    world_y: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    width: int,
    height: int,
) -> tuple[int, int]:
    """Convert world coordinates into BEV canvas pixel coordinates."""
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("BEV bounds must have positive width and height.")

    normalized_x = (world_x - x_min) / (x_max - x_min)
    normalized_y = (world_y - y_min) / (y_max - y_min)
    pixel_x = int(round(normalized_x * (width - 1)))
    pixel_y = int(round((1.0 - normalized_y) * (height - 1)))
    return pixel_x, pixel_y


def make_blank_bev_canvas(width: int, height: int) -> np.ndarray:
    """Create a blank BEV canvas with light grid lines."""
    canvas = np.full((height, width, 3), fill_value=245, dtype=np.uint8)
    grid_color = (220, 220, 220)
    for x in range(0, width, 80):
        cv2.line(canvas, (x, 0), (x, height - 1), grid_color, 1)
    for y in range(0, height, 80):
        cv2.line(canvas, (0, y), (width - 1, y), grid_color, 1)
    return canvas


def draw_bev_records_on_canvas(
    canvas: np.ndarray,
    records: list[BevTrajectoryRecord],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    trail_history: dict[int, list[tuple[int, int]]] | None = None,
    trail_length: int = 30,
) -> np.ndarray:
    """Draw BEV points and optional per-track trails on a canvas."""
    height, width = canvas.shape[:2]
    history = trail_history if trail_history is not None else defaultdict(list)

    for record in records:
        point = world_to_pixel(
            world_x=record.world_x,
            world_y=record.world_y,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            width=width,
            height=height,
        )
        track_points = history.setdefault(record.track_id, [])
        track_points.append(point)
        if len(track_points) > trail_length:
            del track_points[:-trail_length]

        for start, end in zip(track_points[:-1], track_points[1:], strict=False):
            cv2.line(canvas, start, end, color=(0, 130, 255), thickness=2)

        cv2.circle(canvas, point, radius=5, color=(0, 80, 255), thickness=-1)
        cv2.putText(
            canvas,
            f"id {record.track_id}",
            (point[0] + 6, point[1] - 6),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.45,
            color=(20, 20, 20),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    return canvas


def draw_bev_image(
    records: list[BevTrajectoryRecord],
    output_path: Path,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    width: int,
    height: int,
    trail_length: int = 1000,
) -> None:
    """Draw all BEV trajectory points into a single summary image."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    canvas = make_blank_bev_canvas(width=width, height=height)
    draw_bev_records_on_canvas(
        canvas=canvas,
        records=records,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        trail_length=trail_length,
    )
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Could not write BEV image: {output_path}")
    LOGGER.info("Wrote BEV image to %s.", output_path)


def draw_bev_video(
    records: list[BevTrajectoryRecord],
    output_path: Path,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    width: int,
    height: int,
    fps: float,
    trail_length: int,
) -> int:
    """Draw frame-by-frame BEV trajectories into an MP4 video."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records_by_frame: dict[int, list[BevTrajectoryRecord]] = defaultdict(list)
    for record in records:
        records_by_frame[record.frame_id].append(record)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create BEV video: {output_path}")

    frame_count = max(records_by_frame, default=-1) + 1
    trail_history: dict[int, list[tuple[int, int]]] = {}
    try:
        for frame_id in range(frame_count):
            canvas = make_blank_bev_canvas(width=width, height=height)
            draw_bev_records_on_canvas(
                canvas=canvas,
                records=records_by_frame.get(frame_id, []),
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
                trail_history=trail_history,
                trail_length=trail_length,
            )
            cv2.putText(
                canvas,
                f"frame {frame_id}",
                (16, 28),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.7,
                color=(20, 20, 20),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            writer.write(canvas)
    finally:
        writer.release()

    LOGGER.info("Wrote %s BEV frames to %s.", frame_count, output_path)
    return frame_count

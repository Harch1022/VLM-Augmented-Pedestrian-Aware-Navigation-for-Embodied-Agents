"""Map tracked pedestrian trajectories from image coordinates into BEV/world coordinates."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from calibration.homography import transform_point
from tracking.trajectory_buffer import TRAJECTORY_COLUMNS

BEV_TRAJECTORY_COLUMNS = [
    "frame_id",
    "track_id",
    "image_x",
    "image_y",
    "world_x",
    "world_y",
    "confidence",
]


@dataclass(frozen=True)
class BevTrajectoryRecord:
    """One pedestrian bottom-center point mapped from image space to BEV/world space."""

    frame_id: int
    track_id: int
    image_x: float
    image_y: float
    world_x: float
    world_y: float
    confidence: float

    def to_csv_row(self) -> dict[str, int | float]:
        """Return a CSV-serializable BEV trajectory record."""
        return {
            "frame_id": self.frame_id,
            "track_id": self.track_id,
            "image_x": round(self.image_x, 3),
            "image_y": round(self.image_y, 3),
            "world_x": round(self.world_x, 6),
            "world_y": round(self.world_y, 6),
            "confidence": round(self.confidence, 6),
        }


def bottom_center(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    """Return the bbox bottom-center point used as the pedestrian ground contact proxy."""
    _ = y1
    return (x1 + x2) / 2.0, y2


def map_trajectory_row(row: dict[str, str], homography_matrix: np.ndarray) -> BevTrajectoryRecord:
    """Map one trajectory CSV row into a BEV trajectory record."""
    image_x, image_y = bottom_center(
        x1=float(row["x1"]),
        y1=float(row["y1"]),
        x2=float(row["x2"]),
        y2=float(row["y2"]),
    )
    world_x, world_y = transform_point((image_x, image_y), homography_matrix)
    return BevTrajectoryRecord(
        frame_id=int(row["frame_id"]),
        track_id=int(row["track_id"]),
        image_x=image_x,
        image_y=image_y,
        world_x=world_x,
        world_y=world_y,
        confidence=float(row["confidence"]),
    )


def map_trajectories_csv(
    trajectories_csv: Path,
    output_csv: Path,
    homography_matrix: np.ndarray,
) -> list[BevTrajectoryRecord]:
    """Map image-space trajectories into world/BEV coordinates and export CSV."""
    trajectories_csv = trajectories_csv.expanduser()
    output_csv = output_csv.expanduser()
    if not trajectories_csv.is_file():
        raise FileNotFoundError(f"Trajectory CSV does not exist: {trajectories_csv}")

    records: list[BevTrajectoryRecord] = []
    with trajectories_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = set(TRAJECTORY_COLUMNS) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Trajectory CSV is missing columns: {sorted(missing_columns)}")

        for row in reader:
            records.append(map_trajectory_row(row=row, homography_matrix=homography_matrix))

    write_bev_trajectories_csv(records=records, output_csv=output_csv)
    return records


def audit_bev_coordinate_ranges(
    records: list[BevTrajectoryRecord],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> dict[str, Any]:
    """Diagnose BEV coordinate ranges and count invalid or out-of-bounds points."""
    if x_min >= x_max:
        raise ValueError("x_min must be smaller than x_max.")
    if y_min >= y_max:
        raise ValueError("y_min must be smaller than y_max.")

    world_x = np.asarray([record.world_x for record in records], dtype=np.float64)
    world_y = np.asarray([record.world_y for record in records], dtype=np.float64)
    finite_mask = np.isfinite(world_x) & np.isfinite(world_y)
    in_bounds_mask = (
        finite_mask
        & (world_x >= x_min)
        & (world_x <= x_max)
        & (world_y >= y_min)
        & (world_y <= y_max)
    )

    nan_count = int(np.isnan(world_x).sum() + np.isnan(world_y).sum())
    inf_count = int(np.isinf(world_x).sum() + np.isinf(world_y).sum())
    out_of_bounds_count = int((~in_bounds_mask).sum())

    return {
        "bounds": {
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
        },
        "total_records": len(records),
        "finite_records": int(finite_mask.sum()),
        "nan_values": nan_count,
        "inf_values": inf_count,
        "out_of_bounds_records": out_of_bounds_count,
        "in_bounds_records": int(in_bounds_mask.sum()),
        "world_x": _coordinate_summary(world_x),
        "world_y": _coordinate_summary(world_y),
    }


def filter_bev_records_in_bounds(
    records: list[BevTrajectoryRecord],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> list[BevTrajectoryRecord]:
    """Keep only finite BEV records within the configured coordinate bounds."""
    return [
        record
        for record in records
        if (
            math.isfinite(record.world_x)
            and math.isfinite(record.world_y)
            and x_min <= record.world_x <= x_max
            and y_min <= record.world_y <= y_max
        )
    ]


def write_bev_trajectories_csv(records: list[BevTrajectoryRecord], output_csv: Path) -> None:
    """Write BEV trajectory records to CSV."""
    output_csv = output_csv.expanduser()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=BEV_TRAJECTORY_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_csv_row())


def _coordinate_summary(values: np.ndarray) -> dict[str, float | int | None]:
    """Return descriptive statistics for one coordinate array."""
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p1": None,
            "p5": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }

    percentiles = np.percentile(finite_values, [1, 5, 50, 95, 99])
    return {
        "count": int(finite_values.size),
        "mean": float(np.mean(finite_values)),
        "std": float(np.std(finite_values)),
        "min": float(np.min(finite_values)),
        "p1": float(percentiles[0]),
        "p5": float(percentiles[1]),
        "p50": float(percentiles[2]),
        "p95": float(percentiles[3]),
        "p99": float(percentiles[4]),
        "max": float(np.max(finite_values)),
    }

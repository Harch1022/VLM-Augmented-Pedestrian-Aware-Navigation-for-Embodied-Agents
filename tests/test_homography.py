"""Tests for Stage 4 homography and BEV mapping utilities."""

import numpy as np

from calibration.bev_mapper import (
    BevTrajectoryRecord,
    audit_bev_coordinate_ranges,
    bottom_center,
    filter_bev_records_in_bounds,
    map_trajectory_row,
)
from calibration.homography import compute_homography, transform_point, transform_points


def test_compute_homography_maps_square_corners() -> None:
    """A square-to-square homography should map corners exactly enough for calibration tests."""
    image_points = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
    world_points = [[0.0, 0.0], [2.0, 0.0], [2.0, 4.0], [0.0, 4.0]]

    matrix = compute_homography(image_points=image_points, world_points=world_points)
    mapped = transform_point((10.0, 10.0), matrix)

    assert np.allclose(mapped, (2.0, 4.0), atol=1e-6)


def test_transform_points_maps_multiple_points() -> None:
    """Batch point transformation should use the same homography semantics."""
    image_points = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
    world_points = [[0.0, 0.0], [2.0, 0.0], [2.0, 4.0], [0.0, 4.0]]
    matrix = compute_homography(image_points=image_points, world_points=world_points)

    mapped = transform_points([(0.0, 0.0), (5.0, 5.0)], matrix)

    assert np.allclose(mapped[0], (0.0, 0.0), atol=1e-6)
    assert np.allclose(mapped[1], (1.0, 2.0), atol=1e-6)


def test_bottom_center_uses_bbox_bottom_edge() -> None:
    """Pedestrian image point should be bbox bottom-center, not bbox center."""
    assert bottom_center(x1=10.0, y1=20.0, x2=30.0, y2=80.0) == (20.0, 80.0)


def test_map_trajectory_row_outputs_world_coordinates() -> None:
    """Trajectory rows should map bottom-center image points into world coordinates."""
    matrix = compute_homography(
        image_points=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
        world_points=[[0.0, 0.0], [2.0, 0.0], [2.0, 4.0], [0.0, 4.0]],
    )
    row = {
        "frame_id": "7",
        "track_id": "2",
        "x1": "4.0",
        "y1": "1.0",
        "x2": "6.0",
        "y2": "5.0",
        "cx": "5.0",
        "cy": "3.0",
        "confidence": "0.9",
    }

    record = map_trajectory_row(row=row, homography_matrix=matrix)

    assert record.frame_id == 7
    assert record.track_id == 2
    assert record.image_x == 5.0
    assert record.image_y == 5.0
    assert np.allclose((record.world_x, record.world_y), (1.0, 2.0), atol=1e-6)


def test_bev_audit_counts_invalid_and_out_of_bounds_records() -> None:
    """BEV audit should summarize finite stats and count invalid/out-of-range points."""
    records = [
        BevTrajectoryRecord(0, 1, 10.0, 20.0, 0.0, 1.0, 0.9),
        BevTrajectoryRecord(1, 1, 10.0, 20.0, 2.0, 3.0, 0.9),
        BevTrajectoryRecord(2, 1, 10.0, 20.0, 100.0, 3.0, 0.9),
        BevTrajectoryRecord(3, 1, 10.0, 20.0, float("nan"), 3.0, 0.9),
        BevTrajectoryRecord(4, 1, 10.0, 20.0, 1.0, float("inf"), 0.9),
    ]

    audit = audit_bev_coordinate_ranges(records, x_min=-5.0, x_max=5.0, y_min=0.0, y_max=5.0)

    assert audit["total_records"] == 5
    assert audit["finite_records"] == 3
    assert audit["nan_values"] == 1
    assert audit["inf_values"] == 1
    assert audit["out_of_bounds_records"] == 3
    assert audit["in_bounds_records"] == 2
    assert audit["world_x"]["count"] == 4


def test_filter_bev_records_keeps_only_finite_in_bounds_points() -> None:
    """Filtering should be explicit and keep only finite records within configured bounds."""
    records = [
        BevTrajectoryRecord(0, 1, 10.0, 20.0, 0.0, 1.0, 0.9),
        BevTrajectoryRecord(1, 1, 10.0, 20.0, 100.0, 1.0, 0.9),
        BevTrajectoryRecord(2, 1, 10.0, 20.0, 0.0, float("nan"), 0.9),
    ]

    filtered = filter_bev_records_in_bounds(
        records,
        x_min=-5.0,
        x_max=5.0,
        y_min=0.0,
        y_max=5.0,
    )

    assert filtered == [records[0]]

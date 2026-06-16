"""Homography calibration helpers for image-to-world mapping.

The Stage 4 calibration module computes a planar homography from user-provided
image points to world/BEV points, then applies that transform to pedestrian
bottom-center image coordinates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def load_calibration_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML calibration configuration."""
    config_path = config_path.expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Calibration config does not exist: {config_path}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Calibration config must contain a mapping: {config_path}")
    return config


def points_to_array(points: list[list[float]] | list[tuple[float, float]], name: str) -> np.ndarray:
    """Validate and convert a point list into an OpenCV-compatible array."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must be an Nx2 point list.")
    if array.shape[0] < 4:
        raise ValueError(f"{name} must contain at least 4 points.")
    return array


def compute_homography(
    image_points: list[list[float]] | list[tuple[float, float]],
    world_points: list[list[float]] | list[tuple[float, float]],
) -> np.ndarray:
    """Compute a homography matrix from image points to world/BEV points."""
    image_array = points_to_array(image_points, "image_points")
    world_array = points_to_array(world_points, "world_points")
    if image_array.shape != world_array.shape:
        raise ValueError("image_points and world_points must have the same shape.")

    homography_matrix, _ = cv2.findHomography(image_array, world_array, method=0)
    if homography_matrix is None:
        raise RuntimeError("OpenCV could not compute a homography matrix.")
    return homography_matrix.astype(np.float64)


def transform_point(
    point: tuple[float, float],
    homography_matrix: np.ndarray,
) -> tuple[float, float]:
    """Apply a homography matrix to a single 2D point."""
    matrix = np.asarray(homography_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("homography_matrix must have shape 3x3.")

    source = np.asarray([[[point[0], point[1]]]], dtype=np.float64)
    transformed = cv2.perspectiveTransform(source, matrix)[0, 0]
    return float(transformed[0]), float(transformed[1])


def transform_points(
    points: list[tuple[float, float]],
    homography_matrix: np.ndarray,
) -> list[tuple[float, float]]:
    """Apply a homography matrix to multiple 2D points."""
    return [transform_point(point, homography_matrix) for point in points]


def get_calibration_points(config: dict[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
    """Read image/world calibration points from config."""
    calibration = config.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError("Config must contain a 'calibration' mapping.")

    image_points = calibration.get("image_points")
    world_points = calibration.get("world_points")
    if not isinstance(image_points, list) or not isinstance(world_points, list):
        raise ValueError("calibration.image_points and calibration.world_points must be lists.")

    points_to_array(image_points, "calibration.image_points")
    points_to_array(world_points, "calibration.world_points")
    return image_points, world_points


def compute_homography_from_config(config: dict[str, Any]) -> np.ndarray:
    """Compute an image-to-world homography from a loaded config mapping."""
    image_points, world_points = get_calibration_points(config)
    return compute_homography(image_points=image_points, world_points=world_points)

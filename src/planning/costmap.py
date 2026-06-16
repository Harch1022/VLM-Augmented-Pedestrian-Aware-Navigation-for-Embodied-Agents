"""2D BEV grid costmap for pedestrian-aware planning."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class WorldPoint:
    """Point in BEV/world coordinates."""

    x: float
    y: float


@dataclass(frozen=True)
class GridPoint:
    """Cell index in row/column grid coordinates."""

    row: int
    col: int


@dataclass(frozen=True)
class StaticObstacle:
    """Axis-aligned rectangular obstacle in world coordinates."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float


class GridCostmap:
    """2D costmap with static obstacles and dynamic pedestrian risk cells."""

    def __init__(
        self,
        width_cells: int,
        height_cells: int,
        resolution_meters: float,
        origin_x: float,
        origin_y: float,
        obstacle_cost: int = 255,
        pedestrian_risk_cost: int = 180,
    ) -> None:
        if width_cells <= 0 or height_cells <= 0:
            raise ValueError("Costmap dimensions must be positive.")
        if resolution_meters <= 0.0:
            raise ValueError("resolution_meters must be positive.")

        self.width_cells = width_cells
        self.height_cells = height_cells
        self.resolution_meters = resolution_meters
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.obstacle_cost = obstacle_cost
        self.pedestrian_risk_cost = pedestrian_risk_cost
        self.grid = np.zeros((height_cells, width_cells), dtype=np.float32)
        self.pedestrian_points: list[WorldPoint] = []
        self.num_predictions_out_of_bounds = 0
        self.num_inflated_obstacle_cells = 0

    def world_to_grid(self, point: WorldPoint) -> GridPoint | None:
        """Convert a world point to a grid cell, returning None if out of bounds."""
        col = int(math.floor((point.x - self.origin_x) / self.resolution_meters))
        row = int(math.floor((point.y - self.origin_y) / self.resolution_meters))
        if row < 0 or row >= self.height_cells or col < 0 or col >= self.width_cells:
            return None
        return GridPoint(row=row, col=col)

    def grid_to_world(self, point: GridPoint) -> WorldPoint:
        """Convert a grid cell center to world coordinates."""
        return WorldPoint(
            x=self.origin_x + (point.col + 0.5) * self.resolution_meters,
            y=self.origin_y + (point.row + 0.5) * self.resolution_meters,
        )

    def is_traversable(self, point: GridPoint) -> bool:
        """Return whether a cell can be traversed by the planner."""
        if not self.is_inside(point):
            return False
        return not self.is_obstacle(point)

    def is_obstacle(self, point: GridPoint, obstacle_threshold: float | None = None) -> bool:
        """Return whether a cell is an obstacle at the given threshold."""
        if point.row < 0 or point.row >= self.height_cells:
            return True
        if point.col < 0 or point.col >= self.width_cells:
            return True
        threshold = self.obstacle_cost if obstacle_threshold is None else obstacle_threshold
        return self.grid[point.row, point.col] >= threshold

    def add_static_obstacle(self, obstacle: StaticObstacle) -> None:
        """Rasterize a rectangular static obstacle into obstacle-cost cells."""
        min_grid = self.world_to_grid(WorldPoint(obstacle.x_min, obstacle.y_min))
        max_grid = self.world_to_grid(WorldPoint(obstacle.x_max, obstacle.y_max))
        if min_grid is None and max_grid is None:
            return

        min_col = max(0, int(math.floor((obstacle.x_min - self.origin_x) / self.resolution_meters)))
        max_col = min(
            self.width_cells - 1,
            int(math.floor((obstacle.x_max - self.origin_x) / self.resolution_meters)),
        )
        min_row = max(0, int(math.floor((obstacle.y_min - self.origin_y) / self.resolution_meters)))
        max_row = min(
            self.height_cells - 1,
            int(math.floor((obstacle.y_max - self.origin_y) / self.resolution_meters)),
        )
        if min_col <= max_col and min_row <= max_row:
            self.grid[min_row : max_row + 1, min_col : max_col + 1] = self.obstacle_cost

    def add_pedestrian_risk(
        self,
        point: WorldPoint,
        radius_meters: float,
        hard_obstacle: bool = False,
    ) -> None:
        """Add inflated risk or obstacle cells around a predicted pedestrian point."""
        center = self.world_to_grid(point)
        if center is None:
            self.num_predictions_out_of_bounds += 1
            return

        self.pedestrian_points.append(point)
        radius_cells = max(0, int(math.ceil(radius_meters / self.resolution_meters)))
        inflation_cost = self.obstacle_cost if hard_obstacle else self.pedestrian_risk_cost
        for row in range(center.row - radius_cells, center.row + radius_cells + 1):
            for col in range(center.col - radius_cells, center.col + radius_cells + 1):
                grid_point = GridPoint(row=row, col=col)
                if not self.is_inside(grid_point):
                    continue
                world_point = self.grid_to_world(grid_point)
                if euclidean_distance(point, world_point) <= radius_meters:
                    previous_cost = self.grid[row, col]
                    self.grid[row, col] = max(previous_cost, inflation_cost)
                    if previous_cost < self.obstacle_cost <= self.grid[row, col]:
                        self.num_inflated_obstacle_cells += 1

    def is_inside(self, point: GridPoint) -> bool:
        """Return whether a grid point is inside the map."""
        return 0 <= point.row < self.height_cells and 0 <= point.col < self.width_cells

    def cost_at(self, point: GridPoint) -> float:
        """Return the cost at a grid point, treating out-of-bounds as obstacle cost."""
        if not self.is_inside(point):
            return float(self.obstacle_cost)
        return float(self.grid[point.row, point.col])


def load_predicted_pedestrian_points(predictions_csv: Path) -> list[WorldPoint]:
    """Load predicted pedestrian points from prediction CSV."""
    predictions_csv = predictions_csv.expanduser()
    if not predictions_csv.is_file():
        raise FileNotFoundError(f"Prediction CSV does not exist: {predictions_csv}")

    points: list[WorldPoint] = []
    with predictions_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"pred_x", "pred_y"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Prediction CSV is missing columns: {sorted(missing_columns)}")
        for row in reader:
            points.append(WorldPoint(x=float(row["pred_x"]), y=float(row["pred_y"])))
    return points


def build_costmap_from_predictions(
    predictions_csv: Path,
    width_cells: int,
    height_cells: int,
    resolution_meters: float,
    origin_x: float,
    origin_y: float,
    pedestrian_radius_meters: float,
    static_obstacles: list[StaticObstacle],
    obstacle_cost: int = 255,
    pedestrian_risk_cost: int = 180,
    hard_obstacle: bool = False,
) -> GridCostmap:
    """Create a costmap from static obstacles and predicted pedestrian points."""
    costmap = GridCostmap(
        width_cells=width_cells,
        height_cells=height_cells,
        resolution_meters=resolution_meters,
        origin_x=origin_x,
        origin_y=origin_y,
        obstacle_cost=obstacle_cost,
        pedestrian_risk_cost=pedestrian_risk_cost,
    )
    for obstacle in static_obstacles:
        costmap.add_static_obstacle(obstacle)
    for point in load_predicted_pedestrian_points(predictions_csv):
        costmap.add_pedestrian_risk(
            point,
            radius_meters=pedestrian_radius_meters,
            hard_obstacle=hard_obstacle,
        )
    return costmap


def euclidean_distance(point_a: WorldPoint, point_b: WorldPoint) -> float:
    """Return Euclidean distance between two world points."""
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)

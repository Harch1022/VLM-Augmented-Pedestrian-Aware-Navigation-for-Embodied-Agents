"""A* path planning over a 2D grid costmap."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from planning.costmap import GridCostmap, GridPoint


@dataclass(frozen=True)
class PlanResult:
    """Path planning result."""

    success: bool
    path: list[GridPoint]
    total_cost: float
    expanded_nodes: int
    message: str


@dataclass(frozen=True)
class FreeSpaceComponents:
    """Connected components over traversable costmap cells."""

    component_ids: list[list[int]]
    component_sizes: dict[int, int]
    num_free_cells: int
    num_obstacle_cells: int
    total_cells: int

    @property
    def num_components(self) -> int:
        """Return the number of free-space components."""
        return len(self.component_sizes)

    @property
    def largest_component_size(self) -> int:
        """Return the largest free-space component size in cells."""
        return max(self.component_sizes.values(), default=0)

    @property
    def largest_component_id(self) -> int | None:
        """Return the id of the largest component."""
        if not self.component_sizes:
            return None
        return max(
            self.component_sizes,
            key=lambda component_id: self.component_sizes[component_id],
        )

    @property
    def free_cell_ratio(self) -> float:
        """Return free-cell ratio over the whole grid."""
        return 0.0 if self.total_cells <= 0 else self.num_free_cells / self.total_cells

    @property
    def obstacle_cell_ratio(self) -> float:
        """Return obstacle-cell ratio over the whole grid."""
        return 0.0 if self.total_cells <= 0 else self.num_obstacle_cells / self.total_cells

    def component_id_at(self, point: GridPoint | None) -> int | None:
        """Return component id for a grid point, or None for blocked/out-of-bounds."""
        if point is None:
            return None
        if point.row < 0 or point.row >= len(self.component_ids):
            return None
        if not self.component_ids or point.col < 0 or point.col >= len(self.component_ids[0]):
            return None
        component_id = self.component_ids[point.row][point.col]
        return None if component_id <= 0 else component_id


def astar_plan(
    costmap: GridCostmap,
    start: GridPoint,
    goal: GridPoint,
    allow_diagonal: bool = True,
) -> PlanResult:
    """Plan a path from start to goal using A*."""
    if not costmap.is_traversable(start):
        return PlanResult(False, [], 0.0, 0, "start is not traversable")
    if not costmap.is_traversable(goal):
        return PlanResult(False, [], 0.0, 0, "goal is not traversable")

    open_heap: list[tuple[float, int, GridPoint]] = []
    heapq.heappush(open_heap, (0.0, 0, start))
    came_from: dict[GridPoint, GridPoint] = {}
    g_score: dict[GridPoint, float] = {start: 0.0}
    visited: set[GridPoint] = set()
    tie_breaker = 1

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            path = reconstruct_path(came_from, current)
            return PlanResult(True, path, g_score[current], len(visited), "success")

        for neighbor, step_cost in iter_neighbors(current, allow_diagonal):
            if not costmap.is_traversable(neighbor):
                continue
            cell_cost = float(costmap.grid[neighbor.row, neighbor.col]) / max(
                costmap.obstacle_cost,
                1,
            )
            tentative_g = g_score[current] + step_cost + cell_cost
            if tentative_g >= g_score.get(neighbor, float("inf")):
                continue
            came_from[neighbor] = current
            g_score[neighbor] = tentative_g
            priority = tentative_g + heuristic(neighbor, goal)
            heapq.heappush(open_heap, (priority, tie_breaker, neighbor))
            tie_breaker += 1

    return PlanResult(False, [], 0.0, len(visited), "goal is unreachable")


def iter_neighbors(point: GridPoint, allow_diagonal: bool) -> list[tuple[GridPoint, float]]:
    """Return neighbor cells and movement costs."""
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if allow_diagonal:
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    neighbors = []
    for row_offset, col_offset in offsets:
        cost = math.sqrt(2.0) if row_offset != 0 and col_offset != 0 else 1.0
        neighbors.append((GridPoint(point.row + row_offset, point.col + col_offset), cost))
    return neighbors


def heuristic(point: GridPoint, goal: GridPoint) -> float:
    """Euclidean heuristic in grid coordinates."""
    return math.hypot(point.row - goal.row, point.col - goal.col)


def reconstruct_path(came_from: dict[GridPoint, GridPoint], current: GridPoint) -> list[GridPoint]:
    """Reconstruct path from A* parent links."""
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def find_nearest_free_goal(
    costmap: GridCostmap,
    original_goal: GridPoint,
    max_search_radius: int,
    components: FreeSpaceComponents | None = None,
    required_component_id: int | None = None,
    prefer_largest_free_component: bool = False,
) -> GridPoint | None:
    """Find the nearest traversable goal cell around an obstructed goal."""
    return find_nearest_free_cell(
        costmap=costmap,
        target_cell=original_goal,
        max_search_radius=max_search_radius,
        components=components,
        required_component_id=required_component_id,
        prefer_largest_free_component=prefer_largest_free_component,
    )


def find_nearest_free_cell(
    costmap: GridCostmap,
    target_cell: GridPoint,
    max_search_radius: int,
    components: FreeSpaceComponents | None = None,
    required_component_id: int | None = None,
    prefer_largest_free_component: bool = False,
) -> GridPoint | None:
    """Find the nearest traversable cell around a target grid cell."""
    if max_search_radius < 0:
        raise ValueError("max_search_radius must be non-negative.")
    component_filter = required_component_id
    if component_filter is None and prefer_largest_free_component and components is not None:
        component_filter = components.largest_component_id
    if is_allowed_free_cell(
        costmap=costmap,
        candidate=target_cell,
        components=components,
        required_component_id=component_filter,
    ):
        return target_cell

    best_candidate: tuple[float, int, int, GridPoint] | None = None
    for radius in range(1, max_search_radius + 1):
        candidates: list[GridPoint] = []
        for row in range(target_cell.row - radius, target_cell.row + radius + 1):
            for col in range(target_cell.col - radius, target_cell.col + radius + 1):
                if max(abs(row - target_cell.row), abs(col - target_cell.col)) != radius:
                    continue
                candidate = GridPoint(row=row, col=col)
                if is_allowed_free_cell(
                    costmap=costmap,
                    candidate=candidate,
                    components=components,
                    required_component_id=component_filter,
                ):
                    candidates.append(candidate)
        for candidate in candidates:
            distance = heuristic(candidate, target_cell)
            ranked = (distance, candidate.row, candidate.col, candidate)
            if best_candidate is None or ranked < best_candidate:
                best_candidate = ranked
        if best_candidate is not None:
            return best_candidate[3]
    return None


def is_allowed_free_cell(
    costmap: GridCostmap,
    candidate: GridPoint,
    components: FreeSpaceComponents | None = None,
    required_component_id: int | None = None,
) -> bool:
    """Return whether a candidate is free and optionally in the required component."""
    if not costmap.is_traversable(candidate):
        return False
    if required_component_id is None:
        return True
    if components is None:
        return True
    return components.component_id_at(candidate) == required_component_id


def label_free_space_components(
    costmap: GridCostmap,
    obstacle_threshold: float | None = None,
    allow_diagonal: bool = True,
) -> FreeSpaceComponents:
    """Label connected components of traversable cells in the costmap."""
    component_ids = [
        [0 for _ in range(costmap.width_cells)] for _ in range(costmap.height_cells)
    ]
    component_sizes: dict[int, int] = {}
    component_id = 0
    num_free_cells = 0
    total_cells = costmap.width_cells * costmap.height_cells

    for row in range(costmap.height_cells):
        for col in range(costmap.width_cells):
            point = GridPoint(row=row, col=col)
            if costmap.is_obstacle(point, obstacle_threshold):
                continue
            num_free_cells += 1
            if component_ids[row][col] != 0:
                continue
            component_id += 1
            size = flood_fill_component(
                costmap=costmap,
                start=point,
                component_id=component_id,
                component_ids=component_ids,
                obstacle_threshold=obstacle_threshold,
                allow_diagonal=allow_diagonal,
            )
            component_sizes[component_id] = size

    return FreeSpaceComponents(
        component_ids=component_ids,
        component_sizes=component_sizes,
        num_free_cells=num_free_cells,
        num_obstacle_cells=total_cells - num_free_cells,
        total_cells=total_cells,
    )


def flood_fill_component(
    costmap: GridCostmap,
    start: GridPoint,
    component_id: int,
    component_ids: list[list[int]],
    obstacle_threshold: float | None,
    allow_diagonal: bool,
) -> int:
    """Flood-fill one free-space component."""
    stack = [start]
    component_ids[start.row][start.col] = component_id
    size = 0
    while stack:
        current = stack.pop()
        size += 1
        for neighbor, _ in iter_neighbors(current, allow_diagonal=allow_diagonal):
            if not costmap.is_inside(neighbor):
                continue
            if component_ids[neighbor.row][neighbor.col] != 0:
                continue
            if costmap.is_obstacle(neighbor, obstacle_threshold):
                continue
            component_ids[neighbor.row][neighbor.col] = component_id
            stack.append(neighbor)
    return size

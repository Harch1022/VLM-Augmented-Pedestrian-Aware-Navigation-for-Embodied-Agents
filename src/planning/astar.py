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
) -> GridPoint | None:
    """Find the nearest traversable goal cell around an obstructed goal."""
    if max_search_radius < 0:
        raise ValueError("max_search_radius must be non-negative.")
    if costmap.is_traversable(original_goal):
        return original_goal

    best_candidate: tuple[float, int, int, GridPoint] | None = None
    for radius in range(1, max_search_radius + 1):
        candidates: list[GridPoint] = []
        for row in range(original_goal.row - radius, original_goal.row + radius + 1):
            for col in range(original_goal.col - radius, original_goal.col + radius + 1):
                if max(abs(row - original_goal.row), abs(col - original_goal.col)) != radius:
                    continue
                candidate = GridPoint(row=row, col=col)
                if costmap.is_traversable(candidate):
                    candidates.append(candidate)
        for candidate in candidates:
            distance = heuristic(candidate, original_goal)
            ranked = (distance, candidate.row, candidate.col, candidate)
            if best_candidate is None or ranked < best_candidate:
                best_candidate = ranked
        if best_candidate is not None:
            return best_candidate[3]
    return None

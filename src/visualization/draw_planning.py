"""Visualization for dynamic costmap and A* planning results."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from planning.astar import PlanResult
from planning.costmap import GridCostmap, GridPoint, WorldPoint

_MPL_CONFIG_DIR = Path(os.environ.get("MPLCONFIGDIR", "outputs/logs/matplotlib")).expanduser()
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))


def draw_planning_result(
    costmap: GridCostmap,
    plan: PlanResult,
    start: GridPoint | None,
    goal: GridPoint | None,
    output_path: Path,
    obstacle_threshold: float | None = None,
    original_start: GridPoint | None = None,
    adjusted_start: GridPoint | None = None,
    original_goal: GridPoint | None = None,
    adjusted_goal: GridPoint | None = None,
    planner_message: str | None = None,
) -> None:
    """Draw costmap, pedestrian risk cells, and planned path."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt = _load_pyplot()
    figure, axis = plt.subplots(figsize=(8, 7))
    axis.imshow(costmap.grid, origin="lower", cmap="magma")
    threshold = costmap.obstacle_cost if obstacle_threshold is None else obstacle_threshold
    obstacle_mask = np.ma.masked_where(costmap.grid < threshold, costmap.grid)
    risk_mask = np.ma.masked_where(
        (costmap.grid <= 0) | (costmap.grid >= threshold),
        costmap.grid,
    )
    axis.imshow(risk_mask, origin="lower", cmap="Wistia", alpha=0.55)
    axis.imshow(obstacle_mask, origin="lower", cmap="gray_r", alpha=0.75)

    if plan.path:
        xs = [point.col for point in plan.path]
        ys = [point.row for point in plan.path]
        axis.plot(xs, ys, color="#00e5ff", linewidth=3.5, label="planned path", zorder=5)

    if original_start is not None and adjusted_start is not None:
        axis.scatter(
            [original_start.col],
            [original_start.row],
            facecolors="none",
            edgecolors="#32d74b",
            linewidths=2.2,
            s=190,
            marker="s",
            label="original start",
            zorder=6,
        )
    if start is not None:
        start_label = "adjusted start" if adjusted_start is not None else "start"
        axis.scatter(
            [start.col],
            [start.row],
            color="lime",
            edgecolor="black",
            s=130,
            label=start_label,
            zorder=6,
        )
    if original_goal is not None and adjusted_goal is not None:
        axis.scatter(
            [original_goal.col],
            [original_goal.row],
            facecolors="none",
            edgecolors="#ff3b30",
            linewidths=2.2,
            s=190,
            marker="o",
            label="original goal",
            zorder=6,
        )
    if goal is not None:
        goal_label = "adjusted goal" if adjusted_goal is not None else "goal"
        axis.scatter(
            [goal.col],
            [goal.row],
            color="white",
            edgecolor="black",
            s=170,
            marker="*",
            label=goal_label,
            zorder=6,
        )
    title = "Dynamic Costmap and A* Path"
    if planner_message in {"start_goal_disconnected", "no_connected_goal_nearby"}:
        title = f"Planning failed: {planner_message}"
    elif plan.path and any(costmap.is_obstacle(point, threshold) for point in plan.path):
        title = "Unsafe path: collision on planned route"
    elif not plan.success:
        title = f"Planning failed: {plan.message}"
    axis.set_title(title)
    axis.set_xlabel("grid col")
    axis.set_ylabel("grid row")
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def path_to_world_points(costmap: GridCostmap, path: list[GridPoint]) -> list[WorldPoint]:
    """Convert a grid path to world-coordinate cell centers."""
    return [costmap.grid_to_world(point) for point in path]


def _load_pyplot() -> Any:
    """Import pyplot after MPLCONFIGDIR has been pointed at a writable path."""
    import matplotlib.pyplot as plt

    return plt

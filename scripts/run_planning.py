"""Run Stage 8 dynamic costmap and A* planning."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for planning."""
    parser = argparse.ArgumentParser(description="Run dynamic costmap A* planning.")
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Prediction CSV with pred_x/pred_y pedestrian points.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/planner.yaml"))
    parser.add_argument(
        "--risk-json",
        type=Path,
        default=Path("reports/vlm_risk/risk_assessment.json"),
    )
    parser.add_argument("--start-x", type=float, default=None)
    parser.add_argument("--start-y", type=float, default=None)
    parser.add_argument("--goal-x", type=float, default=None)
    parser.add_argument("--goal-y", type=float, default=None)
    parser.add_argument(
        "--hard-obstacle",
        action="store_true",
        default=None,
        help="Treat inflated pedestrian risk cells as hard obstacles.",
    )
    parser.add_argument(
        "--safety-radius",
        type=float,
        default=None,
        help="Pedestrian inflation radius in meters.",
    )
    parser.add_argument(
        "--obstacle-threshold",
        type=float,
        default=None,
        help="Cell cost threshold counted as collision/obstacle in metrics.",
    )
    parser.add_argument(
        "--auto-adjust-goal",
        action="store_true",
        help="Search for the nearest safe goal cell when the requested goal is blocked.",
    )
    parser.add_argument(
        "--max-goal-search-radius",
        type=int,
        default=None,
        help="Maximum grid-cell radius used by --auto-adjust-goal.",
    )
    parser.add_argument(
        "--output-figure",
        type=Path,
        default=Path("outputs/figures/planning_result.png"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("outputs/predictions/planned_path.csv"),
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=Path("outputs/logs/planning_metrics.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Build costmap, run A*, apply risk policy, and write artifacts."""
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from planning.astar import astar_plan, find_nearest_free_goal
    from planning.costmap import (
        StaticObstacle,
        WorldPoint,
        build_costmap_from_predictions,
    )
    from visualization.draw_planning import draw_planning_result, path_to_world_points

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("run_planning")

    config = load_yaml(args.config)
    costmap_config = config.get("costmap", {})
    planner_config = config.get("planner", {})
    robot_config = config.get("robot", {})

    start = WorldPoint(
        x=args.start_x if args.start_x is not None else float(robot_config.get("start_x", 0.0)),
        y=args.start_y if args.start_y is not None else float(robot_config.get("start_y", 0.0)),
    )
    goal = WorldPoint(
        x=args.goal_x if args.goal_x is not None else float(robot_config.get("goal_x", 0.0)),
        y=args.goal_y if args.goal_y is not None else float(robot_config.get("goal_y", 10.0)),
    )
    static_obstacles = [
        StaticObstacle(
            x_min=float(item["x_min"]),
            x_max=float(item["x_max"]),
            y_min=float(item["y_min"]),
            y_max=float(item["y_max"]),
        )
        for item in costmap_config.get("static_obstacles", [])
    ]
    hard_obstacle = (
        bool(costmap_config.get("hard_obstacle", False))
        if args.hard_obstacle is None
        else args.hard_obstacle
    )
    safety_radius = (
        float(
            costmap_config.get(
                "safety_radius_meters",
                costmap_config.get("pedestrian_radius_meters", 0.8),
            )
        )
        if args.safety_radius is None
        else args.safety_radius
    )
    obstacle_threshold = (
        float(costmap_config.get("obstacle_threshold", costmap_config.get("obstacle_cost", 255)))
        if args.obstacle_threshold is None
        else args.obstacle_threshold
    )
    max_goal_search_radius = (
        int(planner_config.get("max_goal_search_radius", 20))
        if args.max_goal_search_radius is None
        else args.max_goal_search_radius
    )
    costmap = build_costmap_from_predictions(
        predictions_csv=args.predictions,
        width_cells=int(costmap_config.get("width_cells", 120)),
        height_cells=int(costmap_config.get("height_cells", 120)),
        resolution_meters=float(costmap_config.get("resolution_meters", 0.2)),
        origin_x=float(costmap_config.get("origin_x", -12.0)),
        origin_y=float(costmap_config.get("origin_y", -1.0)),
        pedestrian_radius_meters=safety_radius,
        static_obstacles=static_obstacles,
        obstacle_cost=int(costmap_config.get("obstacle_cost", 255)),
        pedestrian_risk_cost=int(costmap_config.get("pedestrian_risk_cost", 180)),
        hard_obstacle=hard_obstacle,
    )
    start_grid = costmap.world_to_grid(start)
    goal_grid = costmap.world_to_grid(goal)
    start_in_obstacle = bool(
        start_grid is None or costmap.is_obstacle(start_grid, obstacle_threshold)
    )
    goal_in_obstacle = bool(
        goal_grid is None or costmap.is_obstacle(goal_grid, obstacle_threshold)
    )
    start_cost = float(
        costmap.cost_at(start_grid) if start_grid is not None else costmap.obstacle_cost
    )
    goal_cost = float(
        costmap.cost_at(goal_grid) if goal_grid is not None else costmap.obstacle_cost
    )
    adjusted_goal_grid = None
    effective_goal_grid = goal_grid
    goal_adjusted = False
    goal_adjustment_distance_grid = None
    goal_adjustment_distance_world = None

    if start_grid is None:
        plan = make_failed_plan("start_out_of_bounds")
    elif goal_grid is None:
        plan = make_failed_plan("goal_out_of_bounds")
    elif start_in_obstacle:
        plan = make_failed_plan("start_in_obstacle")
    elif goal_in_obstacle:
        if args.auto_adjust_goal:
            adjusted_goal_grid = find_nearest_free_goal(
                costmap=costmap,
                original_goal=goal_grid,
                max_search_radius=max_goal_search_radius,
            )
            if adjusted_goal_grid is None:
                plan = make_failed_plan("no_free_goal_nearby")
            else:
                effective_goal_grid = adjusted_goal_grid
                goal_adjusted = True
                goal_distances = compute_goal_adjustment_distances(
                    costmap=costmap,
                    original_goal=goal_grid,
                    adjusted_goal=adjusted_goal_grid,
                )
                goal_adjustment_distance_grid = goal_distances["grid"]
                goal_adjustment_distance_world = goal_distances["world"]
                plan = astar_plan(
                    costmap=costmap,
                    start=start_grid,
                    goal=adjusted_goal_grid,
                    allow_diagonal=bool(planner_config.get("allow_diagonal", True)),
                )
        else:
            plan = make_failed_plan("goal_in_obstacle")
    else:
        plan = astar_plan(
            costmap=costmap,
            start=start_grid,
            goal=effective_goal_grid,
            allow_diagonal=bool(planner_config.get("allow_diagonal", True)),
        )
    world_path = path_to_world_points(costmap, plan.path)
    write_path_csv(world_path, args.output_path)
    draw_planning_result(
        costmap=costmap,
        plan=plan,
        start=start_grid,
        goal=effective_goal_grid,
        original_goal=goal_grid,
        adjusted_goal=adjusted_goal_grid,
        output_path=args.output_figure,
        obstacle_threshold=obstacle_threshold,
    )

    risk_level = load_risk_level(args.risk_json)
    metrics = compute_planning_metrics(
        costmap=costmap,
        grid_path=plan.path,
        world_path=world_path,
        pedestrian_points=costmap.pedestrian_points,
        collision_distance=float(costmap_config.get("collision_distance", 0.5)),
        obstacle_threshold=obstacle_threshold,
        path_found=plan.success,
    )
    planner_message = resolve_planner_message(
        plan_message=plan.message,
        path_found=metrics["path_found"],
        collision_flag=metrics["collision_flag"],
        start_in_obstacle=start_in_obstacle,
        goal_in_obstacle=goal_in_obstacle and not goal_adjusted,
    )
    metrics.update(
        {
            "risk_level": risk_level,
            "final_action": resolve_final_action(
                risk_level=risk_level,
                safe_path_flag=metrics["safe_path_flag"],
                planner_message=planner_message,
            ),
            "expanded_nodes": int(plan.expanded_nodes),
            "planner_message": planner_message,
            "start_in_obstacle": start_in_obstacle,
            "goal_in_obstacle": goal_in_obstacle,
            "start_cost": start_cost,
            "goal_cost": goal_cost,
            "hard_obstacle": hard_obstacle,
            "safety_radius": safety_radius,
            "obstacle_threshold": obstacle_threshold,
            "num_pedestrian_points": int(len(costmap.pedestrian_points)),
            "num_inflated_obstacle_cells": int(costmap.num_inflated_obstacle_cells),
            "num_predictions_out_of_bounds": int(costmap.num_predictions_out_of_bounds),
            "auto_adjust_goal": bool(args.auto_adjust_goal),
            "max_goal_search_radius": int(max_goal_search_radius),
            "original_goal_grid": grid_point_to_dict(goal_grid),
            "adjusted_goal_grid": grid_point_to_dict(adjusted_goal_grid),
            "goal_adjusted": bool(goal_adjusted),
            "goal_adjustment_distance_grid": goal_adjustment_distance_grid,
            "goal_adjustment_distance_world": goal_adjustment_distance_world,
        }
    )
    write_json(metrics, args.metrics_json)
    logger.info("Wrote planned path to %s.", args.output_path)
    logger.info("Wrote planning figure to %s.", args.output_figure)
    logger.info("Wrote planning metrics to %s: %s", args.metrics_json, metrics)


def compute_planning_metrics(
    costmap,
    grid_path: list,
    world_path: list,
    pedestrian_points: list,
    collision_distance: float,
    obstacle_threshold: float,
    path_found: bool,
) -> dict[str, float | bool | int]:
    """Compute lightweight planning metrics."""
    path_length = 0.0
    for point_a, point_b in zip(world_path[:-1], world_path[1:], strict=False):
        path_length += point_distance(point_a, point_b)

    if world_path and pedestrian_points:
        min_distance = min(
            point_distance(path_point, pedestrian_point)
            for path_point in world_path
            for pedestrian_point in pedestrian_points
        )
    else:
        min_distance = None

    num_collision_cells = sum(
        1 for point in grid_path if costmap.is_obstacle(point, obstacle_threshold)
    )
    distance_collision = min_distance is not None and min_distance < collision_distance
    cell_collision = num_collision_cells > 0
    collision_flag = bool(path_found and (distance_collision or cell_collision))
    safe_path_flag = bool(path_found and not collision_flag)
    return {
        "path_length": float(path_length),
        "min_distance_to_pedestrians": None if min_distance is None else float(min_distance),
        "num_collision_cells": int(num_collision_cells),
        "path_found": bool(path_found),
        "collision_flag": bool(collision_flag),
        "safe_path_flag": bool(safe_path_flag),
        "success_flag": bool(safe_path_flag),
    }


def make_failed_plan(message: str):
    """Create a PlanResult without importing the class at module load time."""
    from planning.astar import PlanResult

    return PlanResult(False, [], 0.0, 0, message)


def resolve_planner_message(
    plan_message: str,
    path_found: bool,
    collision_flag: bool,
    start_in_obstacle: bool,
    goal_in_obstacle: bool,
) -> str:
    """Return safety-aware planner message."""
    if plan_message == "no_free_goal_nearby":
        return "no_free_goal_nearby"
    if start_in_obstacle:
        return "start_in_obstacle"
    if goal_in_obstacle:
        return "goal_in_obstacle"
    if not path_found:
        return "no_path"
    if collision_flag:
        return "collision_on_path"
    if plan_message == "success":
        return "success"
    return plan_message


def resolve_final_action(risk_level: str, safe_path_flag: bool, planner_message: str) -> str:
    """Return final action from risk and safety-aware planner status."""
    from planning.policy import action_from_risk

    if planner_message == "start_in_obstacle":
        return "stop_or_wait"
    if planner_message == "goal_in_obstacle":
        return "choose_new_goal"
    if planner_message == "no_free_goal_nearby":
        return "stop_or_wait"
    if not safe_path_flag:
        return "stop_or_wait"
    return action_from_risk(risk_level, planned_path_success=True)


def point_distance(point_a, point_b) -> float:
    """Return Euclidean distance between two objects with x/y attributes."""
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def compute_goal_adjustment_distances(costmap, original_goal, adjusted_goal) -> dict[str, float]:
    """Return goal adjustment distance in grid cells and world units."""
    grid_distance = math.hypot(
        adjusted_goal.row - original_goal.row,
        adjusted_goal.col - original_goal.col,
    )
    world_distance = point_distance(
        costmap.grid_to_world(original_goal),
        costmap.grid_to_world(adjusted_goal),
    )
    return {"grid": float(grid_distance), "world": float(world_distance)}


def grid_point_to_dict(point) -> dict[str, int] | None:
    """Convert a grid point to a JSON-friendly dict."""
    if point is None:
        return None
    return {"row": int(point.row), "col": int(point.col)}


def write_path_csv(path: list, output_path: Path) -> None:
    """Write planned path world coordinates to CSV."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["step", "world_x", "world_y"])
        writer.writeheader()
        for step, point in enumerate(path):
            writer.writerow({"step": step, "world_x": point.x, "world_y": point.y})


def load_risk_level(risk_json: Path) -> str:
    """Load VLM risk level, falling back to low if no risk file exists."""
    risk_json = risk_json.expanduser()
    if not risk_json.is_file():
        return "low"
    payload = json.loads(risk_json.read_text(encoding="utf-8"))
    return str(payload.get("risk_level", "low")).lower()


def load_yaml(config_path: Path) -> dict[str, Any]:
    """Load YAML config."""
    config_path = config_path.expanduser()
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def write_json(payload: dict, output_path: Path) -> None:
    """Write JSON payload to disk."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

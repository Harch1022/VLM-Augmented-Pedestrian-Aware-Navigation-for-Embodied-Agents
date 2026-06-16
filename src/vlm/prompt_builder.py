"""Prompt construction and compact context for VLM navigation risk reasoning."""

from __future__ import annotations

import json
import math
from typing import Any

from vlm.schema import (
    PedestrianTrajectory,
    PlanningContext,
    Point2D,
    RiskReasoningInput,
    point_to_dict,
)

__all__ = [
    "PedestrianTrajectory",
    "PlanningContext",
    "Point2D",
    "PromptTooLongError",
    "RiskReasoningInput",
    "build_compact_prompt_and_context",
    "build_compact_vlm_context",
    "build_vlm_context",
    "build_vlm_prompt",
]


class PromptTooLongError(ValueError):
    """Raised when the compact VLM prompt still exceeds the configured budget."""


def build_vlm_context(
    reasoning_input: RiskReasoningInput,
    top_k: int = 5,
    max_points_per_track: int = 6,
    full_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact structured context for VLM risk reasoning."""
    return build_compact_vlm_context(
        reasoning_input=reasoning_input,
        top_k_pedestrians=top_k,
        max_points_per_track=max_points_per_track,
        full_stats=full_stats,
    )


def build_vlm_prompt(
    reasoning_input: RiskReasoningInput,
    top_k: int = 5,
    max_points_per_track: int = 6,
    max_prompt_chars: int = 20_000,
    full_stats: dict[str, Any] | None = None,
) -> str:
    """Build a strict-JSON embodied navigation prompt from compact context."""
    prompt, _ = build_compact_prompt_and_context(
        reasoning_input=reasoning_input,
        top_k_pedestrians=top_k,
        max_points_per_track=max_points_per_track,
        max_prompt_chars=max_prompt_chars,
        full_stats=full_stats,
    )
    return prompt


def build_compact_prompt_and_context(
    reasoning_input: RiskReasoningInput,
    top_k_pedestrians: int = 5,
    max_points_per_track: int = 6,
    max_prompt_chars: int = 20_000,
    full_stats: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a prompt and shrink context until it fits the configured character budget."""
    if top_k_pedestrians <= 0:
        raise ValueError("top_k_pedestrians must be positive.")
    if max_points_per_track <= 0:
        raise ValueError("max_points_per_track must be positive.")
    if max_prompt_chars <= 0:
        raise ValueError("max_prompt_chars must be positive.")

    current_top_k = top_k_pedestrians
    current_max_points = max_points_per_track
    while True:
        context = build_compact_vlm_context(
            reasoning_input=reasoning_input,
            top_k_pedestrians=current_top_k,
            max_points_per_track=current_max_points,
            full_stats=full_stats,
        )
        prompt = build_prompt_from_compact_context(context)
        if len(prompt) <= max_prompt_chars:
            return prompt, context
        if current_max_points > 1:
            current_max_points = max(1, current_max_points // 2)
            continue
        if current_top_k > 1:
            current_top_k = max(1, current_top_k // 2)
            continue
        raise PromptTooLongError(
            "Compact VLM prompt exceeds max_prompt_chars after trimming: "
            f"prompt_chars={len(prompt)}, max_prompt_chars={max_prompt_chars}."
        )


def build_compact_vlm_context(
    reasoning_input: RiskReasoningInput,
    top_k_pedestrians: int = 5,
    max_points_per_track: int = 6,
    full_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact embodied navigation risk summary for VLM input."""
    planning_context = reasoning_input.planning_context
    robot_start = reasoning_input.robot_position
    original_goal = reasoning_input.robot_goal
    if planning_context is not None:
        robot_start = planning_context.robot_start
        original_goal = planning_context.original_goal
    ranked = sorted(
        (
            summarize_pedestrian(
                trajectory=trajectory,
                robot_start=robot_start,
                robot_goal=original_goal,
                max_points_per_track=max_points_per_track,
            )
            for trajectory in reasoning_input.pedestrian_trajectories
        ),
        key=lambda item: (
            float("inf")
            if item["min_distance_to_robot_path"] is None
            else item["min_distance_to_robot_path"],
            item["track_id"],
        ),
    )
    selected = ranked[:top_k_pedestrians]
    stats = full_stats or {}
    return {
        "current_frame_path": str(reasoning_input.frame_path)
        if reasoning_input.frame_path
        else None,
        "bev_image_path": str(reasoning_input.bev_image_path)
        if reasoning_input.bev_image_path
        else None,
        "robot": {
            "start": point_to_dict(robot_start),
            "original_goal": point_to_dict(original_goal),
            "adjusted_goal": point_to_dict(planning_context.adjusted_goal)
            if planning_context is not None
            else None,
        },
        "planner": {
            "safety_radius": None
            if planning_context is None
            else planning_context.safety_radius,
            "status": None if planning_context is None else planning_context.planner_status,
            "path_found": None if planning_context is None else planning_context.path_found,
            "collision_flag": None
            if planning_context is None
            else planning_context.collision_flag,
            "safe_path_flag": None
            if planning_context is None
            else planning_context.safe_path_flag,
            "success_flag": None if planning_context is None else planning_context.success_flag,
            "goal_in_obstacle": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "goal_in_obstacle"],
            ),
            "min_distance_to_pedestrians": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "min_distance_to_pedestrians"],
            ),
            "final_action": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "final_action"],
            ),
            "original_goal_grid": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "original_goal_grid"],
            ),
            "adjusted_goal_grid": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "adjusted_goal_grid"],
            ),
            "start_in_obstacle": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "start_in_obstacle"],
            ),
            "original_start_grid": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "original_start_grid"],
            ),
            "adjusted_start_grid": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "adjusted_start_grid"],
            ),
            "start_adjusted": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "start_adjusted"],
            ),
            "goal_adjusted": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "goal_adjusted"],
            ),
            "adjusted_start_component_id": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "adjusted_start_component_id"],
            ),
            "adjusted_goal_component_id": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "adjusted_goal_component_id"],
            ),
            "start_goal_same_component": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "start_goal_same_component"],
            ),
            "num_free_components": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "num_free_components"],
            ),
            "largest_free_component_size": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "largest_free_component_size"],
            ),
            "free_cell_ratio": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "free_cell_ratio"],
            ),
            "obstacle_cell_ratio": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "obstacle_cell_ratio"],
            ),
            "num_inflated_obstacle_cells": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "num_inflated_obstacle_cells"],
            ),
            "expanded_nodes": nested_get(
                reasoning_input.extra_context,
                ["planning_metrics", "expanded_nodes"],
            ),
        },
        "pedestrians": {
            "num_total_tracks": len(reasoning_input.pedestrian_trajectories),
            "num_in_context": len(selected),
            "selection_rule": "smallest min_distance_to_robot_path first",
            "top_k_pedestrians": top_k_pedestrians,
            "max_points_per_track": max_points_per_track,
            "critical_summaries": selected,
        },
        "input_stats": {
            "num_history_rows_loaded": int(stats.get("num_history_rows_loaded", 0)),
            "num_prediction_rows_loaded": int(stats.get("num_prediction_rows_loaded", 0)),
            "num_tracks_loaded": len(reasoning_input.pedestrian_trajectories),
        },
    }


def summarize_pedestrian(
    trajectory: PedestrianTrajectory,
    robot_start: Point2D,
    robot_goal: Point2D,
    max_points_per_track: int,
) -> dict[str, Any]:
    """Summarize one pedestrian trajectory for compact VLM context."""
    prediction = trajectory.prediction
    history = trajectory.history
    predicted_start = prediction[0] if prediction else None
    predicted_end = prediction[-1] if prediction else None
    min_distance = None
    if prediction:
        min_distance = min(
            point_to_segment_distance(point, robot_start, robot_goal) for point in prediction
        )
    return {
        "track_id": trajectory.track_id,
        "last_observed_position": point_to_dict(history[-1] if history else None),
        "predicted_start_position": point_to_dict(predicted_start),
        "predicted_end_position": point_to_dict(predicted_end),
        "min_distance_to_robot_path": None
        if min_distance is None
        else round(float(min_distance), 4),
        "motion_summary": build_motion_summary(predicted_start, predicted_end),
        "sampled_predicted_points": [
            point_to_dict(point) for point in sample_points(prediction, max_points_per_track)
        ],
    }


def build_prompt_from_compact_context(context: dict[str, Any]) -> str:
    """Build final prompt from compact structured context."""
    return (
        "You are a visual-language risk reasoning module for an embodied mobile robot.\n"
        "Use only the camera image, BEV/planning image, and the compact structured context "
        "below to explain navigation risk. The underlying planner and collision checker remain "
        "the authority for safety; your role is to summarize and reason about risk.\n\n"
        "Return ONLY one valid JSON object. Do not return Markdown. Do not wrap the answer "
        "in a ```json code block. Do not include extra commentary.\n\n"
        "Required JSON schema:\n"
        "{\n"
        '  "risk_level": "low|medium|high",\n'
        '  "suggested_action": "move_forward|slow_down|stop|replan|choose_new_goal",\n'
        '  "reason": "short safety explanation grounded in the compact context",\n'
        '  "critical_pedestrian_ids": [integer],\n'
        '  "confidence": 0.0\n'
        "}\n\n"
        "Decision guidelines:\n"
        "- Use high risk if a critical pedestrian is inside or near the safety radius.\n"
        "- Use medium risk if pedestrians are close enough to justify slowing down.\n"
        "- Use low risk only when the route is clear under the compact context.\n"
        "- If the planner reports no safe path, collision, start/goal obstacle, or failure, "
        "prefer stop, replan, or choose_new_goal.\n\n"
        "Compact structured context:\n"
        f"{json.dumps(context, indent=2)}"
    )


def sample_points(points: list[Point2D], max_points: int) -> list[Point2D]:
    """Sample at most max_points evenly from a point sequence."""
    if len(points) <= max_points:
        return points
    if max_points == 1:
        return [points[-1]]
    indexes = [
        round(index * (len(points) - 1) / (max_points - 1)) for index in range(max_points)
    ]
    return [points[index] for index in indexes]


def build_motion_summary(start: Point2D | None, end: Point2D | None) -> str:
    """Return a short motion summary from predicted start/end points."""
    if start is None or end is None:
        return "No predicted motion available."
    dx = end.x - start.x
    dy = end.y - start.y
    distance = math.hypot(dx, dy)
    return f"Predicted displacement dx={dx:.2f}, dy={dy:.2f}, distance={distance:.2f}."


def point_to_segment_distance(point: Point2D, start: Point2D, end: Point2D) -> float:
    """Compute Euclidean distance from point to a 2D line segment."""
    segment_x = end.x - start.x
    segment_y = end.y - start.y
    point_x = point.x - start.x
    point_y = point.y - start.y
    segment_length_sq = segment_x * segment_x + segment_y * segment_y
    if segment_length_sq <= 0.0:
        return math.hypot(point.x - start.x, point.y - start.y)
    projection = (point_x * segment_x + point_y * segment_y) / segment_length_sq
    projection = max(0.0, min(1.0, projection))
    closest_x = start.x + projection * segment_x
    closest_y = start.y + projection * segment_y
    return math.hypot(point.x - closest_x, point.y - closest_y)


def nested_get(payload: dict[str, Any] | None, keys: list[str]) -> Any:
    """Safely get nested dict values."""
    current: Any = payload or {}
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current

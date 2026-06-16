"""Prompt construction for VLM-based navigation risk reasoning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Point2D:
    """A 2D point in BEV/world coordinates."""

    x: float
    y: float


@dataclass(frozen=True)
class PedestrianTrajectory:
    """History and predicted trajectory for one pedestrian."""

    track_id: int
    history: list[Point2D]
    prediction: list[Point2D]


@dataclass(frozen=True)
class RiskReasoningInput:
    """Structured VLM input for pedestrian-aware navigation risk reasoning."""

    frame_path: Path | None
    bev_image_path: Path | None
    robot_position: Point2D
    robot_goal: Point2D
    pedestrian_trajectories: list[PedestrianTrajectory]


def build_vlm_prompt(reasoning_input: RiskReasoningInput) -> str:
    """Build a strict-JSON VLM prompt from visual paths and structured trajectory data."""
    payload = {
        "frame_path": str(reasoning_input.frame_path) if reasoning_input.frame_path else None,
        "bev_image_path": str(reasoning_input.bev_image_path)
        if reasoning_input.bev_image_path
        else None,
        "robot_position": asdict(reasoning_input.robot_position),
        "robot_goal": asdict(reasoning_input.robot_goal),
        "pedestrian_trajectories": [
            {
                "track_id": trajectory.track_id,
                "history": [asdict(point) for point in trajectory.history],
                "prediction": [asdict(point) for point in trajectory.prediction],
            }
            for trajectory in reasoning_input.pedestrian_trajectories
        ],
    }
    return (
        "You are a navigation risk reasoning assistant for an embodied mobile robot.\n"
        "Use the current camera frame, BEV trajectory image, robot path, pedestrian history, "
        "and predicted pedestrian trajectories to assess collision risk.\n"
        "Return only strict JSON with this schema:\n"
        "{\n"
        '  "risk_level": "low|medium|high",\n'
        '  "reason": "short explanation",\n'
        '  "suggested_action": "move_forward|slow_down|stop|turn_left|turn_right",\n'
        '  "critical_pedestrian_ids": [integer]\n'
        "}\n"
        "Input data:\n"
        f"{json.dumps(payload, indent=2)}"
    )

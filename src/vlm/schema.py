"""Shared schemas for VLM navigation risk reasoning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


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
class PlanningContext:
    """Structured planning context provided to the VLM."""

    robot_start: Point2D
    original_goal: Point2D
    adjusted_goal: Point2D | None = None
    safety_radius: float | None = None
    planner_status: str | None = None
    path_found: bool | None = None
    collision_flag: bool | None = None
    safe_path_flag: bool | None = None
    success_flag: bool | None = None


@dataclass(frozen=True)
class RiskReasoningInput:
    """Structured VLM input for pedestrian-aware navigation risk reasoning."""

    frame_path: Path | None
    bev_image_path: Path | None
    robot_position: Point2D
    robot_goal: Point2D
    pedestrian_trajectories: list[PedestrianTrajectory]
    planning_context: PlanningContext | None = None
    extra_context: dict[str, Any] | None = None


@dataclass(frozen=True)
class RiskAssessment:
    """Validated navigation risk assessment."""

    risk_level: str
    reason: str
    suggested_action: str
    critical_pedestrian_ids: list[int]
    confidence: float = 0.0

    def to_dict(self) -> dict[str, str | float | list[int]]:
        """Return a JSON-serializable risk assessment."""
        return {
            "risk_level": self.risk_level,
            "suggested_action": self.suggested_action,
            "reason": self.reason,
            "critical_pedestrian_ids": self.critical_pedestrian_ids,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class VLMClientResult:
    """Raw and parsed result from a VLM client call."""

    raw_response: str
    assessment: RiskAssessment
    mode_used: str

    def to_output_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly payload without API secrets."""
        payload = self.assessment.to_dict()
        payload["vlm_mode_used"] = self.mode_used
        return payload


def point_to_dict(point: Point2D | None) -> dict[str, float] | None:
    """Convert a point to a JSON-friendly dict."""
    return None if point is None else asdict(point)


def reasoning_input_to_context(
    reasoning_input: RiskReasoningInput,
    top_k: int = 8,
) -> dict[str, Any]:
    """Convert VLM reasoning input into a compact structured context."""
    trajectories = []
    for trajectory in reasoning_input.pedestrian_trajectories[:top_k]:
        trajectories.append(
            {
                "track_id": trajectory.track_id,
                "history": [point_to_dict(point) for point in trajectory.history],
                "prediction": [point_to_dict(point) for point in trajectory.prediction],
            }
        )
    planning_context = None
    if reasoning_input.planning_context is not None:
        planning_context = asdict(reasoning_input.planning_context)
    return {
        "current_frame_path": str(reasoning_input.frame_path)
        if reasoning_input.frame_path
        else None,
        "bev_image_path": str(reasoning_input.bev_image_path)
        if reasoning_input.bev_image_path
        else None,
        "robot_start": point_to_dict(reasoning_input.robot_position),
        "original_goal": point_to_dict(reasoning_input.robot_goal),
        "planning_context": planning_context,
        "num_pedestrian_trajectories": len(reasoning_input.pedestrian_trajectories),
        "top_k_pedestrian_trajectories": trajectories,
        "extra_context": reasoning_input.extra_context or {},
    }

"""Mock VLM risk reasoning based on geometric trajectory rules."""

from __future__ import annotations

import json
import math

from vlm.schema import Point2D, RiskAssessment, RiskReasoningInput, VLMClientResult


class MockVLMRiskClient:
    """Rule-based VLM substitute for local MVP testing."""

    mode_name = "mock"

    def __init__(self, high_risk_distance: float = 1.0, medium_risk_distance: float = 2.5) -> None:
        if high_risk_distance < 0.0 or medium_risk_distance < high_risk_distance:
            raise ValueError("Risk distances must satisfy 0 <= high <= medium.")
        self.high_risk_distance = high_risk_distance
        self.medium_risk_distance = medium_risk_distance

    def assess_risk(
        self,
        reasoning_input: RiskReasoningInput,
        prompt: str | None = None,
    ) -> VLMClientResult:
        """Return strict JSON risk assessment from deterministic geometric rules."""
        _ = prompt
        assessment = self.assess_structured(reasoning_input)
        return VLMClientResult(
            raw_response=json.dumps(assessment.to_dict(), indent=2),
            assessment=assessment,
            mode_used=self.mode_name,
        )

    def assess_structured(self, reasoning_input: RiskReasoningInput) -> RiskAssessment:
        """Assess risk from predicted pedestrian distance to robot path."""
        closest_by_track: dict[int, float] = {}
        for trajectory in reasoning_input.pedestrian_trajectories:
            if not trajectory.prediction:
                continue
            closest_by_track[trajectory.track_id] = min(
                point_to_segment_distance(
                    point,
                    reasoning_input.robot_position,
                    reasoning_input.robot_goal,
                )
                for point in trajectory.prediction
            )

        if not closest_by_track:
            return RiskAssessment(
                risk_level="low",
                reason="No predicted pedestrian trajectories were provided.",
                suggested_action="move_forward",
                critical_pedestrian_ids=[],
                confidence=0.75,
            )

        min_distance = min(closest_by_track.values())
        critical_ids = [
            track_id
            for track_id, distance in closest_by_track.items()
            if distance <= self.medium_risk_distance
        ]
        if min_distance < self.high_risk_distance:
            return RiskAssessment(
                risk_level="high",
                reason=(
                    "Predicted pedestrian path approaches robot route "
                    f"within {min_distance:.2f} m."
                ),
                suggested_action="stop",
                critical_pedestrian_ids=sorted(critical_ids),
                confidence=0.9,
            )
        if min_distance < self.medium_risk_distance:
            return RiskAssessment(
                risk_level="medium",
                reason=(
                    "Predicted pedestrian path approaches robot route "
                    f"within {min_distance:.2f} m."
                ),
                suggested_action="slow_down",
                critical_pedestrian_ids=sorted(critical_ids),
                confidence=0.8,
            )
        return RiskAssessment(
            risk_level="low",
            reason=f"Closest predicted pedestrian path is {min_distance:.2f} m from robot route.",
            suggested_action="move_forward",
            critical_pedestrian_ids=[],
            confidence=0.8,
        )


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

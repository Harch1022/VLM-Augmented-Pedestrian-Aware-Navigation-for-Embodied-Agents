"""Tests for Stage 7 mock VLM risk reasoning."""

from vlm.prompt_builder import (
    PedestrianTrajectory,
    Point2D,
    RiskReasoningInput,
    build_vlm_prompt,
)
from vlm.risk_parser import parse_risk_assessment
from vlm.vlm_mock import MockVLMRiskClient


def test_risk_parser_returns_fallback_for_invalid_json() -> None:
    """Invalid VLM JSON should produce a conservative fallback action."""
    assessment = parse_risk_assessment("not json", fallback_action="stop")

    assert assessment.risk_level == "high"
    assert assessment.suggested_action == "stop"
    assert assessment.critical_pedestrian_ids == []


def test_mock_vlm_high_risk_when_prediction_crosses_robot_path() -> None:
    """Mock client should mark close predicted crossings as high risk."""
    reasoning_input = RiskReasoningInput(
        frame_path=None,
        bev_image_path=None,
        robot_position=Point2D(0.0, 0.0),
        robot_goal=Point2D(0.0, 10.0),
        pedestrian_trajectories=[
            PedestrianTrajectory(
                track_id=7,
                history=[],
                prediction=[Point2D(0.2, 4.0), Point2D(0.1, 5.0)],
            )
        ],
    )

    response = MockVLMRiskClient(high_risk_distance=1.0).assess_structured(reasoning_input)

    assert response.risk_level == "high"
    assert response.suggested_action == "stop"
    assert response.critical_pedestrian_ids == [7]


def test_prompt_requests_strict_json() -> None:
    """Prompt should explicitly request strict JSON output."""
    prompt = build_vlm_prompt(
        RiskReasoningInput(
            frame_path=None,
            bev_image_path=None,
            robot_position=Point2D(0.0, 0.0),
            robot_goal=Point2D(0.0, 1.0),
            pedestrian_trajectories=[],
        )
    )

    assert "Return only strict JSON" in prompt
    assert "risk_level" in prompt
    assert "suggested_action" in prompt

"""Prompt construction for VLM-based embodied navigation risk reasoning."""

from __future__ import annotations

import json
from typing import Any

from vlm.schema import (
    PedestrianTrajectory,
    PlanningContext,
    Point2D,
    RiskReasoningInput,
    reasoning_input_to_context,
)

__all__ = [
    "PedestrianTrajectory",
    "PlanningContext",
    "Point2D",
    "RiskReasoningInput",
    "build_vlm_context",
    "build_vlm_prompt",
]


def build_vlm_context(
    reasoning_input: RiskReasoningInput,
    top_k: int = 8,
) -> dict[str, Any]:
    """Build compact structured context for VLM risk reasoning."""
    return reasoning_input_to_context(reasoning_input=reasoning_input, top_k=top_k)


def build_vlm_prompt(reasoning_input: RiskReasoningInput, top_k: int = 8) -> str:
    """Build a strict-JSON embodied navigation prompt."""
    context = build_vlm_context(reasoning_input=reasoning_input, top_k=top_k)
    return (
        "You are a visual-language risk reasoning module for an embodied mobile robot.\n"
        "Task: assess pedestrian-aware navigation risk using the provided camera frame path, "
        "BEV/planning image path, robot start and goal, planner status, safety radius, and "
        "predicted pedestrian trajectories.\n\n"
        "Return ONLY one valid JSON object. Do not return Markdown. Do not wrap the answer "
        "in a ```json code block. Do not include extra commentary.\n\n"
        "Required JSON schema:\n"
        "{\n"
        '  "risk_level": "low|medium|high",\n'
        '  "suggested_action": "move_forward|slow_down|stop|replan|choose_new_goal",\n'
        '  "reason": "short safety explanation grounded in the input",\n'
        '  "critical_pedestrian_ids": [integer],\n'
        '  "confidence": 0.0\n'
        "}\n\n"
        "Decision guidelines:\n"
        "- Use high risk if predicted pedestrian trajectories intersect or approach the robot "
        "route inside the configured safety radius.\n"
        "- Use medium risk if pedestrians are close enough to justify slowing down.\n"
        "- Use low risk only when the route is clear under the provided context.\n"
        "- If the planner reports no safe path, collision, start_in_obstacle, or "
        "goal_in_obstacle, prefer stop, replan, or choose_new_goal.\n"
        "- Confidence must be a number from 0.0 to 1.0.\n\n"
        "Structured input context:\n"
        f"{json.dumps(context, indent=2)}"
    )

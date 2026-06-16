"""Navigation policy adapter from VLM risk decision to planner action."""

from __future__ import annotations


def action_from_risk(risk_level: str, planned_path_success: bool) -> str:
    """Convert VLM risk level and planning result into a final action."""
    normalized = risk_level.lower()
    if normalized == "low" and planned_path_success:
        return "follow_planned_path"
    if normalized == "medium":
        return "slow_down"
    if normalized == "high":
        return "stop" if not planned_path_success else "replan"
    return "stop"

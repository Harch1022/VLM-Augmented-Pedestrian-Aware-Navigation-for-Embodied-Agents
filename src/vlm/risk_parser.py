"""Parse and validate VLM navigation risk JSON responses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

VALID_RISK_LEVELS = {"low", "medium", "high"}
VALID_ACTIONS = {"move_forward", "slow_down", "stop", "turn_left", "turn_right"}


@dataclass(frozen=True)
class RiskAssessment:
    """Validated navigation risk assessment."""

    risk_level: str
    reason: str
    suggested_action: str
    critical_pedestrian_ids: list[int]

    def to_dict(self) -> dict[str, str | list[int]]:
        """Return a JSON-serializable risk assessment."""
        return {
            "risk_level": self.risk_level,
            "reason": self.reason,
            "suggested_action": self.suggested_action,
            "critical_pedestrian_ids": self.critical_pedestrian_ids,
        }


def parse_risk_assessment(
    response_text: str,
    fallback_action: str = "stop",
) -> RiskAssessment:
    """Parse a VLM JSON response, returning a conservative fallback on failure."""
    try:
        payload = json.loads(response_text)
        return risk_assessment_from_payload(payload)
    except (json.JSONDecodeError, TypeError, ValueError):
        return RiskAssessment(
            risk_level="high",
            reason="VLM response was invalid JSON; using conservative fallback.",
            suggested_action=fallback_action,
            critical_pedestrian_ids=[],
        )


def risk_assessment_from_payload(payload: dict[str, Any]) -> RiskAssessment:
    """Validate a decoded risk assessment payload."""
    risk_level = str(payload.get("risk_level", "")).lower()
    suggested_action = str(payload.get("suggested_action", "")).lower()
    reason = str(payload.get("reason", "")).strip()
    critical_ids_raw = payload.get("critical_pedestrian_ids", [])

    if risk_level not in VALID_RISK_LEVELS:
        raise ValueError(f"Invalid risk_level: {risk_level}")
    if suggested_action not in VALID_ACTIONS:
        raise ValueError(f"Invalid suggested_action: {suggested_action}")
    if not reason:
        raise ValueError("reason must be non-empty")
    if not isinstance(critical_ids_raw, list):
        raise ValueError("critical_pedestrian_ids must be a list")

    critical_ids = [int(track_id) for track_id in critical_ids_raw]
    return RiskAssessment(
        risk_level=risk_level,
        reason=reason,
        suggested_action=suggested_action,
        critical_pedestrian_ids=critical_ids,
    )

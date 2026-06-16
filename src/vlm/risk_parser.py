"""Parse and validate VLM navigation risk JSON responses."""

from __future__ import annotations

import json
import re
from typing import Any

from vlm.schema import RiskAssessment

VALID_RISK_LEVELS = {"low", "medium", "high"}
VALID_ACTIONS = {"move_forward", "slow_down", "stop", "replan", "choose_new_goal"}
FALLBACK_REASON = "Failed to parse VLM response; using safety fallback."


def parse_risk_assessment(
    response_text: str,
    fallback_action: str = "stop",
) -> RiskAssessment:
    """Parse a VLM JSON response, returning a conservative fallback on failure."""
    try:
        payload = json.loads(strip_markdown_code_block(response_text))
        if not isinstance(payload, dict):
            raise ValueError("VLM response JSON must be an object.")
        return risk_assessment_from_payload(payload, fallback_action=fallback_action)
    except (json.JSONDecodeError, TypeError, ValueError):
        return fallback_risk_assessment(fallback_action=fallback_action)


def strip_markdown_code_block(response_text: str) -> str:
    """Strip a single Markdown JSON code block if the model returned one."""
    text = response_text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def risk_assessment_from_payload(
    payload: dict[str, Any],
    fallback_action: str = "stop",
) -> RiskAssessment:
    """Validate a decoded risk assessment payload, filling missing optional fields safely."""
    risk_level = str(payload.get("risk_level", "high")).lower()
    suggested_action = str(payload.get("suggested_action", fallback_action)).lower()
    reason = str(payload.get("reason", "")).strip()
    critical_ids_raw = payload.get("critical_pedestrian_ids", [])
    confidence_raw = payload.get("confidence", 0.0)

    if risk_level not in VALID_RISK_LEVELS:
        raise ValueError(f"Invalid risk_level: {risk_level}")
    if suggested_action not in VALID_ACTIONS:
        raise ValueError(f"Invalid suggested_action: {suggested_action}")
    if not reason:
        reason = "VLM response omitted reason; using parsed risk fields with caution."
    if not isinstance(critical_ids_raw, list):
        critical_ids_raw = []

    critical_ids = [int(track_id) for track_id in critical_ids_raw]
    confidence = clamp_confidence(confidence_raw)
    return RiskAssessment(
        risk_level=risk_level,
        reason=reason,
        suggested_action=suggested_action,
        critical_pedestrian_ids=critical_ids,
        confidence=confidence,
    )


def fallback_risk_assessment(fallback_action: str = "stop") -> RiskAssessment:
    """Return the mandatory safety fallback for malformed VLM output."""
    action = fallback_action if fallback_action in VALID_ACTIONS else "stop"
    return RiskAssessment(
        risk_level="high",
        suggested_action=action,
        reason=FALLBACK_REASON,
        critical_pedestrian_ids=[],
        confidence=0.0,
    )


def clamp_confidence(value: Any) -> float:
    """Convert confidence to [0, 1]."""
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))

"""VLM client interfaces for navigation risk reasoning."""

from __future__ import annotations

import os
from typing import Protocol

from vlm.prompt_builder import RiskReasoningInput
from vlm.vlm_mock import MockVLMRiskClient


class VLMRiskClient(Protocol):
    """Protocol for VLM risk reasoning clients."""

    def assess_risk(self, reasoning_input: RiskReasoningInput, prompt: str | None = None) -> str:
        """Return a risk assessment as strict JSON text."""


class RealVLMRiskClient:
    """Placeholder for a real API-backed VLM client."""

    def __init__(self, api_key_env: str = "VLM_API_KEY", model: str = "not_configured") -> None:
        self.api_key_env = api_key_env
        self.model = model
        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise RuntimeError(f"Environment variable {api_key_env} is not set.")

    def assess_risk(self, reasoning_input: RiskReasoningInput, prompt: str | None = None) -> str:
        """Raise until a real VLM provider integration is added."""
        _ = reasoning_input
        _ = prompt
        raise NotImplementedError("Real VLM API integration is not implemented yet.")


def create_vlm_client(
    provider: str = "mock",
    api_key_env: str = "VLM_API_KEY",
    model: str = "not_configured",
    high_risk_distance: float = 1.0,
    medium_risk_distance: float = 2.5,
) -> VLMRiskClient:
    """Create a VLM client, falling back to mock when no API key is available."""
    if provider == "mock":
        return MockVLMRiskClient(
            high_risk_distance=high_risk_distance,
            medium_risk_distance=medium_risk_distance,
        )
    if provider == "real" and os.environ.get(api_key_env):
        return RealVLMRiskClient(api_key_env=api_key_env, model=model)
    return MockVLMRiskClient(
        high_risk_distance=high_risk_distance,
        medium_risk_distance=medium_risk_distance,
    )

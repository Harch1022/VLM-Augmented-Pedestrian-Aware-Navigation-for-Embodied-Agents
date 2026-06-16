"""Base interfaces for pluggable VLM risk clients."""

from __future__ import annotations

from typing import Protocol

from vlm.schema import RiskReasoningInput, VLMClientResult


class VLMRiskClient(Protocol):
    """Protocol implemented by mock, API, and future local VLM clients."""

    mode_name: str

    def assess_risk(
        self,
        reasoning_input: RiskReasoningInput,
        prompt: str,
    ) -> VLMClientResult:
        """Assess navigation risk from structured context and optional images."""

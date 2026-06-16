"""Factory for pluggable VLM navigation risk clients."""

from __future__ import annotations

from pathlib import Path

from vlm.base import VLMRiskClient
from vlm.vlm_api import APIVLMRiskClient
from vlm.vlm_mock import MockVLMRiskClient


class LocalVLMNotImplementedError(NotImplementedError):
    """Raised for the future local VLM mode placeholder."""


def create_vlm_client(
    provider: str = "mock",
    api_key_env: str = "VLM_API_KEY",
    model: str = "qwen3-vl-flash",
    api_url: str | None = None,
    high_risk_distance: float = 1.0,
    medium_risk_distance: float = 2.5,
    timeout_seconds: float = 30.0,
    max_retries: int = 2,
    temperature: float = 0.0,
    max_tokens: int = 512,
    fallback_action: str = "stop",
    error_output_path: Path | None = None,
) -> VLMRiskClient:
    """Create a VLM client by provider name."""
    normalized_provider = provider.lower()
    if normalized_provider == "mock":
        return MockVLMRiskClient(
            high_risk_distance=high_risk_distance,
            medium_risk_distance=medium_risk_distance,
        )
    if normalized_provider == "api":
        return APIVLMRiskClient(
            api_key_env=api_key_env,
            model=model,
            api_url=api_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            temperature=temperature,
            max_tokens=max_tokens,
            fallback_action=fallback_action,
            error_output_path=error_output_path,
        )
    if normalized_provider == "local":
        raise LocalVLMNotImplementedError("Local VLM mode is reserved for future work.")
    raise ValueError(f"Unsupported VLM provider: {provider}. Use one of: mock, api, local.")

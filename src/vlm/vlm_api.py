"""API-backed VLM client for navigation risk reasoning."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from vlm.risk_parser import parse_risk_assessment
from vlm.schema import RiskReasoningInput, VLMClientResult


class VLMAPIError(RuntimeError):
    """Raised when the API-backed VLM client cannot complete a request."""


class APIVLMRiskClient:
    """OpenAI-compatible HTTP API client for VLM risk reasoning."""

    mode_name = "api"

    def __init__(
        self,
        api_key_env: str = "VLM_API_KEY",
        model: str | None = None,
        api_url: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        max_tokens: int = 512,
        fallback_action: str = "stop",
        error_output_path: Path | None = None,
    ) -> None:
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise VLMAPIError(
                f"Environment variable {api_key_env} is not set. "
                "Use --vlm-mode mock or set the API key before using --vlm-mode api."
            )
        self.model = model or os.environ.get("VLM_MODEL", "qwen3-vl-flash")
        self.api_url = api_url or os.environ.get(
            "VLM_API_URL",
            "https://api.openai.com/v1/chat/completions",
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.fallback_action = fallback_action
        self.error_output_path = error_output_path or Path(
            "reports/vlm_risk/vlm_error_response.txt"
        )

    def assess_risk(self, reasoning_input: RiskReasoningInput, prompt: str) -> VLMClientResult:
        """Call the VLM API and parse its strict JSON response."""
        payload = self._build_request_payload(reasoning_input=reasoning_input, prompt=prompt)
        raw_response = self._post_json_with_retry(payload)
        response_text = extract_text_from_api_response(raw_response)
        assessment = parse_risk_assessment(
            response_text,
            fallback_action=self.fallback_action,
        )
        return VLMClientResult(
            raw_response=response_text,
            assessment=assessment,
            mode_used=self.mode_name,
        )

    def _build_request_payload(
        self,
        reasoning_input: RiskReasoningInput,
        prompt: str,
    ) -> dict[str, Any]:
        """Build an OpenAI-compatible chat completions request."""
        user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_path in [reasoning_input.frame_path, reasoning_input.bev_image_path]:
            if image_path is None:
                continue
            expanded_path = image_path.expanduser()
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_path_to_data_url(expanded_path)},
                }
            )

        return {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "user", "content": user_content},
            ],
        }

    def build_request_debug_payload(
        self,
        reasoning_input: RiskReasoningInput,
        prompt: str,
    ) -> dict[str, Any]:
        """Build a redacted request summary without base64 image data or API key."""
        return build_request_debug_payload(
            model=self.model,
            reasoning_input=reasoning_input,
            prompt=prompt,
            temperature=self.temperature,
        )

    def write_request_debug_payload(
        self,
        reasoning_input: RiskReasoningInput,
        prompt: str,
        output_path: Path,
    ) -> None:
        """Write a redacted request debug payload."""
        payload = self.build_request_debug_payload(reasoning_input=reasoning_input, prompt=prompt)
        output_path = output_path.expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _write_http_error_response(self, message: str) -> None:
        """Write HTTP error details without secrets."""
        output_path = self.error_output_path.expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(message, encoding="utf-8")

    def _post_json_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON with a small retry loop."""
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                self.api_url,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    response_body = response.read().decode("utf-8")
                    decoded = json.loads(response_body)
                    if not isinstance(decoded, dict):
                        raise VLMAPIError("VLM API response was not a JSON object.")
                    return decoded
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                error_message = (
                    "VLM API HTTPError: "
                    f"status={exc.code}, reason={exc.reason}, body={error_body}"
                )
                self._write_http_error_response(error_message)
                last_error = VLMAPIError(error_message)
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2.0, 0.5 * (attempt + 1)))
            except (TimeoutError, urllib.error.URLError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2.0, 0.5 * (attempt + 1)))
        raise VLMAPIError(f"VLM API request failed after retries: {last_error}") from last_error


def image_path_to_data_url(image_path: Path) -> str:
    """Encode an image path as a data URL for VLM APIs that accept image_url payloads."""
    image_path = image_path.expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    mime_type = image_mime_type_for_path(image_path)
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def build_request_debug_payload(
    model: str,
    reasoning_input: RiskReasoningInput,
    prompt: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build a redacted request summary without base64 image data or API key."""
    content_debug: list[dict[str, Any]] = [{"type": "text", "prompt_length": len(prompt)}]
    for image_path in [reasoning_input.frame_path, reasoning_input.bev_image_path]:
        if image_path is None:
            continue
        expanded_path = image_path.expanduser()
        data_url = image_path_to_data_url(expanded_path)
        content_debug.append(
            {
                "type": "image_url",
                "image_path": str(expanded_path),
                "image_mime_type": image_mime_type_for_path(expanded_path),
                "image_file_size": expanded_path.stat().st_size,
                "data_url_length": len(data_url),
            }
        )

    return {
        "model": model,
        "temperature": temperature,
        "prompt_length": len(prompt),
        "messages": [
            {
                "role": "user",
                "content": content_debug,
            }
        ],
    }


def image_mime_type_for_path(image_path: Path) -> str:
    """Return the MIME type used in image data URLs."""
    suffix = image_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    return mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"


def extract_text_from_api_response(response: dict[str, Any]) -> str:
    """Extract assistant text from common OpenAI-compatible response shapes."""
    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") in {"text", "output_text"}
            ]
            return "\n".join(text for text in texts if text)

    output = response.get("output")
    if isinstance(output, list):
        texts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            for part in item.get("content", []):
                if isinstance(part, dict) and part.get("type") in {"text", "output_text"}:
                    texts.append(str(part.get("text", "")))
        if texts:
            return "\n".join(texts)

    raise VLMAPIError("Could not extract assistant text from VLM API response.")

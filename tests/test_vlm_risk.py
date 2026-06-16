"""Tests for Stage 7 mock VLM risk reasoning."""

import io
import urllib.error

from vlm.prompt_builder import (
    PedestrianTrajectory,
    Point2D,
    RiskReasoningInput,
    build_vlm_prompt,
)
from vlm.risk_parser import parse_risk_assessment
from vlm.vlm_api import (
    APIVLMRiskClient,
    VLMAPIError,
    image_mime_type_for_path,
    image_path_to_data_url,
)
from vlm.vlm_mock import MockVLMRiskClient


def test_risk_parser_parses_plain_json() -> None:
    """Plain VLM JSON should parse into a risk assessment."""
    assessment = parse_risk_assessment(
        """
        {
          "risk_level": "medium",
          "suggested_action": "slow_down",
          "reason": "Pedestrian is near the route.",
          "critical_pedestrian_ids": [3],
          "confidence": 0.7
        }
        """
    )

    assert assessment.risk_level == "medium"
    assert assessment.suggested_action == "slow_down"
    assert assessment.critical_pedestrian_ids == [3]
    assert assessment.confidence == 0.7


def test_risk_parser_parses_markdown_code_block_json() -> None:
    """Markdown JSON code blocks should be stripped before parsing."""
    assessment = parse_risk_assessment(
        """
        ```json
        {
          "risk_level": "low",
          "suggested_action": "move_forward",
          "reason": "Route is clear.",
          "critical_pedestrian_ids": [],
          "confidence": 0.9
        }
        ```
        """
    )

    assert assessment.risk_level == "low"
    assert assessment.suggested_action == "move_forward"
    assert assessment.confidence == 0.9


def test_risk_parser_returns_fallback_for_invalid_json() -> None:
    """Invalid VLM JSON should produce a conservative fallback action."""
    assessment = parse_risk_assessment("not json", fallback_action="stop")

    assert assessment.risk_level == "high"
    assert assessment.suggested_action == "stop"
    assert assessment.reason == "Failed to parse VLM response; using safety fallback."
    assert assessment.critical_pedestrian_ids == []
    assert assessment.confidence == 0.0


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

    assert "Return ONLY one valid JSON object" in prompt
    assert "risk_level" in prompt
    assert "suggested_action" in prompt


def test_api_client_requires_api_key(monkeypatch) -> None:
    """API mode should fail clearly when no key is configured."""
    monkeypatch.delenv("VLM_API_KEY", raising=False)

    try:
        APIVLMRiskClient(api_key_env="VLM_API_KEY")
    except VLMAPIError as exc:
        assert "VLM_API_KEY" in str(exc)
        assert "--vlm-mode mock" in str(exc)
    else:
        raise AssertionError("APIVLMRiskClient should require an API key.")


def test_image_path_to_data_url_encodes_local_image(tmp_path) -> None:
    """Local images should be sent to cloud APIs as base64 data URLs."""
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    data_url = image_path_to_data_url(image_path)

    assert data_url.startswith("data:image/png;base64,")
    assert "iVBORw0KGgo=" in data_url


def test_image_path_to_data_url_uses_jpeg_mime(tmp_path) -> None:
    """JPG/JPEG inputs should use image/jpeg MIME."""
    image_path = tmp_path / "frame.jpg"
    image_path.write_bytes(b"fake-jpeg")

    data_url = image_path_to_data_url(image_path)

    assert image_mime_type_for_path(image_path) == "image/jpeg"
    assert data_url.startswith("data:image/jpeg;base64,")


def test_image_path_to_data_url_uses_png_mime(tmp_path) -> None:
    """PNG inputs should use image/png MIME."""
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(b"fake-png")

    data_url = image_path_to_data_url(image_path)

    assert image_mime_type_for_path(image_path) == "image/png"
    assert data_url.startswith("data:image/png;base64,")


def test_api_client_fails_locally_for_missing_image(monkeypatch, tmp_path) -> None:
    """Missing local images should fail before an API request is attempted."""
    monkeypatch.setenv("VLM_API_KEY", "test-placeholder-key")
    client = APIVLMRiskClient(api_key_env="VLM_API_KEY", api_url="https://example.test")
    reasoning_input = RiskReasoningInput(
        frame_path=tmp_path / "missing.jpg",
        bev_image_path=None,
        robot_position=Point2D(0.0, 0.0),
        robot_goal=Point2D(0.0, 1.0),
        pedestrian_trajectories=[],
    )

    try:
        client._build_request_payload(reasoning_input=reasoning_input, prompt="Assess risk.")
    except FileNotFoundError as exc:
        assert "missing.jpg" in str(exc)
    else:
        raise AssertionError("Missing image should raise FileNotFoundError.")


def test_api_client_builds_openai_compatible_multimodal_payload(monkeypatch, tmp_path) -> None:
    """API client should send text plus local images as data URLs without network access."""
    monkeypatch.setenv("VLM_API_KEY", "test-placeholder-key")
    monkeypatch.setenv("VLM_MODEL", "qwen3-vl-flash")
    frame_path = tmp_path / "frame.png"
    frame_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    client = APIVLMRiskClient(api_key_env="VLM_API_KEY", api_url="https://example.test")
    reasoning_input = RiskReasoningInput(
        frame_path=frame_path,
        bev_image_path=None,
        robot_position=Point2D(0.0, 0.0),
        robot_goal=Point2D(0.0, 1.0),
        pedestrian_trajectories=[],
    )

    payload = client._build_request_payload(reasoning_input=reasoning_input, prompt="Assess risk.")
    user_content = payload["messages"][0]["content"]

    assert payload["model"] == "qwen3-vl-flash"
    assert set(payload) == {"model", "messages", "temperature"}
    assert user_content[0] == {"type": "text", "text": "Assess risk."}
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_api_client_preserves_http_error_body(monkeypatch, tmp_path) -> None:
    """HTTPError details should include and persist provider response body."""
    monkeypatch.setenv("VLM_API_KEY", "test-placeholder-key")
    error_output = tmp_path / "vlm_error_response.txt"
    client = APIVLMRiskClient(
        api_key_env="VLM_API_KEY",
        api_url="https://example.test",
        max_retries=0,
        error_output_path=error_output,
    )

    def raise_http_error(*args, **kwargs):
        _ = args
        _ = kwargs
        raise urllib.error.HTTPError(
            url="https://example.test",
            code=400,
            msg="Bad Request",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"bad image payload"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_http_error)

    try:
        client._post_json_with_retry({"model": "qwen3-vl-flash"})
    except VLMAPIError as exc:
        message = str(exc)
        assert "status=400" in message
        assert "Bad Request" in message
        assert "bad image payload" in message
        assert "bad image payload" in error_output.read_text(encoding="utf-8")
    else:
        raise AssertionError("HTTPError should raise VLMAPIError.")

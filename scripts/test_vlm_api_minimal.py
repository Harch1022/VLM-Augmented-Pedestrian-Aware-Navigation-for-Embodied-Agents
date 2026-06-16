"""Minimal OpenAI-compatible VLM API smoke test for text and image payloads."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Minimal VLM API request test.")
    parser.add_argument("--text-only", action="store_true", help="Send a text-only request.")
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        default=[],
        help="Local image path to include as base64 data URL. Can be repeated.",
    )
    parser.add_argument("--model", default=None, help="Model name. Defaults to VLM_MODEL env.")
    parser.add_argument(
        "--prompt",
        default='Return only this JSON: {"ok": true}',
        help="Prompt text for the minimal request.",
    )
    return parser.parse_args()


def main() -> None:
    """Send a minimal request and print the raw API response."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from vlm.vlm_api import APIVLMRiskClient, image_path_to_data_url

    if not args.text_only and not args.image:
        raise SystemExit("Pass --text-only or at least one --image.")
    for image_path in args.image:
        if not image_path.expanduser().is_file():
            raise FileNotFoundError(f"Image file does not exist: {image_path}")

    model = args.model or os.environ.get("VLM_MODEL", "qwen3-vl-flash")
    client = APIVLMRiskClient(model=model, max_retries=0)
    content: list[dict] = [{"type": "text", "text": args.prompt}]
    if not args.text_only:
        for image_path in args.image:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_path_to_data_url(image_path.expanduser())},
                }
            )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
    }
    response = client._post_json_with_retry(payload)
    print(json.dumps(response, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Run Stage 7 mock VLM pedestrian navigation risk reasoning."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for VLM risk reasoning."""
    parser = argparse.ArgumentParser(description="Run mock VLM risk reasoning.")
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Prediction CSV with pred_x/pred_y per track.",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=None,
        help="Optional BEV trajectory CSV for pedestrian history.",
    )
    parser.add_argument(
        "--frame",
        type=Path,
        default=None,
        help="Optional current frame image path.",
    )
    parser.add_argument("--bev-image", type=Path, default=None, help="Optional BEV image path.")
    parser.add_argument("--config", type=Path, default=Path("configs/vlm.yaml"))
    parser.add_argument(
        "--mode",
        choices=["mock", "real"],
        default=None,
        help="Override VLM provider from config. Real mode falls back to mock without an API key.",
    )
    parser.add_argument("--robot-x", type=float, default=0.0)
    parser.add_argument("--robot-y", type=float, default=0.0)
    parser.add_argument("--goal-x", type=float, default=0.0)
    parser.add_argument("--goal-y", type=float, default=10.0)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/vlm_risk/risk_assessment.json"),
    )
    parser.add_argument(
        "--prompt-output",
        type=Path,
        default=Path("reports/vlm_risk/risk_prompt.txt"),
    )
    return parser.parse_args()


def main() -> None:
    """Build a VLM prompt, run risk reasoning, and write strict JSON output."""
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from vlm.prompt_builder import Point2D, RiskReasoningInput, build_vlm_prompt
    from vlm.risk_parser import parse_risk_assessment
    from vlm.vlm_client import create_vlm_client

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("run_vlm_risk")

    config = load_yaml(args.config)
    vlm_config = config.get("vlm", {})
    risk_config = config.get("risk", {})
    trajectories = build_pedestrian_trajectories(
        predictions_csv=args.predictions,
        history_csv=args.history,
    )
    reasoning_input = RiskReasoningInput(
        frame_path=args.frame,
        bev_image_path=args.bev_image,
        robot_position=Point2D(args.robot_x, args.robot_y),
        robot_goal=Point2D(args.goal_x, args.goal_y),
        pedestrian_trajectories=trajectories,
    )
    prompt = build_vlm_prompt(reasoning_input)
    write_text(prompt, args.prompt_output)

    client = create_vlm_client(
        provider=args.mode or str(vlm_config.get("provider", "mock")),
        api_key_env=str(vlm_config.get("api_key_env", "VLM_API_KEY")),
        model=str(vlm_config.get("model", "not_configured")),
        high_risk_distance=float(risk_config.get("high_risk_distance", 1.0)),
        medium_risk_distance=float(risk_config.get("medium_risk_distance", 2.5)),
    )
    response_text = client.assess_risk(reasoning_input=reasoning_input, prompt=prompt)
    assessment = parse_risk_assessment(
        response_text,
        fallback_action=str(risk_config.get("fallback_action", "stop")),
    )
    write_json(assessment.to_dict(), args.output_json)
    logger.info("Wrote VLM prompt to %s.", args.prompt_output)
    logger.info("Wrote risk assessment to %s: %s", args.output_json, assessment.to_dict())


def load_yaml(config_path: Path) -> dict[str, Any]:
    """Load YAML config if it exists."""
    config_path = config_path.expanduser()
    if not config_path.is_file():
        return {}
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def build_pedestrian_trajectories(predictions_csv: Path, history_csv: Path | None):
    """Build pedestrian trajectory objects from prediction and optional history CSVs."""
    from vlm.prompt_builder import PedestrianTrajectory

    prediction_by_track = load_prediction_points(predictions_csv)
    history_by_track = load_history_points(history_csv) if history_csv is not None else {}
    trajectories = []
    for track_id in sorted(prediction_by_track):
        trajectories.append(
            PedestrianTrajectory(
                track_id=track_id,
                history=history_by_track.get(track_id, []),
                prediction=prediction_by_track[track_id],
            )
        )
    return trajectories


def load_prediction_points(predictions_csv: Path) -> dict[int, list]:
    """Load predicted future points grouped by track ID."""
    from vlm.prompt_builder import Point2D

    predictions_csv = predictions_csv.expanduser()
    if not predictions_csv.is_file():
        raise FileNotFoundError(f"Prediction CSV does not exist: {predictions_csv}")

    grouped: dict[int, list[Point2D]] = defaultdict(list)
    with predictions_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"track_id", "timestep", "pred_x", "pred_y"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Prediction CSV is missing columns: {sorted(missing_columns)}")

        rows = sorted(reader, key=lambda row: (int(row["track_id"]), int(row["timestep"])))
        for row in rows:
            grouped[int(row["track_id"])].append(
                Point2D(float(row["pred_x"]), float(row["pred_y"]))
            )
    return dict(grouped)


def load_history_points(history_csv: Path) -> dict[int, list]:
    """Load BEV history points grouped by track ID."""
    from vlm.prompt_builder import Point2D

    history_csv = history_csv.expanduser()
    if not history_csv.is_file():
        raise FileNotFoundError(f"History CSV does not exist: {history_csv}")

    grouped: dict[int, list[Point2D]] = defaultdict(list)
    with history_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"track_id", "world_x", "world_y"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"History CSV is missing columns: {sorted(missing_columns)}")

        for row in reader:
            grouped[int(row["track_id"])].append(
                Point2D(float(row["world_x"]), float(row["world_y"]))
            )
    return {track_id: points[-8:] for track_id, points in grouped.items()}


def write_json(payload: dict, output_path: Path) -> None:
    """Write JSON payload to disk."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_text(text: str, output_path: Path) -> None:
    """Write text to disk."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

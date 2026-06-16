"""Run Stage 10 pluggable VLM pedestrian navigation risk reasoning."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for VLM risk reasoning."""
    parser = argparse.ArgumentParser(description="Run VLM risk reasoning.")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Prediction CSV with pred_x/pred_y per track.",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=None,
        help="Optional BEV trajectory CSV for pedestrian history.",
    )
    parser.add_argument("--frame", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--frame-image",
        type=Path,
        default=None,
        help="Optional current frame image path.",
    )
    parser.add_argument("--bev-image", type=Path, default=None, help="Optional BEV image path.")
    parser.add_argument(
        "--context-json",
        type=Path,
        default=None,
        help="Optional planning/pipeline context JSON.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/vlm.yaml"))
    parser.add_argument(
        "--mode",
        choices=["mock", "api", "local"],
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--vlm-mode",
        choices=["mock", "api", "local"],
        default=None,
        help="VLM client mode. Defaults to config provider or mock.",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help="VLM model name. Priority: CLI > VLM_MODEL env > configs/vlm.yaml.",
    )
    parser.add_argument("--robot-x", type=float, default=0.0)
    parser.add_argument("--robot-y", type=float, default=0.0)
    parser.add_argument("--goal-x", type=float, default=0.0)
    parser.add_argument("--goal-y", type=float, default=10.0)
    parser.add_argument("--top-k", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--top-k-pedestrians", type=int, default=5)
    parser.add_argument("--max-points-per-track", type=int, default=6)
    parser.add_argument("--max-prompt-chars", type=int, default=20_000)
    parser.add_argument("--dry-run", action="store_true", help="Print prompt and skip VLM call.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/vlm_risk/risk_assessment.json"),
    )
    parser.add_argument(
        "--prompt-output",
        type=Path,
        default=Path("reports/vlm_risk/vlm_prompt.txt"),
    )
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=Path("reports/vlm_risk/vlm_raw_response.txt"),
    )
    parser.add_argument(
        "--context-output",
        type=Path,
        default=Path("reports/vlm_risk/vlm_context_compact.json"),
    )
    parser.add_argument(
        "--full-stats-output",
        type=Path,
        default=Path("reports/vlm_risk/vlm_context_full_stats.json"),
    )
    parser.add_argument(
        "--error-output",
        type=Path,
        default=Path("reports/vlm_risk/vlm_error_response.txt"),
    )
    parser.add_argument(
        "--save-request-payload-debug",
        type=Path,
        default=None,
        help="Write a redacted request debug JSON without API key or full base64 data.",
    )
    return parser.parse_args()


def main() -> None:
    """Build a VLM prompt, run risk reasoning, and write strict JSON output."""
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from vlm.prompt_builder import build_compact_prompt_and_context
    from vlm.schema import Point2D, RiskReasoningInput
    from vlm.vlm_client import create_vlm_client

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("run_vlm_risk")

    config = load_yaml(args.config)
    vlm_config = config.get("vlm", {})
    risk_config = config.get("risk", {})
    context_payload = load_json(args.context_json) if args.context_json is not None else {}
    frame_image = args.frame_image or args.frame
    full_stats: dict[str, Any] = {
        "num_history_rows_loaded": 0,
        "num_prediction_rows_loaded": 0,
    }
    trajectories = []
    if args.predictions is not None:
        trajectories, full_stats = build_pedestrian_trajectories(
            predictions_csv=args.predictions,
            history_csv=args.history,
        )
    top_k_pedestrians = args.top_k_pedestrians if args.top_k is None else args.top_k
    planning_context = build_planning_context(
        context_payload=context_payload,
        fallback_start=Point2D(args.robot_x, args.robot_y),
        fallback_goal=Point2D(args.goal_x, args.goal_y),
    )
    reasoning_input = RiskReasoningInput(
        frame_path=frame_image,
        bev_image_path=args.bev_image,
        robot_position=planning_context.robot_start,
        robot_goal=planning_context.original_goal,
        pedestrian_trajectories=trajectories,
        planning_context=planning_context,
        extra_context=context_payload,
    )
    prompt, context = build_compact_prompt_and_context(
        reasoning_input=reasoning_input,
        top_k_pedestrians=top_k_pedestrians,
        max_points_per_track=args.max_points_per_track,
        max_prompt_chars=args.max_prompt_chars,
        full_stats=full_stats,
    )
    full_stats.update(
        {
            "num_tracks_loaded": len(trajectories),
            "num_pedestrians_in_context": context["pedestrians"]["num_in_context"],
            "top_k_pedestrians": top_k_pedestrians,
            "max_points_per_track": args.max_points_per_track,
            "prompt_chars": len(prompt),
            "context_json_chars": len(json.dumps(context)),
            "max_prompt_chars": args.max_prompt_chars,
        }
    )
    write_text(prompt, args.prompt_output)
    write_json(context, args.context_output)
    write_json(full_stats, args.full_stats_output)
    provider = args.vlm_mode or args.mode or str(vlm_config.get("provider", "mock"))
    model = args.vlm_model or os.environ.get("VLM_MODEL") or str(
        vlm_config.get("model", "qwen3-vl-flash")
    )

    if args.dry_run:
        if args.save_request_payload_debug is not None:
            from vlm.vlm_api import build_request_debug_payload

            debug_payload = build_request_debug_payload(
                model=model,
                reasoning_input=reasoning_input,
                prompt=prompt,
                temperature=float(vlm_config.get("temperature", 0.0)),
            )
            enrich_request_debug_payload(
                debug_payload=debug_payload,
                context=context,
                full_stats=full_stats,
            )
            write_json(debug_payload, args.save_request_payload_debug)
        print(prompt)
        logger.info("Dry-run enabled; wrote prompt to %s.", args.prompt_output)
        logger.info("Dry-run enabled; wrote context to %s.", args.context_output)
        return

    api_url = os.environ.get("VLM_API_URL") or vlm_config.get("api_url")
    client = create_vlm_client(
        provider=provider,
        api_key_env=str(vlm_config.get("api_key_env", "VLM_API_KEY")),
        model=model,
        api_url=api_url,
        high_risk_distance=float(risk_config.get("high_risk_distance", 1.0)),
        medium_risk_distance=float(risk_config.get("medium_risk_distance", 2.5)),
        timeout_seconds=float(vlm_config.get("timeout_seconds", 30.0)),
        max_retries=int(vlm_config.get("max_retries", 2)),
        temperature=float(vlm_config.get("temperature", 0.0)),
        max_tokens=int(vlm_config.get("max_tokens", 512)),
        fallback_action=str(risk_config.get("fallback_action", "stop")),
        error_output_path=args.error_output,
    )
    if args.save_request_payload_debug is not None:
        if hasattr(client, "write_request_debug_payload"):
            client.write_request_debug_payload(
                reasoning_input=reasoning_input,
                prompt=prompt,
                output_path=args.save_request_payload_debug,
            )
            debug_payload = load_json(args.save_request_payload_debug)
            enrich_request_debug_payload(
                debug_payload=debug_payload,
                context=context,
                full_stats=full_stats,
            )
            write_json(debug_payload, args.save_request_payload_debug)
        else:
            write_json(
                {
                    "mode": provider,
                    "model": model,
                    "prompt_length": len(prompt),
                    "message_content_item_types": ["text"],
                },
                args.save_request_payload_debug,
            )
    result = client.assess_risk(reasoning_input=reasoning_input, prompt=prompt)
    output_payload = result.to_output_dict()
    output_payload["vlm_mode_requested"] = provider
    write_json(output_payload, args.output_json)
    write_text(result.raw_response, args.raw_output)
    logger.info("Wrote VLM prompt to %s.", args.prompt_output)
    logger.info("Wrote VLM context to %s.", args.context_output)
    logger.info("Wrote VLM raw response to %s.", args.raw_output)
    logger.info("Wrote risk assessment to %s: %s", args.output_json, output_payload)


def build_planning_context(
    context_payload: dict[str, Any],
    fallback_start: Any,
    fallback_goal: Any,
):
    """Build planning context from optional JSON with CLI fallbacks."""
    from vlm.schema import PlanningContext

    planning_metrics = context_payload.get("planning_metrics", {})
    pipeline = context_payload.get("pipeline", {})
    start = point_from_payload(
        context_payload.get("robot_start") or pipeline.get("robot_start"),
        fallback=fallback_start,
    )
    original_goal = point_from_payload(
        context_payload.get("original_goal") or pipeline.get("robot_goal"),
        fallback=fallback_goal,
    )
    adjusted_goal = point_from_payload(
        planning_metrics.get("adjusted_goal_world") or context_payload.get("adjusted_goal"),
        fallback=None,
    )
    safety_radius = planning_metrics.get("safety_radius", context_payload.get("safety_radius"))
    return PlanningContext(
        robot_start=start,
        original_goal=original_goal,
        adjusted_goal=adjusted_goal,
        safety_radius=None if safety_radius is None else float(safety_radius),
        planner_status=planning_metrics.get("planner_message"),
        path_found=optional_bool(planning_metrics.get("path_found")),
        collision_flag=optional_bool(planning_metrics.get("collision_flag")),
        safe_path_flag=optional_bool(planning_metrics.get("safe_path_flag")),
        success_flag=optional_bool(planning_metrics.get("success_flag")),
    )


def point_from_payload(payload: Any, fallback: Any) -> Any:
    """Parse a point from dict/list payload with fallback."""
    from vlm.schema import Point2D

    if payload is None:
        return fallback
    if isinstance(payload, dict):
        if "x" in payload and "y" in payload:
            return Point2D(float(payload["x"]), float(payload["y"]))
        if "world_x" in payload and "world_y" in payload:
            return Point2D(float(payload["world_x"]), float(payload["world_y"]))
    if isinstance(payload, list | tuple) and len(payload) >= 2:
        return Point2D(float(payload[0]), float(payload[1]))
    return fallback


def optional_bool(value: Any) -> bool | None:
    """Return bool or None for optional context values."""
    if value is None:
        return None
    return bool(value)


def enrich_request_debug_payload(
    debug_payload: dict[str, Any],
    context: dict[str, Any],
    full_stats: dict[str, Any],
) -> None:
    """Add compact-context stats to a redacted request debug payload."""
    debug_payload["prompt_chars"] = debug_payload.get("prompt_length", 0)
    debug_payload["context_json_chars"] = len(json.dumps(context))
    debug_payload["num_history_rows_loaded"] = full_stats.get("num_history_rows_loaded", 0)
    debug_payload["num_prediction_rows_loaded"] = full_stats.get("num_prediction_rows_loaded", 0)
    debug_payload["num_pedestrians_in_context"] = full_stats.get("num_pedestrians_in_context", 0)
    debug_payload["max_points_per_track"] = full_stats.get("max_points_per_track", 0)
    debug_payload["top_k_pedestrians"] = full_stats.get("top_k_pedestrians", 0)


def load_yaml(config_path: Path) -> dict[str, Any]:
    """Load YAML config if it exists."""
    config_path = config_path.expanduser()
    if not config_path.is_file():
        return {}
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def load_json(json_path: Path) -> dict[str, Any]:
    """Load JSON config if it exists."""
    json_path = json_path.expanduser()
    if not json_path.is_file():
        raise FileNotFoundError(f"Context JSON does not exist: {json_path}")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def build_pedestrian_trajectories(
    predictions_csv: Path,
    history_csv: Path | None,
) -> tuple[list, dict[str, int]]:
    """Build pedestrian trajectory objects from prediction and optional history CSVs."""
    from vlm.schema import PedestrianTrajectory

    prediction_by_track, num_prediction_rows = load_prediction_points(predictions_csv)
    if history_csv is not None:
        history_by_track, num_history_rows = load_history_points(history_csv)
    else:
        history_by_track = {}
        num_history_rows = 0
    trajectories = []
    for track_id in sorted(prediction_by_track):
        trajectories.append(
            PedestrianTrajectory(
                track_id=track_id,
                history=history_by_track.get(track_id, []),
                prediction=prediction_by_track[track_id],
            )
        )
    return trajectories, {
        "num_prediction_rows_loaded": num_prediction_rows,
        "num_history_rows_loaded": num_history_rows,
    }


def load_prediction_points(predictions_csv: Path) -> tuple[dict[int, list], int]:
    """Load predicted future points grouped by track ID."""
    from vlm.schema import Point2D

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
    return dict(grouped), len(rows)


def load_history_points(history_csv: Path) -> tuple[dict[int, list], int]:
    """Load BEV history points grouped by track ID."""
    from vlm.schema import Point2D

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

        row_count = 0
        for row in reader:
            row_count += 1
            grouped[int(row["track_id"])].append(
                Point2D(float(row["world_x"]), float(row["world_y"]))
            )
    return {track_id: points[-8:] for track_id, points in grouped.items()}, row_count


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

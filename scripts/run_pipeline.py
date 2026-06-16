"""Run the full video-to-planning demo pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


class PipelineError(RuntimeError):
    """Raised when a pipeline stage fails with a clear user-facing message."""


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the full pipeline."""
    parser = argparse.ArgumentParser(description="Run the full pedestrian-aware navigation demo.")
    parser.add_argument("--video", type=Path, required=True, help="Input video path.")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("configs/calibration.yaml"),
        help="Homography calibration YAML.",
    )
    parser.add_argument(
        "--predictor",
        choices=["constant_velocity", "cnn", "transformer"],
        default="constant_velocity",
        help="Trajectory predictor used for Stage 9.",
    )
    parser.add_argument(
        "--predictor-checkpoint",
        type=Path,
        default=None,
        help="Checkpoint required for cnn or transformer pipeline evaluation.",
    )
    parser.add_argument(
        "--vlm-mode",
        choices=["mock", "api"],
        default="mock",
        help="VLM client mode. API failures are recorded and can fall back to mock.",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help="VLM model name. Priority: CLI > VLM_MODEL env > configs/vlm.yaml.",
    )
    parser.add_argument("--skip-vlm", action="store_true", help="Skip VLM and use low-risk JSON.")
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu"],
        default="auto",
        help="Device for YOLO/deep predictor stages. Auto uses MPS when available.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Named run directory under outputs/runs/<run_name>/ when --output-dir is omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for all Stage 9 artifacts. Overrides --run-name when provided.",
    )
    parser.add_argument("--detector-model", default="yolov8n.pt", help="YOLO model path/name.")
    parser.add_argument("--obs-len", type=int, default=8, help="Predictor observation length.")
    parser.add_argument("--pred-len", type=int, default=12, help="Predictor horizon length.")
    parser.add_argument("--velocity-window", type=int, default=3)
    parser.add_argument(
        "--drop-out-of-bounds",
        action="store_true",
        help="Use Stage 4 BEV range filtering before prediction.",
    )
    parser.add_argument("--x-min", type=float, default=None)
    parser.add_argument("--x-max", type=float, default=None)
    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--safety-radius", type=float, default=None)
    parser.add_argument(
        "--hard-obstacle",
        action="store_true",
        default=None,
        help="Treat pedestrian risk cells as hard obstacles in planning.",
    )
    parser.add_argument("--auto-adjust-goal", action="store_true")
    parser.add_argument("--max-goal-search-radius", type=int, default=None)
    parser.add_argument("--start-x", type=float, default=None)
    parser.add_argument("--start-y", type=float, default=None)
    parser.add_argument("--goal-x", type=float, default=None)
    parser.add_argument("--goal-y", type=float, default=None)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap for demo frames. Default is no cap in full mode.",
    )
    parser.add_argument(
        "--max-demo-frames",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--demo-fps",
        type=float,
        default=None,
        help="FPS for the final demo. Default uses the input video FPS.",
    )
    parser.add_argument(
        "--demo-mode",
        choices=["full", "summary"],
        default="full",
        help="Use full for source-video duration or summary for a short summary_demo.mp4.",
    )
    return parser.parse_args()


def main() -> None:
    """Run all pipeline stages and write a final demo bundle."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from visualization.make_demo import extract_video_frame, inspect_video_info, make_final_demo

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("run_pipeline")

    output_dir = resolve_output_dir(run_name=args.run_name, output_dir=args.output_dir)
    args.output_dir = output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = build_artifact_paths(output_dir)
    stage_results: list[dict[str, Any]] = []

    try:
        require_file(args.video, "input video")
        require_file(args.calibration, "calibration config")
        require_file(repo_root / "configs/planner.yaml", "planner config")
        require_file(repo_root / "configs/vlm.yaml", "VLM config")
        validate_predictor_args(args)
        max_frames = args.max_frames if args.max_frames is not None else args.max_demo_frames
        planner_config = load_yaml(repo_root / "configs/planner.yaml")
        vlm_config = load_yaml(repo_root / "configs/vlm.yaml").get("vlm", {})
        vlm_model = resolve_vlm_model(args=args, vlm_config=vlm_config)
        pipeline_config = build_pipeline_config(
            args=args,
            repo_root=repo_root,
            output_dir=output_dir,
            planner_config=planner_config,
            vlm_model=vlm_model,
        )
        write_json(pipeline_config, artifacts["pipeline_config_json"])

        logger.info("Running Stage 9 pipeline into %s.", output_dir)
        extract_video_frame(args.video, artifacts["current_frame"], frame_index=0)
        require_file(artifacts["current_frame"], "current frame image")

        run_stage(
            name="detection",
            command=[
                sys.executable,
                str(repo_root / "scripts/run_detection.py"),
                "--video",
                str(args.video),
                "--output-video",
                str(artifacts["detection_video"]),
                "--output-csv",
                str(artifacts["detections_csv"]),
                "--model",
                args.detector_model,
                "--device",
                args.device,
            ],
            expected_outputs=[artifacts["detection_video"], artifacts["detections_csv"]],
            stage_results=stage_results,
        )

        run_stage(
            name="tracking",
            command=[
                sys.executable,
                str(repo_root / "scripts/run_tracking.py"),
                "--detections",
                str(artifacts["detections_csv"]),
                "--video",
                str(args.video),
                "--output-video",
                str(artifacts["tracking_video"]),
                "--output-csv",
                str(artifacts["trajectories_csv"]),
                "--output-json",
                str(artifacts["trajectories_json"]),
            ],
            expected_outputs=[
                artifacts["tracking_video"],
                artifacts["trajectories_csv"],
                artifacts["trajectories_json"],
            ],
            stage_results=stage_results,
        )

        bev_command = [
            sys.executable,
            str(repo_root / "scripts/run_bev_mapping.py"),
            "--trajectories",
            str(artifacts["trajectories_csv"]),
            "--config",
            str(args.calibration),
            "--output-csv",
            str(artifacts["trajectories_bev_csv"]),
            "--output-image",
            str(artifacts["bev_image"]),
            "--output-video",
            str(artifacts["bev_video"]),
            "--audit-json",
            str(artifacts["bev_audit_json"]),
            "--filtered-csv",
            str(artifacts["trajectories_bev_filtered_csv"]),
        ]
        add_optional_bounds(bev_command, args)
        if args.drop_out_of_bounds:
            bev_command.append("--drop-out-of-bounds")
        bev_expected = [
            artifacts["trajectories_bev_csv"],
            artifacts["bev_image"],
            artifacts["bev_video"],
            artifacts["bev_audit_json"],
        ]
        if args.drop_out_of_bounds:
            bev_expected.append(artifacts["trajectories_bev_filtered_csv"])
        run_stage(
            name="bev_mapping",
            command=bev_command,
            expected_outputs=bev_expected,
            stage_results=stage_results,
        )
        prediction_input = (
            artifacts["trajectories_bev_filtered_csv"]
            if args.drop_out_of_bounds
            else artifacts["trajectories_bev_csv"]
        )

        prediction_command = [
            sys.executable,
            str(repo_root / "scripts/evaluate_predictor.py"),
            "--input",
            str(prediction_input),
            "--method",
            args.predictor,
            "--obs-len",
            str(args.obs_len),
            "--pred-len",
            str(args.pred_len),
            "--velocity-window",
            str(args.velocity_window),
            "--output-csv",
            str(artifacts["predictions_csv"]),
            "--metrics-json",
            str(artifacts["predictor_metrics_json"]),
            "--output-figure",
            str(artifacts["prediction_image"]),
            "--device",
            args.device,
        ]
        if args.predictor_checkpoint is not None:
            prediction_command.extend(["--checkpoint", str(args.predictor_checkpoint)])
        run_stage(
            name="prediction",
            command=prediction_command,
            expected_outputs=[
                artifacts["predictions_csv"],
                artifacts["predictor_metrics_json"],
                artifacts["prediction_image"],
            ],
            stage_results=stage_results,
        )

        if args.skip_vlm:
            write_json(
                {
                    "risk_level": "low",
                    "reason": "VLM stage skipped by --skip-vlm.",
                    "suggested_action": "move_forward",
                    "critical_pedestrian_ids": [],
                    "confidence": 0.0,
                    "vlm_mode_requested": args.vlm_mode,
                    "vlm_mode_used": "skipped",
                    "vlm_fallback_reason": None,
                },
                artifacts["risk_json"],
            )
            write_text("VLM skipped by --skip-vlm.", artifacts["vlm_raw_response"])
            write_json({"skip_vlm": True}, artifacts["vlm_context_json"])
            write_json(read_json(artifacts["risk_json"]), artifacts["risk_decisions_json"])
            stage_results.append({"name": "vlm_risk", "status": "skipped", "seconds": 0.0})
        else:
            vlm_mode_used = args.vlm_mode
            vlm_fallback_reason = None
            vlm_command = [
                sys.executable,
                str(repo_root / "scripts/run_vlm_risk.py"),
                "--predictions",
                str(artifacts["predictions_csv"]),
                "--history",
                str(prediction_input),
                "--frame",
                str(artifacts["current_frame"]),
                "--bev-image",
                str(artifacts["bev_image"]),
                "--context-json",
                str(artifacts["pipeline_config_json"]),
                "--config",
                str(repo_root / "configs/vlm.yaml"),
                "--vlm-mode",
                args.vlm_mode,
                "--vlm-model",
                vlm_model,
                "--output-json",
                str(artifacts["risk_json"]),
                "--prompt-output",
                str(artifacts["risk_prompt"]),
                "--raw-output",
                str(artifacts["vlm_raw_response"]),
                "--context-output",
                str(artifacts["vlm_context_json"]),
                "--error-output",
                str(artifacts["vlm_error_response"]),
            ]
            add_vlm_robot_args(vlm_command, args)
            try:
                run_stage(
                    name="vlm_risk",
                    command=vlm_command,
                    expected_outputs=[
                        artifacts["risk_json"],
                        artifacts["risk_prompt"],
                        artifacts["vlm_raw_response"],
                        artifacts["vlm_context_json"],
                    ],
                    stage_results=stage_results,
                )
            except PipelineError as exc:
                if args.vlm_mode != "api":
                    raise
                vlm_mode_used = "mock"
                vlm_fallback_reason = str(exc)
                logger.warning("API VLM failed; falling back to mock. Reason: %s", exc)
                fallback_command = [
                    item if item != "api" else "mock"
                    for item in vlm_command
                ]
                run_stage(
                    name="vlm_risk_mock_fallback",
                    command=fallback_command,
                    expected_outputs=[
                        artifacts["risk_json"],
                        artifacts["risk_prompt"],
                        artifacts["vlm_raw_response"],
                        artifacts["vlm_context_json"],
                    ],
                    stage_results=stage_results,
                )
            risk_payload = read_json(artifacts["risk_json"])
            risk_payload["vlm_mode_requested"] = args.vlm_mode
            risk_payload["vlm_mode_used"] = vlm_mode_used
            risk_payload["vlm_fallback_reason"] = vlm_fallback_reason
            write_json(risk_payload, artifacts["risk_json"])
            write_json(read_json(artifacts["risk_json"]), artifacts["risk_decisions_json"])

        planning_command = [
            sys.executable,
            str(repo_root / "scripts/run_planning.py"),
            "--predictions",
            str(artifacts["predictions_csv"]),
            "--config",
            str(repo_root / "configs/planner.yaml"),
            "--risk-json",
            str(artifacts["risk_json"]),
            "--output-figure",
            str(artifacts["planning_image"]),
            "--output-path",
            str(artifacts["planned_path_csv"]),
            "--metrics-json",
            str(artifacts["planning_metrics_json"]),
        ]
        add_robot_args(planning_command, args)
        if args.safety_radius is not None:
            planning_command.extend(["--safety-radius", str(args.safety_radius)])
        if args.hard_obstacle:
            planning_command.append("--hard-obstacle")
        if args.auto_adjust_goal:
            planning_command.append("--auto-adjust-goal")
        if args.max_goal_search_radius is not None:
            planning_command.extend(["--max-goal-search-radius", str(args.max_goal_search_radius)])
        run_stage(
            name="planning",
            command=planning_command,
            expected_outputs=[
                artifacts["planning_image"],
                artifacts["planned_path_csv"],
                artifacts["planning_metrics_json"],
            ],
            stage_results=stage_results,
        )

        demo_output = (
            artifacts["summary_demo_video"]
            if args.demo_mode == "summary"
            else artifacts["final_demo_video"]
        )
        demo_start = time.monotonic()
        demo_result = make_final_demo(
            source_video=args.video,
            detection_video=artifacts["detection_video"],
            tracking_video=artifacts["tracking_video"],
            bev_video=artifacts["bev_video"],
            bev_image=artifacts["bev_image"],
            prediction_image=artifacts["prediction_image"],
            planning_image=artifacts["planning_image"],
            output_video=demo_output,
            risk_json=artifacts["risk_json"],
            planning_metrics_json=artifacts["planning_metrics_json"],
            max_frames=max_frames,
            demo_fps=args.demo_fps,
            demo_mode=args.demo_mode,
        )
        stage_results.append(
            {
                "name": "make_demo",
                "status": "success",
                "seconds": round(time.monotonic() - demo_start, 3),
                "frames_written": demo_result["written_frames"],
                "expected_frames": demo_result["expected_frames"],
                "fps_used": demo_result["fps_used"],
                "demo_mode": args.demo_mode,
            }
        )
        require_file(demo_output, "demo video")

        video_audit = {
            "input_video": inspect_video_info(args.video),
            "detection_video": inspect_video_info(artifacts["detection_video"]),
            "tracking_video": inspect_video_info(artifacts["tracking_video"]),
            "bev_video": inspect_video_info(artifacts["bev_video"]),
            "demo_video": inspect_video_info(demo_output),
            "written_frames": demo_result["written_frames"],
            "expected_frames": demo_result["expected_frames"],
            "fps_used": demo_result["fps_used"],
            "demo_mode": args.demo_mode,
        }
        logger.info(
            "Video audit summary: input_duration=%.3fs, demo_duration=%.3fs, "
            "written_frames=%s, expected_frames=%s, fps_used=%.3f.",
            video_audit["input_video"]["duration_seconds"],
            video_audit["demo_video"]["duration_seconds"],
            video_audit["written_frames"],
            video_audit["expected_frames"],
            video_audit["fps_used"],
        )
        write_json(video_audit, artifacts["video_audit_json"])

        metrics = build_pipeline_metrics(
            args=args,
            artifacts=artifacts,
            stage_results=stage_results,
            prediction_input=prediction_input,
            demo_result=demo_result,
            video_audit=video_audit,
            demo_output=demo_output,
            pipeline_config=pipeline_config,
        )
        write_json(metrics, artifacts["pipeline_metrics_json"])
        logger.info("Pipeline complete. Demo video: %s", demo_output)
        logger.info("Pipeline metrics: %s", artifacts["pipeline_metrics_json"])
    except PipelineError:
        raise
    except Exception as exc:
        raise PipelineError(f"Pipeline failed: {exc}") from exc


def resolve_output_dir(run_name: str | None, output_dir: Path | None) -> Path:
    """Resolve the pipeline output directory without breaking the legacy default."""
    if output_dir is not None:
        return output_dir.expanduser()
    if run_name:
        validate_run_name(run_name)
        return Path("outputs/runs") / run_name
    return Path("outputs/demo_run")


def validate_run_name(run_name: str) -> None:
    """Validate that a run name is a directory name, not a path."""
    if not run_name.strip():
        raise PipelineError("--run-name must not be empty.")
    run_path = Path(run_name)
    if run_path.name != run_name or run_name in {".", ".."}:
        raise PipelineError("--run-name must be a simple directory name without path separators.")


def resolve_vlm_model(args: argparse.Namespace, vlm_config: dict[str, Any]) -> str:
    """Resolve VLM model with CLI > environment > config priority."""
    return args.vlm_model or os.environ.get("VLM_MODEL") or str(
        vlm_config.get("model", "qwen3-vl-flash")
    )


def build_pipeline_config(
    args: argparse.Namespace,
    repo_root: Path,
    output_dir: Path,
    planner_config: dict[str, Any],
    vlm_model: str,
) -> dict[str, Any]:
    """Build a reproducibility config for a named pipeline run."""
    costmap_config = planner_config.get("costmap", {})
    safety_radius = args.safety_radius
    if safety_radius is None:
        safety_radius = float(
            costmap_config.get(
                "safety_radius_meters",
                costmap_config.get("pedestrian_radius_meters", 0.8),
            )
        )
    hard_obstacle = (
        bool(args.hard_obstacle)
        if args.hard_obstacle is not None
        else bool(costmap_config.get("hard_obstacle", False))
    )
    return {
        "input_video": str(args.video),
        "calibration": str(args.calibration),
        "predictor_method": args.predictor,
        "predictor_checkpoint": None
        if args.predictor_checkpoint is None
        else str(args.predictor_checkpoint),
        "vlm_mode": args.vlm_mode,
        "vlm_model": vlm_model,
        "skip_vlm": bool(args.skip_vlm),
        "safety_radius": safety_radius,
        "hard_obstacle": hard_obstacle,
        "auto_adjust_goal": bool(args.auto_adjust_goal),
        "max_goal_search_radius": args.max_goal_search_radius,
        "drop_out_of_bounds": bool(args.drop_out_of_bounds),
        "bounds": {
            "x_min": args.x_min,
            "x_max": args.x_max,
            "y_min": args.y_min,
            "y_max": args.y_max,
        },
        "demo_mode": args.demo_mode,
        "demo_fps": args.demo_fps,
        "max_frames": args.max_frames
        if args.max_frames is not None
        else args.max_demo_frames,
        "device": args.device,
        "run_name": args.run_name,
        "output_dir": str(output_dir),
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit_hash": get_git_commit_hash(repo_root),
    }


def get_git_commit_hash(repo_root: Path) -> str | None:
    """Return the current git commit hash when available."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    commit_hash = completed.stdout.strip()
    return commit_hash or None


def build_artifact_paths(output_dir: Path) -> dict[str, Path]:
    """Return all Stage 9 artifact paths."""
    return {
        "current_frame": output_dir / "current_frame.jpg",
        "detection_video": output_dir / "detection_result.mp4",
        "detections_csv": output_dir / "detections.csv",
        "tracking_video": output_dir / "tracking_result.mp4",
        "trajectories_csv": output_dir / "trajectories.csv",
        "trajectories_json": output_dir / "trajectories.json",
        "trajectories_bev_csv": output_dir / "trajectories_bev.csv",
        "trajectories_bev_filtered_csv": output_dir / "trajectories_bev_filtered.csv",
        "bev_image": output_dir / "bev_result.png",
        "bev_video": output_dir / "bev_result.mp4",
        "bev_audit_json": output_dir / "bev_audit.json",
        "predictions_csv": output_dir / "predictions.csv",
        "predictor_metrics_json": output_dir / "predictor_metrics.json",
        "prediction_image": output_dir / "prediction_result.png",
        "risk_json": output_dir / "risk_assessment.json",
        "risk_decisions_json": output_dir / "risk_decisions.json",
        "risk_prompt": output_dir / "vlm_prompt.txt",
        "vlm_raw_response": output_dir / "vlm_raw_response.txt",
        "vlm_context_json": output_dir / "vlm_context.json",
        "vlm_error_response": output_dir / "vlm_error_response.txt",
        "planning_image": output_dir / "planning_result.png",
        "planned_path_csv": output_dir / "planned_path.csv",
        "planning_metrics_json": output_dir / "planning_metrics.json",
        "final_demo_video": output_dir / "final_demo.mp4",
        "summary_demo_video": output_dir / "summary_demo.mp4",
        "pipeline_metrics_json": output_dir / "metrics.json",
        "pipeline_config_json": output_dir / "pipeline_config.json",
        "video_audit_json": output_dir / "video_audit.json",
    }


def run_stage(
    name: str,
    command: list[str],
    expected_outputs: list[Path],
    stage_results: list[dict[str, Any]],
) -> None:
    """Run one subprocess stage and verify all expected outputs."""
    start = time.monotonic()
    logging.getLogger("run_pipeline").info("Starting stage '%s'.", name)
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        message = (
            f"Stage '{name}' failed with exit code {exc.returncode}.\n"
            f"Command: {' '.join(command)}\n"
            f"STDOUT:\n{exc.stdout}\n"
            f"STDERR:\n{exc.stderr}"
        )
        raise PipelineError(message) from exc
    for output in expected_outputs:
        require_file(output, f"{name} output")
    stage_results.append(
        {
            "name": name,
            "status": "success",
            "seconds": round(time.monotonic() - start, 3),
            "command": command,
            "stdout_tail": tail_text(completed.stdout),
            "stderr_tail": tail_text(completed.stderr),
        }
    )


def validate_predictor_args(args: argparse.Namespace) -> None:
    """Validate predictor-specific arguments."""
    if args.predictor in {"cnn", "transformer"}:
        if args.predictor_checkpoint is None:
            raise PipelineError(
                f"--predictor-checkpoint is required when --predictor={args.predictor}."
            )
        require_file(args.predictor_checkpoint, "predictor checkpoint")


def add_optional_bounds(command: list[str], args: argparse.Namespace) -> None:
    """Append optional BEV bounds to a command."""
    for flag, value in [
        ("--x-min", args.x_min),
        ("--x-max", args.x_max),
        ("--y-min", args.y_min),
        ("--y-max", args.y_max),
    ]:
        if value is not None:
            command.extend([flag, str(value)])


def add_robot_args(command: list[str], args: argparse.Namespace) -> None:
    """Append optional robot start and goal arguments."""
    for flag, value in [
        ("--start-x", args.start_x),
        ("--start-y", args.start_y),
        ("--goal-x", args.goal_x),
        ("--goal-y", args.goal_y),
    ]:
        if value is not None:
            command.extend([flag, str(value)])


def add_vlm_robot_args(command: list[str], args: argparse.Namespace) -> None:
    """Append robot arguments using the Stage 7 VLM CLI names."""
    for flag, value in [
        ("--robot-x", args.start_x),
        ("--robot-y", args.start_y),
        ("--goal-x", args.goal_x),
        ("--goal-y", args.goal_y),
    ]:
        if value is not None:
            command.extend([flag, str(value)])


def build_pipeline_metrics(
    args: argparse.Namespace,
    artifacts: dict[str, Path],
    stage_results: list[dict[str, Any]],
    prediction_input: Path,
    demo_result: dict[str, Any],
    video_audit: dict[str, Any],
    demo_output: Path,
    pipeline_config: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate measured metrics and artifact paths into one JSON payload."""
    planning_metrics = read_json(artifacts["planning_metrics_json"])
    predictor_metrics = read_json(artifacts["predictor_metrics_json"])
    risk_decision = read_json(artifacts["risk_json"])
    bev_audit = read_json(artifacts["bev_audit_json"])
    return {
        "pipeline": {
            "video": str(args.video),
            "calibration": str(args.calibration),
            "predictor": args.predictor,
            "vlm_mode": args.vlm_mode,
            "skip_vlm": bool(args.skip_vlm),
            "device": args.device,
            "demo_mode": args.demo_mode,
            "demo_fps": args.demo_fps,
            "max_frames": args.max_frames
            if args.max_frames is not None
            else args.max_demo_frames,
            "output_dir": str(args.output_dir),
            "run_name": args.run_name,
            "prediction_input": str(prediction_input),
            "demo_output": str(demo_output),
        },
        "counts": {
            "detections": count_csv_rows(artifacts["detections_csv"]),
            "trajectories": count_csv_rows(artifacts["trajectories_csv"]),
            "bev_trajectories": count_csv_rows(artifacts["trajectories_bev_csv"]),
            "predictions": count_csv_rows(artifacts["predictions_csv"]),
            "planned_path_points": count_csv_rows(artifacts["planned_path_csv"]),
        },
        "risk_decision": risk_decision,
        "vlm": {
            "vlm_mode_requested": risk_decision.get("vlm_mode_requested", args.vlm_mode),
            "vlm_mode_used": risk_decision.get("vlm_mode_used", args.vlm_mode),
            "vlm_fallback_reason": risk_decision.get("vlm_fallback_reason"),
        },
        "predictor_metrics": predictor_metrics,
        "planning_metrics": planning_metrics,
        "bev_audit": bev_audit,
        "video_audit": video_audit,
        "pipeline_config": pipeline_config,
        "demo_result": demo_result,
        "stages": stage_results,
        "artifacts": {key: str(path) for key, path in artifacts.items()},
    }


def require_file(path: Path, label: str) -> None:
    """Ensure a required file exists before or after a stage."""
    path = path.expanduser()
    if not path.is_file():
        raise PipelineError(f"Required {label} does not exist: {path}")


def count_csv_rows(csv_path: Path) -> int:
    """Count data rows in a CSV file without assuming a particular schema."""
    require_file(csv_path, "CSV file")
    with csv_path.expanduser().open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        next(reader, None)
        return sum(1 for _ in reader)


def read_json(json_path: Path) -> dict[str, Any]:
    """Read JSON from disk."""
    require_file(json_path, "JSON file")
    return json.loads(json_path.expanduser().read_text(encoding="utf-8"))


def load_yaml(config_path: Path) -> dict[str, Any]:
    """Load YAML from disk."""
    require_file(config_path, "YAML file")
    loaded = yaml.safe_load(config_path.expanduser().read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def write_json(payload: dict[str, Any], output_path: Path) -> None:
    """Write JSON to disk."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_text(text: str, output_path: Path) -> None:
    """Write text to disk."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


def tail_text(text: str, max_chars: int = 2000) -> str:
    """Return a compact command-output tail for metrics/debugging."""
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


if __name__ == "__main__":
    try:
        main()
    except PipelineError as exc:
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s | %(message)s")
        logging.error("%s", exc)
        raise SystemExit(1) from exc

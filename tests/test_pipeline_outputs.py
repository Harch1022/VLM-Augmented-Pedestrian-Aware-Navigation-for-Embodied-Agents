"""Tests for Stage 9 run output management."""

from __future__ import annotations

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

import pytest


def test_resolve_output_dir_keeps_legacy_default() -> None:
    """Without run-name or output-dir, pipeline should keep the existing default."""
    run_pipeline = load_run_pipeline_module()

    output_dir = run_pipeline.resolve_output_dir(run_name=None, output_dir=None)

    assert output_dir == Path("outputs/demo_run")


def test_resolve_output_dir_uses_run_name() -> None:
    """Named runs should go under outputs/runs/<run_name>."""
    run_pipeline = load_run_pipeline_module()

    output_dir = run_pipeline.resolve_output_dir(
        run_name="demo_mock_cv",
        output_dir=None,
    )

    assert output_dir == Path("outputs/runs/demo_mock_cv")


def test_output_dir_overrides_run_name(tmp_path: Path) -> None:
    """Explicit output-dir should take priority over run-name."""
    run_pipeline = load_run_pipeline_module()

    output_dir = run_pipeline.resolve_output_dir(
        run_name="demo_mock_cv",
        output_dir=tmp_path / "custom",
    )

    assert output_dir == tmp_path / "custom"


def test_run_name_rejects_path_separators() -> None:
    """Run names should be simple directory names."""
    run_pipeline = load_run_pipeline_module()

    with pytest.raises(run_pipeline.PipelineError):
        run_pipeline.resolve_output_dir(run_name="../bad", output_dir=None)


def test_artifact_paths_include_run_management_outputs(tmp_path: Path) -> None:
    """Named run directories should include config and audit JSON outputs."""
    run_pipeline = load_run_pipeline_module()

    artifacts = run_pipeline.build_artifact_paths(tmp_path)

    assert artifacts["final_demo_video"] == tmp_path / "final_demo.mp4"
    assert artifacts["pipeline_metrics_json"] == tmp_path / "metrics.json"
    assert artifacts["risk_json"] == tmp_path / "risk_assessment.json"
    assert artifacts["planning_image"] == tmp_path / "planning_result.png"
    assert artifacts["planned_path_csv"] == tmp_path / "planned_path.csv"
    assert artifacts["pipeline_config_json"] == tmp_path / "pipeline_config.json"
    assert artifacts["video_audit_json"] == tmp_path / "video_audit.json"
    assert artifacts["vlm_pipeline_context_json"] == tmp_path / "vlm_pipeline_context.json"
    assert artifacts["vlm_request_debug_json"] == tmp_path / "vlm_request_debug.json"
    assert artifacts["vlm_error_response"] == tmp_path / "vlm_error_response.txt"


def test_pipeline_default_vlm_mode_is_mock(monkeypatch) -> None:
    """Pipeline should keep mock as the default VLM mode."""
    run_pipeline = load_run_pipeline_module()
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pipeline.py", "--video", "data/samples/test.mp4"],
    )

    args = run_pipeline.parse_args()

    assert args.vlm_mode == "mock"


def test_pipeline_argparse_accepts_compact_vlm_args(monkeypatch) -> None:
    """Pipeline CLI should pass compact VLM context controls through."""
    run_pipeline = load_run_pipeline_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_pipeline.py",
            "--video",
            "data/samples/test.mp4",
            "--vlm-mode",
            "mock",
            "--top-k-pedestrians",
            "3",
            "--max-points-per-track",
            "4",
            "--max-prompt-chars",
            "12000",
            "--auto-adjust-start",
            "--max-start-search-radius",
            "15",
        ],
    )

    args = run_pipeline.parse_args()

    assert args.vlm_mode == "mock"
    assert args.top_k_pedestrians == 3
    assert args.max_points_per_track == 4
    assert args.max_prompt_chars == 12000
    assert args.auto_adjust_start is True
    assert args.max_start_search_radius == 15


def test_pipeline_config_records_compact_vlm_args(tmp_path: Path) -> None:
    """Named run config should record VLM context compression settings."""
    run_pipeline = load_run_pipeline_module()
    args = make_pipeline_args(tmp_path)

    config = run_pipeline.build_pipeline_config(
        args=args,
        repo_root=Path(".").resolve(),
        output_dir=tmp_path,
        planner_config={"costmap": {"safety_radius_meters": 0.8}},
        vlm_model="qwen3-vl-flash",
    )

    assert config["top_k_pedestrians"] == 5
    assert config["max_points_per_track"] == 6
    assert config["max_prompt_chars"] == 20000
    assert config["auto_adjust_start"] is True
    assert config["max_start_search_radius"] == 20


def test_pipeline_metrics_records_vlm_fallback_and_error_paths(tmp_path: Path) -> None:
    """API fallback metrics should preserve mode, compression, and error file paths."""
    run_pipeline = load_run_pipeline_module()
    artifacts = run_pipeline.build_artifact_paths(tmp_path)
    args = make_pipeline_args(tmp_path)
    request_debug_path = artifacts["vlm_request_debug_json"]
    error_output_path = artifacts["vlm_error_response"]

    for key in [
        "detections_csv",
        "trajectories_csv",
        "trajectories_bev_csv",
        "predictions_csv",
        "planned_path_csv",
    ]:
        artifacts[key].write_text("id\n1\n", encoding="utf-8")
    artifacts["predictor_metrics_json"].write_text("{}", encoding="utf-8")
    artifacts["planning_metrics_json"].write_text(
        (
            "{"
            '"start_in_obstacle": true,'
            '"goal_in_obstacle": true,'
            '"start_adjusted": true,'
            '"goal_adjusted": true,'
            '"path_found": true,'
            '"safe_path_flag": true,'
            '"success_flag": true,'
            '"planner_message": "success",'
            '"adjusted_start_component_id": 1,'
            '"adjusted_goal_component_id": 1,'
            '"start_goal_same_component": true,'
            '"num_free_components": 2,'
            '"largest_free_component_size": 90,'
            '"free_cell_ratio": 0.9,'
            '"obstacle_cell_ratio": 0.1,'
            '"num_inflated_obstacle_cells": 10,'
            '"expanded_nodes": 42'
            "}"
        ),
        encoding="utf-8",
    )
    artifacts["bev_audit_json"].write_text("{}", encoding="utf-8")
    artifacts["risk_json"].write_text(
        (
            "{"
            '"risk_level": "high",'
            '"suggested_action": "stop",'
            '"critical_pedestrian_ids": [],'
            '"confidence": 0.0,'
            '"vlm_mode_requested": "api",'
            '"vlm_mode_used": "mock",'
            '"vlm_fallback_reason": "HTTP 400"'
            "}"
        ),
        encoding="utf-8",
    )
    artifacts["risk_prompt"].write_text("prompt", encoding="utf-8")
    artifacts["vlm_context_json"].write_text(
        (
            "{"
            '"planner": {'
            '"safety_radius": 0.8,'
            '"path_found": true,'
            '"collision_flag": false,'
            '"safe_path_flag": true,'
            '"success_flag": true,'
            '"goal_in_obstacle": true,'
            '"min_distance_to_pedestrians": 0.81,'
            '"final_action": "replan",'
            '"original_goal_grid": {"row": 55, "col": 60},'
            '"adjusted_goal_grid": {"row": 66, "col": 58}'
            "}"
            "}"
        ),
        encoding="utf-8",
    )
    artifacts["vlm_context_full_stats_json"].write_text(
        (
            "{"
            '"prompt_chars": 123,'
            '"context_json_chars": 45,'
            '"num_pedestrians_in_context": 2'
            "}"
        ),
        encoding="utf-8",
    )

    metrics = run_pipeline.build_pipeline_metrics(
        args=args,
        artifacts=artifacts,
        stage_results=[],
        prediction_input=artifacts["trajectories_bev_csv"],
        demo_result={},
        video_audit={},
        demo_output=artifacts["final_demo_video"],
        pipeline_config={},
        vlm_request_debug_path=request_debug_path,
        vlm_error_output_path=error_output_path,
    )

    assert metrics["vlm"]["vlm_mode_requested"] == "api"
    assert metrics["vlm"]["vlm_mode_used"] == "mock"
    assert metrics["vlm"]["vlm_fallback_reason"] == "HTTP 400"
    assert metrics["vlm"]["top_k_pedestrians"] == 5
    assert metrics["vlm"]["max_points_per_track"] == 6
    assert metrics["vlm"]["max_prompt_chars"] == 20000
    assert metrics["vlm"]["vlm_prompt_chars"] == 123
    assert metrics["vlm"]["vlm_context_json_chars"] == 45
    assert metrics["vlm"]["num_pedestrians_in_context"] == 2
    assert metrics["vlm"]["planner"]["safety_radius"] == 0.8
    assert metrics["vlm"]["planner"]["path_found"] is True
    assert metrics["vlm"]["planner"]["collision_flag"] is False
    assert metrics["vlm"]["planner"]["safe_path_flag"] is True
    assert metrics["vlm"]["planner"]["success_flag"] is True
    assert metrics["vlm"]["planner"]["goal_in_obstacle"] is True
    assert metrics["vlm"]["planner"]["min_distance_to_pedestrians"] == 0.81
    assert metrics["vlm"]["planner"]["final_action"] == "replan"
    assert metrics["vlm"]["planner"]["original_goal_grid"] == {"row": 55, "col": 60}
    assert metrics["vlm"]["planner"]["adjusted_goal_grid"] == {"row": 66, "col": 58}
    assert metrics["vlm"]["request_debug_json"] == str(request_debug_path)
    assert metrics["vlm"]["error_output"] == str(error_output_path)
    assert metrics["planning_safety"]["start_in_obstacle"] is True
    assert metrics["planning_safety"]["goal_in_obstacle"] is True
    assert metrics["planning_safety"]["start_adjusted"] is True
    assert metrics["planning_safety"]["goal_adjusted"] is True
    assert metrics["planning_safety"]["path_found"] is True
    assert metrics["planning_safety"]["safe_path_flag"] is True
    assert metrics["planning_safety"]["success_flag"] is True
    assert metrics["planning_safety"]["planner_message"] == "success"
    assert metrics["planning_safety"]["adjusted_start_component_id"] == 1
    assert metrics["planning_safety"]["adjusted_goal_component_id"] == 1
    assert metrics["planning_safety"]["start_goal_same_component"] is True
    assert metrics["planning_safety"]["num_free_components"] == 2
    assert metrics["planning_safety"]["largest_free_component_size"] == 90
    assert metrics["planning_safety"]["free_cell_ratio"] == 0.9
    assert metrics["planning_safety"]["obstacle_cell_ratio"] == 0.1
    assert metrics["planning_safety"]["num_inflated_obstacle_cells"] == 10
    assert metrics["planning_safety"]["expanded_nodes"] == 42


def test_post_planning_context_payload_records_planning_metrics() -> None:
    """Post-planning VLM context input should include planner metrics."""
    run_pipeline = load_run_pipeline_module()
    planning_metrics = {
        "safety_radius": 0.8,
        "path_found": True,
        "collision_flag": False,
        "safe_path_flag": True,
        "success_flag": True,
        "goal_in_obstacle": True,
        "min_distance_to_pedestrians": 0.81,
        "final_action": "replan",
        "original_goal_grid": {"row": 55, "col": 60},
        "adjusted_goal_grid": {"row": 66, "col": 58},
    }

    payload = run_pipeline.build_post_planning_context_payload(
        pipeline_config={"vlm_mode": "api"},
        planning_metrics=planning_metrics,
    )

    assert payload["vlm_mode"] == "api"
    assert payload["planning_metrics"] == planning_metrics


def test_replace_command_arg_updates_context_json() -> None:
    """Pipeline should be able to rerun VLM with the post-planning context JSON."""
    run_pipeline = load_run_pipeline_module()

    command = ["python", "scripts/run_vlm_risk.py", "--context-json", "old.json"]
    updated = run_pipeline.replace_command_arg(command, "--context-json", Path("new.json"))

    assert updated == ["python", "scripts/run_vlm_risk.py", "--context-json", "new.json"]
    assert command == ["python", "scripts/run_vlm_risk.py", "--context-json", "old.json"]


def test_resolve_vlm_model_priority(monkeypatch) -> None:
    """VLM model priority should be CLI > VLM_MODEL env > config."""
    run_pipeline = load_run_pipeline_module()

    cli_args = type("Args", (), {"vlm_model": "cli-model"})()
    assert run_pipeline.resolve_vlm_model(cli_args, {"model": "config-model"}) == "cli-model"

    env_args = type("Args", (), {"vlm_model": None})()
    monkeypatch.setenv("VLM_MODEL", "env-model")
    assert run_pipeline.resolve_vlm_model(env_args, {"model": "config-model"}) == "env-model"

    monkeypatch.delenv("VLM_MODEL", raising=False)
    assert run_pipeline.resolve_vlm_model(env_args, {"model": "config-model"}) == "config-model"


def make_pipeline_args(tmp_path: Path) -> Namespace:
    """Build a minimal argparse namespace for pipeline unit tests."""
    return Namespace(
        video=Path("data/samples/test.mp4"),
        calibration=Path("configs/calibration.yaml"),
        predictor="constant_velocity",
        predictor_checkpoint=None,
        vlm_mode="api",
        vlm_model="qwen3-vl-flash",
        top_k_pedestrians=5,
        max_points_per_track=6,
        max_prompt_chars=20000,
        save_request_payload_debug=None,
        error_output=None,
        skip_vlm=False,
        device="auto",
        run_name="demo_qwen3_vl_flash",
        output_dir=tmp_path,
        detector_model="yolov8n.pt",
        obs_len=8,
        pred_len=12,
        velocity_window=3,
        drop_out_of_bounds=False,
        x_min=None,
        x_max=None,
        y_min=None,
        y_max=None,
        safety_radius=None,
        hard_obstacle=True,
        auto_adjust_start=True,
        max_start_search_radius=20,
        auto_adjust_goal=True,
        max_goal_search_radius=20,
        prefer_connected_goal=True,
        prefer_largest_free_component=False,
        start_x=None,
        start_y=None,
        goal_x=None,
        goal_y=None,
        max_frames=None,
        max_demo_frames=None,
        demo_fps=None,
        demo_mode="full",
    )


def load_run_pipeline_module():
    """Load the pipeline script as a module for output management tests."""
    script_path = Path("scripts/run_pipeline.py").resolve()
    spec = importlib.util.spec_from_file_location("run_pipeline_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script module: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

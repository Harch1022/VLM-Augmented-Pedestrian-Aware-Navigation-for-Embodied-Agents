"""Tests for Stage 9 run output management."""

from __future__ import annotations

import importlib.util
import sys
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


def load_run_pipeline_module():
    """Load the pipeline script as a module for output management tests."""
    script_path = Path("scripts/run_pipeline.py").resolve()
    spec = importlib.util.spec_from_file_location("run_pipeline_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script module: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

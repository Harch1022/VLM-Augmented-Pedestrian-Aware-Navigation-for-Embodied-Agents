"""Smoke tests for the Stage 1 project skeleton."""

from pathlib import Path


def test_expected_directories_exist() -> None:
    """Verify that the initial project skeleton directories are present."""
    expected_dirs = [
        "configs",
        "data/raw",
        "data/processed",
        "data/samples",
        "outputs/videos",
        "outputs/figures",
        "outputs/predictions",
        "outputs/logs",
        "src/detection",
        "src/tracking",
        "src/calibration",
        "src/prediction",
        "src/vlm",
        "src/planning",
        "src/visualization",
        "scripts",
        "tests",
        "reports",
    ]

    missing = [path for path in expected_dirs if not Path(path).is_dir()]

    assert missing == []


def test_expected_configuration_files_exist() -> None:
    """Verify that the initial configuration files are present."""
    expected_files = [
        "configs/detector.yaml",
        "configs/calibration.yaml",
        "configs/tracker.yaml",
        "configs/predictor.yaml",
        "configs/planner.yaml",
        "configs/vlm.yaml",
        "README.md",
        "requirements.txt",
        "pyproject.toml",
    ]

    missing = [path for path in expected_files if not Path(path).is_file()]

    assert missing == []

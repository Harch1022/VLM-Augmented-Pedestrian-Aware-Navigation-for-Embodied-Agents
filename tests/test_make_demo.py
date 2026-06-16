"""Tests for Stage 9 final demo video generation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from visualization.make_demo import inspect_video_info, make_final_demo


def test_full_demo_uses_source_video_frame_count(tmp_path: Path) -> None:
    """Full demo should not collapse to a short static summary."""
    source_video = tmp_path / "source.mp4"
    detection_video = tmp_path / "detection.mp4"
    tracking_video = tmp_path / "tracking.mp4"
    bev_video = tmp_path / "bev.mp4"
    create_toy_video(source_video, frame_count=30, fps=10.0)
    create_toy_video(detection_video, frame_count=30, fps=10.0)
    create_toy_video(tracking_video, frame_count=30, fps=10.0)
    create_toy_video(bev_video, frame_count=8, fps=10.0)
    artifacts = create_static_artifacts(tmp_path)

    result = make_final_demo(
        source_video=source_video,
        detection_video=detection_video,
        tracking_video=tracking_video,
        bev_video=bev_video,
        bev_image=artifacts["bev_image"],
        prediction_image=artifacts["prediction_image"],
        planning_image=artifacts["planning_image"],
        output_video=tmp_path / "final_demo.mp4",
        risk_json=artifacts["risk_json"],
        planning_metrics_json=artifacts["planning_metrics_json"],
        demo_mode="full",
    )

    output_info = inspect_video_info(tmp_path / "final_demo.mp4")
    assert result["expected_frames"] == 30
    assert result["written_frames"] >= 30
    assert output_info["frame_count"] >= 30


def test_full_demo_holds_last_dynamic_frame_until_source_ends(tmp_path: Path) -> None:
    """Full demo should continue even if dynamic intermediate videos are shorter."""
    source_video = tmp_path / "source.mp4"
    detection_video = tmp_path / "detection.mp4"
    tracking_video = tmp_path / "tracking.mp4"
    create_toy_video(source_video, frame_count=30, fps=10.0)
    create_toy_video(detection_video, frame_count=5, fps=10.0)
    create_toy_video(tracking_video, frame_count=5, fps=10.0)
    artifacts = create_static_artifacts(tmp_path)

    result = make_final_demo(
        source_video=source_video,
        detection_video=detection_video,
        tracking_video=tracking_video,
        bev_video=None,
        bev_image=artifacts["bev_image"],
        prediction_image=artifacts["prediction_image"],
        planning_image=artifacts["planning_image"],
        output_video=tmp_path / "final_demo.mp4",
        risk_json=artifacts["risk_json"],
        planning_metrics_json=artifacts["planning_metrics_json"],
        demo_mode="full",
    )

    output_info = inspect_video_info(tmp_path / "final_demo.mp4")
    assert result["written_frames"] == 30
    assert output_info["frame_count"] >= 30


def test_summary_demo_can_be_short(tmp_path: Path) -> None:
    """Summary mode may intentionally generate a short video."""
    source_video = tmp_path / "source.mp4"
    detection_video = tmp_path / "detection.mp4"
    tracking_video = tmp_path / "tracking.mp4"
    create_toy_video(source_video, frame_count=30, fps=10.0)
    create_toy_video(detection_video, frame_count=30, fps=10.0)
    create_toy_video(tracking_video, frame_count=30, fps=10.0)
    artifacts = create_static_artifacts(tmp_path)

    result = make_final_demo(
        source_video=source_video,
        detection_video=detection_video,
        tracking_video=tracking_video,
        bev_video=None,
        bev_image=artifacts["bev_image"],
        prediction_image=artifacts["prediction_image"],
        planning_image=artifacts["planning_image"],
        output_video=tmp_path / "summary_demo.mp4",
        risk_json=artifacts["risk_json"],
        planning_metrics_json=artifacts["planning_metrics_json"],
        max_frames=5,
        demo_mode="summary",
    )

    output_info = inspect_video_info(tmp_path / "summary_demo.mp4")
    assert result["written_frames"] == 5
    assert output_info["frame_count"] <= 6


def create_toy_video(path: Path, frame_count: int, fps: float) -> None:
    """Create a tiny MP4 with deterministic colored frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (64, 48),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create test video: {path}")
    try:
        for frame_index in range(frame_count):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[:, :, 0] = frame_index % 255
            frame[:, :, 1] = (frame_index * 3) % 255
            frame[:, :, 2] = 120
            writer.write(frame)
    finally:
        writer.release()


def create_static_artifacts(tmp_path: Path) -> dict[str, Path]:
    """Create static image and JSON artifacts needed by make_final_demo."""
    paths = {
        "bev_image": tmp_path / "bev.png",
        "prediction_image": tmp_path / "prediction.png",
        "planning_image": tmp_path / "planning.png",
        "risk_json": tmp_path / "risk.json",
        "planning_metrics_json": tmp_path / "planning_metrics.json",
    }
    for image_path in [
        paths["bev_image"],
        paths["prediction_image"],
        paths["planning_image"],
    ]:
        image = np.full((80, 120, 3), 180, dtype=np.uint8)
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError(f"Could not write test image: {image_path}")
    paths["risk_json"].write_text(
        json.dumps(
            {
                "risk_level": "low",
                "reason": "test",
                "suggested_action": "move_forward",
                "critical_pedestrian_ids": [],
            }
        ),
        encoding="utf-8",
    )
    paths["planning_metrics_json"].write_text(
        json.dumps({"success_flag": True, "path_found": True, "final_action": "follow"}),
        encoding="utf-8",
    )
    return paths

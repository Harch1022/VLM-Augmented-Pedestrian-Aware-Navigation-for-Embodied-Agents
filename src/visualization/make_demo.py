"""Build a compact final demo video from pipeline visualization artifacts."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def extract_video_frame(video_path: Path, output_image: Path, frame_index: int = 0) -> None:
    """Extract one frame from a video for VLM prompt context."""
    video_path = video_path.expanduser()
    output_image = output_image.expanduser()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    try:
        if frame_index > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
    finally:
        capture.release()

    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index} from video: {video_path}")
    output_image.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_image), frame):
        raise RuntimeError(f"Could not write frame image: {output_image}")


def make_final_demo(
    source_video: Path | None,
    detection_video: Path,
    tracking_video: Path,
    bev_video: Path | None,
    bev_image: Path,
    prediction_image: Path,
    planning_image: Path,
    output_video: Path,
    risk_json: Path | None = None,
    planning_metrics_json: Path | None = None,
    max_frames: int | None = None,
    demo_fps: float | None = None,
    demo_mode: str = "full",
) -> dict[str, Any]:
    """Compose detection, tracking, BEV, prediction, planning, and risk panels into a video."""
    if demo_mode not in {"full", "summary"}:
        raise ValueError("demo_mode must be one of: full, summary.")
    detection_video = detection_video.expanduser()
    tracking_video = tracking_video.expanduser()
    output_video = output_video.expanduser()
    if source_video is not None:
        ensure_file(source_video, "source video")
    ensure_file(detection_video, "detection video")
    ensure_file(tracking_video, "tracking video")
    ensure_file(bev_image, "BEV image")
    ensure_file(prediction_image, "prediction image")
    ensure_file(planning_image, "planning image")
    if bev_video is not None and not bev_video.expanduser().is_file():
        bev_video = None

    detection_capture = open_capture(detection_video)
    tracking_capture = open_capture(tracking_video)
    bev_capture = open_capture(bev_video) if bev_video is not None else None
    source_info = inspect_video_info(source_video) if source_video is not None else {}
    detection_info = inspect_video_info(detection_video)
    tracking_info = inspect_video_info(tracking_video)
    bev_info = inspect_video_info(bev_video) if bev_video is not None else {}
    fps = resolve_demo_fps(
        requested_fps=demo_fps,
        source_info=source_info,
        detection_info=detection_info,
        tracking_info=tracking_info,
    )
    expected_frames = resolve_expected_frames(
        demo_mode=demo_mode,
        max_frames=max_frames,
        fps=fps,
        source_info=source_info,
        detection_info=detection_info,
        tracking_info=tracking_info,
        bev_info=bev_info,
    )
    panel_size = (426, 360)
    canvas_size = (panel_size[0] * 3, panel_size[1] * 2)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        canvas_size,
    )
    if not writer.isOpened():
        release_captures(detection_capture, tracking_capture, bev_capture)
        raise RuntimeError(f"Could not create demo video: {output_video}")

    prediction = read_image(prediction_image)
    planning = read_image(planning_image)
    bev_static = read_image(bev_image)
    risk_payload = read_json(risk_json)
    planning_payload = read_json(planning_metrics_json)
    risk_panel = render_risk_panel(risk_payload, planning_payload, panel_size)

    frames_written = 0
    last_detection: Any | None = None
    last_tracking: Any | None = None
    last_bev: Any | None = None
    try:
        while frames_written < expected_frames:
            detection_frame, last_detection, detection_ok = next_frame(
                detection_capture,
                last_detection,
            )
            tracking_frame, last_tracking, tracking_ok = next_frame(
                tracking_capture,
                last_tracking,
            )
            if (
                demo_mode == "summary"
                and not detection_ok
                and not tracking_ok
                and frames_written > 0
            ):
                break
            if detection_frame is None and tracking_frame is None:
                if demo_mode == "full":
                    detection_frame = blank_panel("Detection unavailable", panel_size)
                    tracking_frame = blank_panel("Tracking unavailable", panel_size)
                else:
                    break
            if detection_frame is None:
                detection_frame = blank_panel("Detection unavailable", panel_size)
            if tracking_frame is None:
                tracking_frame = blank_panel("Tracking unavailable", panel_size)

            if bev_capture is not None:
                bev_frame, last_bev, _ = next_frame(bev_capture, last_bev)
                if bev_frame is None:
                    bev_frame = bev_static
            else:
                bev_frame = bev_static

            canvas = np.zeros((canvas_size[1], canvas_size[0], 3), dtype=np.uint8)
            panels = [
                add_title(detection_frame, "YOLO Detection", panel_size),
                add_title(tracking_frame, "Tracking", panel_size),
                add_title(bev_frame, "BEV Mapping", panel_size),
                add_title(prediction, "Trajectory Prediction", panel_size),
                add_title(planning, "Costmap Planning", panel_size),
                risk_panel,
            ]
            for index, panel in enumerate(panels):
                row = index // 3
                col = index % 3
                y0 = row * panel_size[1]
                x0 = col * panel_size[0]
                canvas[y0 : y0 + panel_size[1], x0 : x0 + panel_size[0]] = panel
            writer.write(canvas)
            frames_written += 1
    finally:
        writer.release()
        release_captures(detection_capture, tracking_capture, bev_capture)

    if frames_written == 0:
        raise RuntimeError("No frames were written to the final demo video.")
    if demo_mode == "full" and frames_written < expected_frames:
        raise RuntimeError(
            "Final demo wrote fewer frames than expected: "
            f"expected_frames={expected_frames}, written_frames={frames_written}, "
            "reason=full demo must follow the source video time base."
        )

    output_info = inspect_video_info(output_video)
    return {
        "written_frames": int(frames_written),
        "expected_frames": int(expected_frames),
        "fps_used": float(fps),
        "demo_mode": demo_mode,
        "max_frames": max_frames,
        "source_video": source_info,
        "detection_video": detection_info,
        "tracking_video": tracking_info,
        "bev_video": bev_info,
        "output_video": output_info,
    }


def inspect_video_info(video_path: Path | None) -> dict[str, Any]:
    """Inspect basic video metadata and first/last frame readability."""
    if video_path is None:
        return {
            "path": None,
            "exists": False,
            "fps": 0.0,
            "frame_count": 0,
            "duration_seconds": 0.0,
            "width": 0,
            "height": 0,
            "readable_first_frame": False,
            "readable_last_frame": False,
        }

    video_path = video_path.expanduser()
    if not video_path.is_file():
        return {
            "path": str(video_path),
            "exists": False,
            "fps": 0.0,
            "frame_count": 0,
            "duration_seconds": 0.0,
            "width": 0,
            "height": 0,
            "readable_first_frame": False,
            "readable_last_frame": False,
        }

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return {
            "path": str(video_path),
            "exists": True,
            "fps": 0.0,
            "frame_count": 0,
            "duration_seconds": 0.0,
            "width": 0,
            "height": 0,
            "readable_first_frame": False,
            "readable_last_frame": False,
        }

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        readable_first_frame = bool(capture.read()[0])
        readable_last_frame = False
        if frame_count > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count - 1))
            readable_last_frame = bool(capture.read()[0])
    finally:
        capture.release()

    duration_seconds = frame_count / fps if fps > 0.0 else 0.0
    return {
        "path": str(video_path),
        "exists": True,
        "fps": fps,
        "frame_count": frame_count,
        "duration_seconds": duration_seconds,
        "width": width,
        "height": height,
        "readable_first_frame": readable_first_frame,
        "readable_last_frame": readable_last_frame,
    }


def resolve_demo_fps(
    requested_fps: float | None,
    source_info: dict[str, Any],
    detection_info: dict[str, Any],
    tracking_info: dict[str, Any],
) -> float:
    """Resolve final demo FPS, preferring the source video time base."""
    if requested_fps is not None:
        if requested_fps <= 0.0:
            raise ValueError("--demo-fps must be positive when provided.")
        return float(requested_fps)
    for info in [source_info, detection_info, tracking_info]:
        fps = float(info.get("fps", 0.0) or 0.0)
        if fps > 0.0:
            return fps
    return 15.0


def resolve_expected_frames(
    demo_mode: str,
    max_frames: int | None,
    fps: float,
    source_info: dict[str, Any],
    detection_info: dict[str, Any],
    tracking_info: dict[str, Any],
    bev_info: dict[str, Any],
) -> int:
    """Resolve how many frames the final demo should write."""
    if max_frames is not None and max_frames <= 0:
        raise ValueError("--max-frames must be positive when provided.")

    if demo_mode == "summary":
        summary_frames = int(round(fps * 3.0))
        if max_frames is not None:
            return max_frames
        return max(1, summary_frames)

    candidate_counts = [
        int(source_info.get("frame_count", 0) or 0),
        int(detection_info.get("frame_count", 0) or 0),
        int(tracking_info.get("frame_count", 0) or 0),
        int(bev_info.get("frame_count", 0) or 0),
    ]
    expected_frames = max(candidate_counts)
    if expected_frames <= 0:
        raise RuntimeError(
            "Could not determine expected frame count for full demo: "
            f"source={source_info}, detection={detection_info}, tracking={tracking_info}."
        )
    if max_frames is not None:
        expected_frames = min(expected_frames, max_frames)
    return expected_frames


def open_capture(video_path: Path) -> Any:
    """Open an OpenCV capture and fail clearly if it cannot be read."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    return capture


def next_frame(capture: Any, last_frame: Any | None) -> tuple[Any | None, Any | None, bool]:
    """Read the next frame, returning the last valid frame after EOF."""
    ok, frame = capture.read()
    if ok:
        return frame, frame, True
    return last_frame, last_frame, False


def add_title(image: Any, title: str, panel_size: tuple[int, int]) -> Any:
    """Resize an image into a panel and draw a title band."""
    panel = fit_image(image, panel_size)
    cv2.rectangle(panel, (0, 0), (panel_size[0], 30), color=(0, 0, 0), thickness=-1)
    cv2.putText(
        panel,
        title,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def fit_image(image: Any, panel_size: tuple[int, int]) -> Any:
    """Resize image with aspect-ratio padding to a fixed panel size."""
    width, height = panel_size
    if image is None:
        return blank_panel("Missing image", panel_size)
    image_height, image_width = image.shape[:2]
    if image_height <= 0 or image_width <= 0:
        return blank_panel("Invalid image", panel_size)

    scale = min(width / image_width, height / image_height)
    resized_width = max(1, int(round(image_width * scale)))
    resized_height = max(1, int(round(image_height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    y0 = (height - resized_height) // 2
    x0 = (width - resized_width) // 2
    panel[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized
    return panel


def render_risk_panel(
    risk_payload: dict[str, Any],
    planning_payload: dict[str, Any],
    panel_size: tuple[int, int],
) -> Any:
    """Render a text panel with risk and planning status."""
    panel = blank_panel("", panel_size)
    cv2.rectangle(panel, (0, 0), (panel_size[0], 30), color=(0, 0, 0), thickness=-1)
    cv2.putText(
        panel,
        "Risk And Action",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    lines = [
        f"risk_level: {risk_payload.get('risk_level', 'unknown')}",
        f"suggested_action: {risk_payload.get('suggested_action', 'unknown')}",
        f"final_action: {planning_payload.get('final_action', 'unknown')}",
        f"planner_message: {planning_payload.get('planner_message', 'unknown')}",
        f"success_flag: {planning_payload.get('success_flag', 'unknown')}",
        f"path_found: {planning_payload.get('path_found', 'unknown')}",
        "reason:",
    ]
    reason = str(risk_payload.get("reason", "No risk decision available."))
    lines.extend(textwrap.wrap(reason, width=42))
    y = 58
    for line in lines:
        cv2.putText(
            panel,
            line,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        y += 24
        if y > panel_size[1] - 12:
            break
    return panel


def read_image(image_path: Path) -> Any:
    """Read an image file as BGR."""
    image_path = image_path.expanduser()
    ensure_file(image_path, "image")
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    return image


def read_json(json_path: Path | None) -> dict[str, Any]:
    """Read JSON if available, otherwise return an empty dict."""
    if json_path is None:
        return {}
    json_path = json_path.expanduser()
    if not json_path.is_file():
        return {}
    return json.loads(json_path.read_text(encoding="utf-8"))


def blank_panel(message: str, panel_size: tuple[int, int]) -> Any:
    """Create a black panel with an optional centered message."""
    width, height = panel_size
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    if message:
        cv2.putText(
            panel,
            message,
            (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    return panel


def ensure_file(path: Path, label: str) -> None:
    """Raise a clear error if a required file does not exist."""
    path = path.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} does not exist: {path}")


def release_captures(*captures: Any | None) -> None:
    """Release OpenCV captures."""
    for capture in captures:
        if capture is not None:
            capture.release()

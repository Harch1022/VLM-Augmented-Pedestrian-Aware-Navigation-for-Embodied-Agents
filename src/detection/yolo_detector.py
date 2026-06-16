"""YOLO-based pedestrian detection for video inputs.

This module loads a lightweight Ultralytics YOLO model, keeps only the COCO
`person` class, and exports frame-level detections for later tracking and BEV
mapping stages.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

LOGGER = logging.getLogger(__name__)

PERSON_CLASS_ID = 0
PERSON_CLASS_NAME = "person"
DETECTION_CSV_COLUMNS = [
    "frame_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "confidence",
    "class_id",
    "class_name",
]


@dataclass(frozen=True)
class Detection:
    """Single pedestrian detection in image coordinates."""

    frame_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = PERSON_CLASS_ID
    class_name: str = PERSON_CLASS_NAME

    def to_csv_row(self) -> dict[str, int | float | str]:
        """Return a CSV-serializable representation of the detection."""
        return {
            "frame_id": self.frame_id,
            "x1": round(self.x1, 3),
            "y1": round(self.y1, 3),
            "x2": round(self.x2, 3),
            "y2": round(self.y2, 3),
            "confidence": round(self.confidence, 6),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


def resolve_device(requested_device: str | None = "auto") -> str:
    """Resolve the PyTorch device while avoiding CUDA-only paths."""
    normalized = (requested_device or "auto").lower()
    if normalized == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        return device
    if normalized == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        LOGGER.warning("MPS is not available on this machine; falling back to CPU.")
        return "cpu"
    if normalized == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device '{requested_device}'. Use one of: auto, mps, cpu.")


def write_detections_csv(detections: list[Detection], output_csv: Path) -> None:
    """Write detections to a CSV file with a stable schema."""
    output_csv = output_csv.expanduser()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=DETECTION_CSV_COLUMNS)
        writer.writeheader()
        for detection in detections:
            writer.writerow(detection.to_csv_row())


class YOLOPedestrianDetector:
    """Video pedestrian detector backed by an Ultralytics YOLO model."""

    def __init__(
        self,
        model: str | Path = "yolov8n.pt",
        device: str | None = "auto",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        image_size: int = 640,
        person_class_id: int = PERSON_CLASS_ID,
        fallback_to_cpu: bool = True,
    ) -> None:
        self.model_path = str(model)
        self.device = resolve_device(device)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.person_class_id = person_class_id
        self.fallback_to_cpu = fallback_to_cpu
        self.model = self._load_model()

    def _load_model(self) -> Any:
        """Load the Ultralytics YOLO model lazily so tests can avoid downloads."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is required for Stage 2 detection. "
                "Install dependencies with: python -m pip install -r requirements.txt"
            ) from exc

        LOGGER.info("Loading YOLO model '%s' on device '%s'.", self.model_path, self.device)
        return YOLO(self.model_path)

    def detect_video(self, video_path: Path) -> list[Detection]:
        """Run person detection on a video and return all frame-level detections."""
        import cv2

        video_path = video_path.expanduser()
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video does not exist: {video_path}")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open input video: {video_path}")

        detections: list[Detection] = []
        frame_id = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                detections.extend(self._detect_frame(frame=frame, frame_id=frame_id))
                if frame_id > 0 and frame_id % 100 == 0:
                    LOGGER.info("Processed %s frames.", frame_id)
                frame_id += 1
        finally:
            capture.release()

        LOGGER.info(
            "Detected %s pedestrian boxes across %s frames from %s.",
            len(detections),
            frame_id,
            video_path,
        )
        return detections

    def _detect_frame(self, frame: Any, frame_id: int) -> list[Detection]:
        """Run YOLO on one frame and convert person boxes into Detection records."""
        try:
            result = self.model.predict(
                source=frame,
                device=self.device,
                classes=[self.person_class_id],
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                imgsz=self.image_size,
                verbose=False,
            )[0]
        except (RuntimeError, NotImplementedError) as exc:
            if self.device == "mps" and self.fallback_to_cpu:
                LOGGER.warning("MPS inference failed; retrying on CPU. Error: %s", exc)
                self.device = "cpu"
                return self._detect_frame(frame=frame, frame_id=frame_id)
            raise

        if result.boxes is None:
            return []

        names = getattr(self.model, "names", {})
        xyxy_values = result.boxes.xyxy.detach().cpu().tolist()
        confidence_values = result.boxes.conf.detach().cpu().tolist()
        class_values = result.boxes.cls.detach().cpu().tolist()

        detections: list[Detection] = []
        for xyxy, confidence, class_id_value in zip(
            xyxy_values,
            confidence_values,
            class_values,
            strict=False,
        ):
            class_id = int(class_id_value)
            if class_id != self.person_class_id:
                continue

            class_name = self._class_name(names=names, class_id=class_id)
            detections.append(
                Detection(
                    frame_id=frame_id,
                    x1=float(xyxy[0]),
                    y1=float(xyxy[1]),
                    x2=float(xyxy[2]),
                    y2=float(xyxy[3]),
                    confidence=float(confidence),
                    class_id=class_id,
                    class_name=class_name,
                )
            )

        return detections

    @staticmethod
    def _class_name(names: Any, class_id: int) -> str:
        """Resolve a class name from Ultralytics metadata."""
        if isinstance(names, dict):
            return str(names.get(class_id, PERSON_CLASS_NAME))
        if isinstance(names, list) and 0 <= class_id < len(names):
            return str(names[class_id])
        return PERSON_CLASS_NAME

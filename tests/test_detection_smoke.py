"""Smoke tests for Stage 2 detection utilities."""

import csv
from pathlib import Path

from detection import yolo_detector
from detection.yolo_detector import Detection, resolve_device, write_detections_csv


def test_resolve_device_falls_back_to_cpu_when_mps_unavailable(monkeypatch) -> None:
    """MPS requests should fall back to CPU when MPS is unavailable."""
    monkeypatch.setattr(yolo_detector.torch.backends.mps, "is_available", lambda: False)

    assert resolve_device("auto") == "cpu"
    assert resolve_device("mps") == "cpu"


def test_write_detections_csv_uses_expected_schema(tmp_path: Path) -> None:
    """Detection CSV output should contain the stable Stage 2 schema."""
    output_csv = tmp_path / "detections.csv"
    detections = [
        Detection(
            frame_id=3,
            x1=10.12345,
            y1=20.23456,
            x2=30.34567,
            y2=40.45678,
            confidence=0.9876543,
        )
    ]

    write_detections_csv(detections=detections, output_csv=output_csv)

    with output_csv.open("r", newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert rows == [
        {
            "frame_id": "3",
            "x1": "10.123",
            "y1": "20.235",
            "x2": "30.346",
            "y2": "40.457",
            "confidence": "0.987654",
            "class_id": "0",
            "class_name": "person",
        }
    ]

"""Trajectory buffering and export utilities for tracked pedestrians."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from tracking.simple_tracker import Track

TRAJECTORY_COLUMNS = [
    "frame_id",
    "track_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "confidence",
]


@dataclass(frozen=True)
class TrajectoryRecord:
    """One tracked pedestrian observation with image-space center point."""

    frame_id: int
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    confidence: float

    @classmethod
    def from_track(cls, track: Track) -> TrajectoryRecord:
        """Create a trajectory record from a tracked bounding box."""
        return cls(
            frame_id=track.frame_id,
            track_id=track.track_id,
            x1=track.x1,
            y1=track.y1,
            x2=track.x2,
            y2=track.y2,
            cx=(track.x1 + track.x2) / 2.0,
            cy=(track.y1 + track.y2) / 2.0,
            confidence=track.confidence,
        )

    def to_csv_row(self) -> dict[str, int | float]:
        """Return a CSV-serializable trajectory record."""
        return {
            "frame_id": self.frame_id,
            "track_id": self.track_id,
            "x1": round(self.x1, 3),
            "y1": round(self.y1, 3),
            "x2": round(self.x2, 3),
            "y2": round(self.y2, 3),
            "cx": round(self.cx, 3),
            "cy": round(self.cy, 3),
            "confidence": round(self.confidence, 6),
        }


class TrajectoryBuffer:
    """Cache tracked center-point histories and export them to disk."""

    def __init__(self) -> None:
        self._records: list[TrajectoryRecord] = []
        self._by_track_id: dict[int, list[TrajectoryRecord]] = defaultdict(list)

    @property
    def records(self) -> list[TrajectoryRecord]:
        """Return all trajectory records in insertion order."""
        return list(self._records)

    def add_tracks(self, tracks: list[Track]) -> None:
        """Add all emitted tracks from one frame."""
        for track in tracks:
            record = TrajectoryRecord.from_track(track)
            self._records.append(record)
            self._by_track_id[record.track_id].append(record)

    def export_csv(self, output_csv: Path) -> None:
        """Write all trajectory records to CSV."""
        output_csv = output_csv.expanduser()
        output_csv.parent.mkdir(parents=True, exist_ok=True)

        with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=TRAJECTORY_COLUMNS)
            writer.writeheader()
            for record in self._records:
                writer.writerow(record.to_csv_row())

    def export_json(self, output_json: Path) -> None:
        """Write trajectories grouped by track ID to JSON."""
        output_json = output_json.expanduser()
        output_json.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            str(track_id): [asdict(record) for record in records]
            for track_id, records in sorted(self._by_track_id.items())
        }
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

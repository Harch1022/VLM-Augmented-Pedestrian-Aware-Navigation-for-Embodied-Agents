"""Constant Velocity baseline for BEV pedestrian trajectory prediction."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prediction.dataset import TrajectorySample

PREDICTION_COLUMNS = [
    "sample_id",
    "track_id",
    "timestep",
    "frame_id",
    "pred_x",
    "pred_y",
    "gt_x",
    "gt_y",
]


@dataclass(frozen=True)
class PredictionRecord:
    """One predicted future point with its aligned ground-truth point."""

    sample_id: int
    track_id: int
    timestep: int
    frame_id: int
    pred_x: float
    pred_y: float
    gt_x: float
    gt_y: float

    def to_csv_row(self) -> dict[str, int | float]:
        """Return a CSV-serializable prediction row."""
        return {
            "sample_id": self.sample_id,
            "track_id": self.track_id,
            "timestep": self.timestep,
            "frame_id": self.frame_id,
            "pred_x": round(self.pred_x, 6),
            "pred_y": round(self.pred_y, 6),
            "gt_x": round(self.gt_x, 6),
            "gt_y": round(self.gt_y, 6),
        }


class ConstantVelocityPredictor:
    """Predict future BEV positions by extrapolating recent average velocity."""

    def __init__(self, pred_len: int = 12, velocity_window: int = 3) -> None:
        if pred_len < 1:
            raise ValueError("pred_len must be at least 1.")
        if velocity_window < 1:
            raise ValueError("velocity_window must be at least 1.")
        self.pred_len = pred_len
        self.velocity_window = velocity_window

    def predict(self, observed: np.ndarray) -> np.ndarray:
        """Predict future positions from an observed trajectory array."""
        observed = np.asarray(observed, dtype=np.float64)
        if observed.ndim != 2 or observed.shape[1] != 2:
            raise ValueError("observed must have shape Nx2.")
        if observed.shape[0] < 2:
            raise ValueError("observed must contain at least two points.")

        velocity = self._estimate_velocity(observed)
        steps = np.arange(1, self.pred_len + 1, dtype=np.float64).reshape(-1, 1)
        return observed[-1] + steps * velocity

    def predict_samples(self, samples: list[TrajectorySample]) -> list[np.ndarray]:
        """Predict future positions for every sample."""
        return [self.predict(sample.observed) for sample in samples]

    def _estimate_velocity(self, observed: np.ndarray) -> np.ndarray:
        """Estimate average per-frame velocity from recent observed points."""
        points_needed = min(self.velocity_window + 1, observed.shape[0])
        recent = observed[-points_needed:]
        deltas = np.diff(recent, axis=0)
        return np.mean(deltas, axis=0)


def prediction_records_from_arrays(
    samples: list[TrajectorySample],
    predictions: list[np.ndarray],
) -> list[PredictionRecord]:
    """Convert sample/prediction arrays into flat CSV rows."""
    if len(samples) != len(predictions):
        raise ValueError("samples and predictions must have the same length.")

    records: list[PredictionRecord] = []
    for sample, prediction in zip(samples, predictions, strict=True):
        if prediction.shape != sample.future.shape:
            raise ValueError("Prediction and future arrays must have matching shapes.")

        for timestep, (pred_point, gt_point) in enumerate(
            zip(prediction, sample.future, strict=True),
            start=1,
        ):
            records.append(
                PredictionRecord(
                    sample_id=sample.sample_id,
                    track_id=sample.track_id,
                    timestep=timestep,
                    frame_id=sample.future_frames[timestep - 1],
                    pred_x=float(pred_point[0]),
                    pred_y=float(pred_point[1]),
                    gt_x=float(gt_point[0]),
                    gt_y=float(gt_point[1]),
                )
            )

    return records


def write_predictions_csv(records: list[PredictionRecord], output_csv: Path) -> None:
    """Write prediction records to CSV."""
    output_csv = output_csv.expanduser()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_csv_row())

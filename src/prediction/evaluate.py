"""Evaluation metrics for trajectory prediction baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def displacement_errors(prediction: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    """Return per-timestep Euclidean displacement errors."""
    prediction = np.asarray(prediction, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    if prediction.shape != ground_truth.shape:
        raise ValueError("prediction and ground_truth must have the same shape.")
    if prediction.ndim != 2 or prediction.shape[1] != 2:
        raise ValueError("prediction and ground_truth must have shape Nx2.")
    return np.linalg.norm(prediction - ground_truth, axis=1)


def average_displacement_error(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    """Compute ADE for one trajectory sample."""
    return float(np.mean(displacement_errors(prediction, ground_truth)))


def final_displacement_error(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    """Compute FDE for one trajectory sample."""
    return float(displacement_errors(prediction, ground_truth)[-1])


def evaluate_predictions(
    predictions: list[np.ndarray],
    ground_truths: list[np.ndarray],
) -> dict[str, float | int]:
    """Compute aggregate ADE/FDE over all prediction samples."""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have the same length.")
    if not predictions:
        return {"num_samples": 0, "ade": 0.0, "fde": 0.0}

    ade_values = [
        average_displacement_error(prediction, ground_truth)
        for prediction, ground_truth in zip(predictions, ground_truths, strict=True)
    ]
    fde_values = [
        final_displacement_error(prediction, ground_truth)
        for prediction, ground_truth in zip(predictions, ground_truths, strict=True)
    ]
    return {
        "num_samples": len(predictions),
        "ade": float(np.mean(ade_values)),
        "fde": float(np.mean(fde_values)),
    }


def write_metrics_json(metrics: dict[str, Any], output_json: Path) -> None:
    """Write metrics to JSON."""
    output_json = output_json.expanduser()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

"""Dataset utilities for BEV pedestrian trajectory prediction.

This module turns Stage 4 BEV trajectory CSV files into fixed-length sliding
window samples for short-horizon prediction.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

REQUIRED_BEV_COLUMNS = ["frame_id", "track_id", "world_x", "world_y", "confidence"]


@dataclass(frozen=True)
class TrajectoryPoint:
    """One BEV/world-space pedestrian observation."""

    frame_id: int
    track_id: int
    world_x: float
    world_y: float
    confidence: float


@dataclass(frozen=True)
class TrajectorySample:
    """One fixed-length observed/future trajectory window."""

    sample_id: int
    track_id: int
    observed_frames: list[int]
    future_frames: list[int]
    observed: np.ndarray
    future: np.ndarray


class TrajectoryWindowDataset(Dataset):
    """Torch dataset for fixed-length observed/future trajectory windows."""

    def __init__(self, samples: Sequence[TrajectorySample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        """Return number of trajectory samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return observed and future tensors with shapes [obs_len, 2] and [pred_len, 2]."""
        sample = self.samples[index]
        observed = torch.as_tensor(sample.observed, dtype=torch.float32)
        future = torch.as_tensor(sample.future, dtype=torch.float32)
        return observed, future


def load_bev_points(input_csv: Path) -> list[TrajectoryPoint]:
    """Load BEV trajectory points from CSV, ignoring unrelated extra columns."""
    input_csv = input_csv.expanduser()
    if not input_csv.is_file():
        raise FileNotFoundError(f"BEV trajectory CSV does not exist: {input_csv}")

    points: list[TrajectoryPoint] = []
    with input_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = set(REQUIRED_BEV_COLUMNS) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"BEV CSV is missing columns: {sorted(missing_columns)}")

        for row in reader:
            points.append(
                TrajectoryPoint(
                    frame_id=int(row["frame_id"]),
                    track_id=int(row["track_id"]),
                    world_x=float(row["world_x"]),
                    world_y=float(row["world_y"]),
                    confidence=float(row["confidence"]),
                )
            )

    return points


def build_sliding_window_samples(
    points: list[TrajectoryPoint],
    obs_len: int = 8,
    pred_len: int = 12,
    require_consecutive_frames: bool = True,
) -> list[TrajectorySample]:
    """Build fixed-length prediction samples per track ID."""
    if obs_len < 2:
        raise ValueError("obs_len must be at least 2 for velocity estimation.")
    if pred_len < 1:
        raise ValueError("pred_len must be at least 1.")

    points_by_track: dict[int, list[TrajectoryPoint]] = defaultdict(list)
    for point in points:
        points_by_track[point.track_id].append(point)

    samples: list[TrajectorySample] = []
    sample_id = 0
    window_len = obs_len + pred_len
    for track_id, track_points in sorted(points_by_track.items()):
        sorted_points = sorted(track_points, key=lambda point: point.frame_id)
        if len(sorted_points) < window_len:
            continue

        for start_index in range(0, len(sorted_points) - window_len + 1):
            window = sorted_points[start_index : start_index + window_len]
            frames = [point.frame_id for point in window]
            if require_consecutive_frames and not _frames_are_consecutive(frames):
                continue

            observed_points = window[:obs_len]
            future_points = window[obs_len:]
            samples.append(
                TrajectorySample(
                    sample_id=sample_id,
                    track_id=track_id,
                    observed_frames=[point.frame_id for point in observed_points],
                    future_frames=[point.frame_id for point in future_points],
                    observed=_points_to_array(observed_points),
                    future=_points_to_array(future_points),
                )
            )
            sample_id += 1

    return samples


def load_prediction_samples(
    input_csv: Path,
    obs_len: int = 8,
    pred_len: int = 12,
    require_consecutive_frames: bool = True,
) -> list[TrajectorySample]:
    """Load BEV points and construct prediction samples in one call."""
    points = load_bev_points(input_csv)
    return build_sliding_window_samples(
        points=points,
        obs_len=obs_len,
        pred_len=pred_len,
        require_consecutive_frames=require_consecutive_frames,
    )


def split_samples(
    samples: list[TrajectorySample],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[TrajectorySample], list[TrajectorySample]]:
    """Split samples into deterministic train/validation partitions."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1).")
    if not samples:
        return [], []

    rng = np.random.default_rng(seed)
    indices = np.arange(len(samples))
    rng.shuffle(indices)
    val_size = int(round(len(samples) * val_ratio))
    if len(samples) > 1 and val_ratio > 0.0:
        val_size = max(1, val_size)
    val_indices = set(indices[:val_size].tolist())

    train_samples = [sample for index, sample in enumerate(samples) if index not in val_indices]
    val_samples = [sample for index, sample in enumerate(samples) if index in val_indices]
    return train_samples, val_samples


def split_samples_by_track_id(
    samples: list[TrajectorySample],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[TrajectorySample], list[TrajectorySample], dict[str, Any]]:
    """Split samples so each track ID appears in only train or validation."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1).")
    if not samples:
        split_info = _make_split_info([], [], 0, 0, "track_id", seed, val_ratio)
        return [], [], split_info

    track_ids = sorted({sample.track_id for sample in samples})
    rng = np.random.default_rng(seed)
    shuffled_track_ids = np.asarray(track_ids, dtype=np.int64)
    rng.shuffle(shuffled_track_ids)

    val_track_count = int(round(len(track_ids) * val_ratio))
    if len(track_ids) > 1 and val_ratio > 0.0:
        val_track_count = max(1, val_track_count)
    val_track_ids = set(int(track_id) for track_id in shuffled_track_ids[:val_track_count])
    train_track_ids = set(track_ids) - val_track_ids

    train_samples = [sample for sample in samples if sample.track_id in train_track_ids]
    val_samples = [sample for sample in samples if sample.track_id in val_track_ids]
    split_info = _make_split_info(
        train_track_ids=sorted(train_track_ids),
        val_track_ids=sorted(val_track_ids),
        num_train_samples=len(train_samples),
        num_val_samples=len(val_samples),
        split_mode="track_id",
        seed=seed,
        val_ratio=val_ratio,
        train_sample_ids=[sample.sample_id for sample in train_samples],
        val_sample_ids=[sample.sample_id for sample in val_samples],
    )
    return train_samples, val_samples, split_info


def split_samples_with_info(
    samples: list[TrajectorySample],
    val_ratio: float = 0.2,
    seed: int = 42,
    split_mode: str = "track_id",
) -> tuple[list[TrajectorySample], list[TrajectorySample], dict[str, Any]]:
    """Split samples with metadata for reproducible evaluation."""
    if split_mode == "track_id":
        return split_samples_by_track_id(samples=samples, val_ratio=val_ratio, seed=seed)
    if split_mode == "random":
        train_samples, val_samples = split_samples(samples=samples, val_ratio=val_ratio, seed=seed)
        split_info = _make_split_info(
            train_track_ids=sorted({sample.track_id for sample in train_samples}),
            val_track_ids=sorted({sample.track_id for sample in val_samples}),
            num_train_samples=len(train_samples),
            num_val_samples=len(val_samples),
            split_mode="random",
            seed=seed,
            val_ratio=val_ratio,
            train_sample_ids=[sample.sample_id for sample in train_samples],
            val_sample_ids=[sample.sample_id for sample in val_samples],
        )
        return train_samples, val_samples, split_info
    raise ValueError("split_mode must be one of: track_id, random.")


def select_samples_for_split(
    samples: list[TrajectorySample],
    eval_split: str,
    split_info: dict[str, Any] | None = None,
) -> list[TrajectorySample]:
    """Select all, train, or validation samples using split metadata."""
    if eval_split == "all":
        return samples
    if eval_split not in {"train", "val"}:
        raise ValueError("eval_split must be one of: all, train, val.")
    if split_info is None:
        raise ValueError("split_info is required for train or val evaluation splits.")

    sample_key = "train_sample_ids" if eval_split == "train" else "val_sample_ids"
    if sample_key in split_info:
        sample_ids = set(int(sample_id) for sample_id in split_info.get(sample_key, []))
        return [sample for sample in samples if sample.sample_id in sample_ids]

    track_key = "train_track_ids" if eval_split == "train" else "val_track_ids"
    track_ids = set(int(track_id) for track_id in split_info.get(track_key, []))
    return [sample for sample in samples if sample.track_id in track_ids]


def _points_to_array(points: list[TrajectoryPoint]) -> np.ndarray:
    """Convert trajectory points into an Nx2 float array."""
    return np.asarray([[point.world_x, point.world_y] for point in points], dtype=np.float64)


def _frames_are_consecutive(frames: list[int]) -> bool:
    """Return true when frame IDs increase by one at every step."""
    if not frames:
        return True
    expected = list(range(frames[0], frames[0] + len(frames)))
    return frames == expected


def _make_split_info(
    train_track_ids: Sequence[int],
    val_track_ids: Sequence[int],
    num_train_samples: int,
    num_val_samples: int,
    split_mode: str,
    seed: int,
    val_ratio: float,
    train_sample_ids: Sequence[int] | None = None,
    val_sample_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Create serializable split metadata."""
    split_info = {
        "train_track_ids": [int(track_id) for track_id in train_track_ids],
        "val_track_ids": [int(track_id) for track_id in val_track_ids],
        "num_train_samples": int(num_train_samples),
        "num_val_samples": int(num_val_samples),
        "split_mode": split_mode,
        "seed": seed,
        "val_ratio": val_ratio,
    }
    if train_sample_ids is not None:
        split_info["train_sample_ids"] = [int(sample_id) for sample_id in train_sample_ids]
    if val_sample_ids is not None:
        split_info["val_sample_ids"] = [int(sample_id) for sample_id in val_sample_ids]
    return split_info

"""Tests for trajectory prediction train/validation split behavior."""

import importlib.util
from pathlib import Path

from prediction.dataset import (
    TrajectoryPoint,
    build_sliding_window_samples,
    select_samples_for_split,
    split_samples,
    split_samples_by_track_id,
)


def make_track_points(track_id: int, num_frames: int = 24) -> list[TrajectoryPoint]:
    """Create a synthetic BEV track long enough for sliding windows."""
    return [
        TrajectoryPoint(
            frame_id=frame_id,
            track_id=track_id,
            world_x=float(frame_id + track_id),
            world_y=float(frame_id - track_id),
            confidence=1.0,
        )
        for frame_id in range(num_frames)
    ]


def make_samples():
    """Create multi-track toy samples."""
    points = []
    for track_id in range(1, 7):
        points.extend(make_track_points(track_id))
    return build_sliding_window_samples(points=points, obs_len=8, pred_len=12)


def test_track_id_split_has_no_train_val_track_overlap() -> None:
    """Track-ID split should keep each track entirely in train or validation."""
    samples = make_samples()

    train_samples, val_samples, split_info = split_samples_by_track_id(
        samples,
        val_ratio=0.33,
        seed=42,
    )

    train_track_ids = {sample.track_id for sample in train_samples}
    val_track_ids = {sample.track_id for sample in val_samples}
    assert train_track_ids.isdisjoint(val_track_ids)
    assert split_info["split_mode"] == "track_id"
    assert split_info["num_train_samples"] == len(train_samples)
    assert split_info["num_val_samples"] == len(val_samples)


def test_random_split_still_returns_train_and_val_samples() -> None:
    """The original random sliding-window split should remain available."""
    samples = make_samples()

    train_samples, val_samples = split_samples(samples, val_ratio=0.25, seed=7)

    assert train_samples
    assert val_samples
    assert len(train_samples) + len(val_samples) == len(samples)


def test_evaluate_val_split_uses_checkpoint_val_track_ids() -> None:
    """Evaluation split resolution should prefer checkpoint split metadata."""
    samples = make_samples()
    checkpoint_split_info = {
        "train_track_ids": [1, 2, 3, 4],
        "val_track_ids": [5, 6],
        "num_train_samples": 1,
        "num_val_samples": 1,
        "split_mode": "track_id",
        "seed": 123,
        "val_ratio": 0.5,
    }
    evaluate_predictor = load_evaluate_predictor_module()

    split_info = evaluate_predictor.resolve_split_info(
        samples=samples,
        checkpoint_payload={"split_info": checkpoint_split_info},
        split_mode="random",
        seed=999,
        val_ratio=0.1,
        eval_split="val",
    )
    val_samples = select_samples_for_split(samples, eval_split="val", split_info=split_info)

    assert split_info is checkpoint_split_info
    assert {sample.track_id for sample in val_samples} == {5, 6}


def load_evaluate_predictor_module():
    """Load the evaluate script as a module for split resolver tests."""
    script_path = Path("scripts/evaluate_predictor.py").resolve()
    spec = importlib.util.spec_from_file_location("evaluate_predictor_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script module: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

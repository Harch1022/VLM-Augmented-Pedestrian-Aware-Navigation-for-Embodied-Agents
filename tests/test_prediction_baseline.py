"""Tests for Stage 5 trajectory prediction baseline and metrics."""

import numpy as np

from prediction.baseline_constant_velocity import ConstantVelocityPredictor
from prediction.dataset import TrajectoryPoint, build_sliding_window_samples
from prediction.evaluate import average_displacement_error, final_displacement_error


def test_constant_velocity_predicts_linear_motion() -> None:
    """Constant Velocity should recover a perfect straight-line trajectory."""
    points = [
        TrajectoryPoint(
            frame_id=frame_id,
            track_id=1,
            world_x=float(frame_id),
            world_y=float(frame_id * 2),
            confidence=1.0,
        )
        for frame_id in range(20)
    ]
    samples = build_sliding_window_samples(points=points, obs_len=8, pred_len=12)
    predictor = ConstantVelocityPredictor(pred_len=12, velocity_window=3)

    prediction = predictor.predict(samples[0].observed)

    assert np.allclose(prediction, samples[0].future, atol=1e-9)


def test_ade_and_fde_are_computed_from_euclidean_errors() -> None:
    """ADE/FDE should match explicit Euclidean displacement calculations."""
    prediction = np.asarray([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    ground_truth = np.asarray([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    assert average_displacement_error(prediction, ground_truth) == 5.0
    assert final_displacement_error(prediction, ground_truth) == 10.0

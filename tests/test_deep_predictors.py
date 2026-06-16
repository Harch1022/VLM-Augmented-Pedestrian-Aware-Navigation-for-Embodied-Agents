"""Smoke tests for Stage 6 deep trajectory predictors."""

import torch

from prediction.dataset import TrajectoryPoint, build_sliding_window_samples
from prediction.model_cnn import CNNPredictor
from prediction.model_transformer import TransformerPredictor
from prediction.train import TrainConfig, train_predictor


def make_linear_points(num_frames: int = 32) -> list[TrajectoryPoint]:
    """Create one toy straight-line BEV track."""
    return [
        TrajectoryPoint(
            frame_id=frame_id,
            track_id=1,
            world_x=float(frame_id) * 0.5,
            world_y=float(frame_id) * -0.25,
            confidence=1.0,
        )
        for frame_id in range(num_frames)
    ]


def test_deep_predictor_output_shapes() -> None:
    """CNN and Transformer models should preserve the required output shape."""
    observed = torch.randn(4, 8, 2)

    cnn_output = CNNPredictor(obs_len=8, pred_len=12)(observed)
    transformer_output = TransformerPredictor(obs_len=8, pred_len=12)(observed)

    assert cnn_output.shape == (4, 12, 2)
    assert transformer_output.shape == (4, 12, 2)


def test_cnn_overfit_sanity_check_loss_decreases() -> None:
    """A tiny CNN run should reduce loss on a toy linear trajectory."""
    samples = build_sliding_window_samples(
        points=make_linear_points(),
        obs_len=8,
        pred_len=12,
    )
    config = TrainConfig(
        model_name="cnn",
        obs_len=8,
        pred_len=12,
        epochs=3,
        batch_size=8,
        learning_rate=0.01,
        val_ratio=0.0,
        seed=7,
        device="cpu",
    )

    result = train_predictor(samples=samples, config=config)

    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
    assert result.metrics["best_epoch"] >= 1
    assert result.metrics["best_val_loss"] <= result.metrics["final_val_loss"]
    assert result.metrics["final_epoch"] == len(result.history)


def test_early_stopping_stops_after_patience_without_improvement() -> None:
    """Patience should stop training early when validation loss does not improve."""
    samples = build_sliding_window_samples(
        points=make_linear_points(),
        obs_len=8,
        pred_len=12,
    )
    config = TrainConfig(
        model_name="cnn",
        obs_len=8,
        pred_len=12,
        epochs=10,
        batch_size=8,
        learning_rate=0.0,
        val_ratio=0.5,
        seed=7,
        device="cpu",
        patience=1,
    )

    result = train_predictor(samples=samples, config=config)

    assert len(result.history) < 10
    assert result.metrics["final_epoch"] == len(result.history)

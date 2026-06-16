"""Training utilities for Stage 6 deep trajectory predictors.

The training path is intentionally small and Mac-friendly. It uses MPS when
available, falls back to CPU, saves checkpoints, and evaluates ADE/FDE from
actual model outputs.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from prediction.dataset import TrajectorySample, TrajectoryWindowDataset, split_samples_with_info
from prediction.evaluate import evaluate_predictions
from prediction.model_cnn import CNNPredictor
from prediction.model_transformer import TransformerPredictor

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrajectoryNormalizer:
    """Mean/std normalizer for BEV coordinates."""

    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, samples: list[TrajectorySample]) -> TrajectoryNormalizer:
        """Fit normalization statistics from train samples."""
        if not samples:
            raise ValueError("Cannot fit normalizer without samples.")

        arrays = []
        for sample in samples:
            arrays.append(sample.observed)
            arrays.append(sample.future)
        stacked = np.concatenate(arrays, axis=0)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(float).tolist(), std=std.astype(float).tolist())

    def normalize_array(self, array: np.ndarray) -> np.ndarray:
        """Normalize an array with final coordinate dimension 2."""
        return (array - np.asarray(self.mean)) / np.asarray(self.std)

    def denormalize_array(self, array: np.ndarray) -> np.ndarray:
        """Invert normalization for an array with final coordinate dimension 2."""
        return array * np.asarray(self.std) + np.asarray(self.mean)


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for predictor training."""

    model_name: str
    obs_len: int = 8
    pred_len: int = 12
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    val_ratio: float = 0.2
    seed: int = 42
    device: str = "auto"
    split_mode: str = "track_id"
    patience: int = 0


@dataclass(frozen=True)
class TrainResult:
    """Outputs from a completed training run."""

    model: nn.Module
    normalizer: TrajectoryNormalizer
    train_samples: list[TrajectorySample]
    val_samples: list[TrajectorySample]
    split_info: dict[str, Any]
    history: list[dict[str, float | int]]
    metrics: dict[str, float | int | str]
    best_state_dict: dict[str, torch.Tensor]
    last_state_dict: dict[str, torch.Tensor]


def resolve_torch_device(requested_device: str = "auto") -> torch.device:
    """Resolve a PyTorch device without using CUDA."""
    normalized = requested_device.lower()
    if normalized == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        return torch.device(device)
    if normalized == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        LOGGER.warning("MPS is not available; falling back to CPU.")
        return torch.device("cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError("device must be one of: auto, mps, cpu.")


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible small runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_model(
    model_name: str,
    obs_len: int,
    pred_len: int,
    model_config: dict[str, Any] | None = None,
) -> nn.Module:
    """Create a supported trajectory predictor model."""
    model_config = dict(model_config or {})
    model_config.setdefault("obs_len", obs_len)
    model_config.setdefault("pred_len", pred_len)
    if model_name == "cnn":
        return CNNPredictor(**model_config)
    if model_name == "transformer":
        return TransformerPredictor(**model_config)
    raise ValueError("model_name must be one of: cnn, transformer.")


def train_predictor(
    samples: list[TrajectorySample],
    config: TrainConfig,
    log_jsonl: Path | None = None,
) -> TrainResult:
    """Train a CNN or Transformer trajectory predictor."""
    if not samples:
        raise ValueError("No samples available for training.")

    set_seed(config.seed)
    device = resolve_torch_device(config.device)
    train_samples, val_samples, split_info = split_samples_with_info(
        samples=samples,
        val_ratio=config.val_ratio,
        seed=config.seed,
        split_mode=config.split_mode,
    )
    if not train_samples:
        train_samples = val_samples
        val_samples = []
    normalizer = TrajectoryNormalizer.fit(train_samples)
    normalized_train = normalize_samples(train_samples, normalizer)
    normalized_val = normalize_samples(val_samples, normalizer)

    model = create_model(
        model_name=config.model_name,
        obs_len=config.obs_len,
        pred_len=config.pred_len,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    loss_fn = nn.MSELoss()
    train_loader = make_loader(normalized_train, config.batch_size, shuffle=True, seed=config.seed)
    val_loader = make_loader(normalized_val, config.batch_size, shuffle=False, seed=config.seed)

    if log_jsonl is not None:
        log_jsonl.expanduser().parent.mkdir(parents=True, exist_ok=True)
        log_jsonl.expanduser().write_text("", encoding="utf-8")

    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    for epoch in range(1, config.epochs + 1):
        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            loss_fn=loss_fn,
            optimizer=optimizer,
        )
        val_loss = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            loss_fn=loss_fn,
            optimizer=None,
        )
        epoch_record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(epoch_record)
        LOGGER.info(
            "epoch=%s train_loss=%.6f val_loss=%.6f",
            epoch,
            train_loss,
            val_loss,
        )
        if log_jsonl is not None:
            with log_jsonl.expanduser().open("a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(epoch_record) + "\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = clone_state_dict(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if config.patience > 0 and epochs_without_improvement >= config.patience:
            LOGGER.info(
                "early stopping at epoch=%s after %s epochs without val_loss improvement",
                epoch,
                config.patience,
            )
            break

    last_state_dict = clone_state_dict(model)
    if best_state_dict is None:
        best_state_dict = last_state_dict
        best_epoch = len(history)
        best_val_loss = history[-1]["val_loss"] if history else 0.0
    model.load_state_dict(best_state_dict)

    eval_samples = val_samples if val_samples else train_samples
    predictions = predict_samples(
        model=model,
        samples=eval_samples,
        normalizer=normalizer,
        device=device,
    )
    metrics = evaluate_predictions(
        predictions=predictions,
        ground_truths=[sample.future for sample in eval_samples],
    )
    metrics.update(
        {
            "method": config.model_name,
            "device": str(device),
            "obs_len": config.obs_len,
            "pred_len": config.pred_len,
            "eval_split": "val" if val_samples else "train",
            "split_mode": split_info["split_mode"],
            "seed": config.seed,
            "val_ratio": config.val_ratio,
            "num_track_ids_used": len({sample.track_id for sample in eval_samples}),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "final_epoch": history[-1]["epoch"] if history else 0,
            "final_val_loss": history[-1]["val_loss"] if history else 0.0,
        }
    )

    return TrainResult(
        model=model,
        normalizer=normalizer,
        train_samples=train_samples,
        val_samples=val_samples,
        split_info=split_info,
        history=history,
        metrics=metrics,
        best_state_dict=best_state_dict,
        last_state_dict=last_state_dict,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    """Run one training or evaluation epoch and return mean loss."""
    if len(loader.dataset) == 0:
        return 0.0

    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_count = 0
    with torch.set_grad_enabled(is_train):
        for observed, future in loader:
            observed = observed.to(device)
            future = future.to(device)
            prediction = model(observed)
            loss = loss_fn(prediction, future)

            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = observed.shape[0]
            total_loss += float(loss.detach().cpu()) * batch_size
            total_count += batch_size

    return total_loss / max(total_count, 1)


def make_loader(
    samples: list[TrajectorySample],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Create a deterministic small-batch DataLoader."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TrajectoryWindowDataset(samples),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def normalize_samples(
    samples: list[TrajectorySample],
    normalizer: TrajectoryNormalizer,
) -> list[TrajectorySample]:
    """Return samples with normalized observed/future arrays."""
    return [
        TrajectorySample(
            sample_id=sample.sample_id,
            track_id=sample.track_id,
            observed_frames=sample.observed_frames,
            future_frames=sample.future_frames,
            observed=normalizer.normalize_array(sample.observed),
            future=normalizer.normalize_array(sample.future),
        )
        for sample in samples
    ]


def predict_samples(
    model: nn.Module,
    samples: list[TrajectorySample],
    normalizer: TrajectoryNormalizer,
    device: torch.device,
    batch_size: int = 128,
) -> list[np.ndarray]:
    """Predict denormalized future positions for samples."""
    if not samples:
        return []

    normalized_samples = normalize_samples(samples, normalizer)
    loader = make_loader(normalized_samples, batch_size=batch_size, shuffle=False, seed=0)
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for observed, _ in loader:
            observed = observed.to(device)
            batch_prediction = model(observed).detach().cpu().numpy()
            for prediction in batch_prediction:
                predictions.append(normalizer.denormalize_array(prediction))
    return predictions


def save_checkpoint(
    output_path: Path,
    model: nn.Module,
    config: TrainConfig,
    normalizer: TrajectoryNormalizer,
    split_info: dict[str, Any],
    history: list[dict[str, float | int]],
    metrics: dict[str, Any],
    state_dict: dict[str, torch.Tensor] | None = None,
) -> None:
    """Save a model checkpoint with metadata needed for evaluation."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": config.model_name,
        "obs_len": config.obs_len,
        "pred_len": config.pred_len,
        "seed": config.seed,
        "val_ratio": config.val_ratio,
        "split_mode": config.split_mode,
        "split_info": split_info,
        "model_config": model_config_from_model(model),
        "model_state_dict": state_dict if state_dict is not None else model.state_dict(),
        "normalizer": asdict(normalizer),
        "train_config": asdict(config),
        "history": history,
        "metrics": metrics,
    }
    torch.save(payload, output_path)


def clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Clone model state onto CPU for stable best-checkpoint retention."""
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def load_checkpoint(
    checkpoint_path: Path,
    device: str = "auto",
) -> tuple[nn.Module, TrajectoryNormalizer, dict[str, Any]]:
    """Load a saved checkpoint for evaluation."""
    resolved_device = resolve_torch_device(device)
    checkpoint_path = checkpoint_path.expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=resolved_device)
    model = create_model(
        model_name=payload["model_name"],
        obs_len=int(payload["obs_len"]),
        pred_len=int(payload["pred_len"]),
        model_config=payload.get("model_config"),
    ).to(resolved_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    normalizer_payload = payload["normalizer"]
    normalizer = TrajectoryNormalizer(
        mean=list(normalizer_payload["mean"]),
        std=list(normalizer_payload["std"]),
    )
    return model, normalizer, payload


def load_checkpoint_metadata(checkpoint_path: Path, device: str = "cpu") -> dict[str, Any]:
    """Load checkpoint metadata without constructing a model."""
    resolved_device = resolve_torch_device(device)
    checkpoint_path = checkpoint_path.expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=resolved_device)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint payload must be a mapping: {checkpoint_path}")
    return payload


def model_config_from_model(model: nn.Module) -> dict[str, Any]:
    """Return serializable model architecture settings."""
    fields = ["obs_len", "pred_len", "hidden_dim", "num_layers", "kernel_size"]
    transformer_fields = [
        "obs_len",
        "pred_len",
        "d_model",
        "nhead",
        "num_layers",
        "dim_feedforward",
        "dropout",
    ]
    selected_fields = transformer_fields if hasattr(model, "d_model") else fields
    return {
        field: getattr(model, field)
        for field in selected_fields
        if hasattr(model, field)
    }

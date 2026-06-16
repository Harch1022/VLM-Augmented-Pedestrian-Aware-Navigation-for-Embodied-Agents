"""Draw trajectory prediction examples in BEV/world coordinates."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from prediction.dataset import TrajectorySample

_MPL_CONFIG_DIR = Path(os.environ.get("MPLCONFIGDIR", "outputs/logs/matplotlib")).expanduser()
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))


def draw_prediction_examples(
    samples: list[TrajectorySample],
    predictions: list[np.ndarray],
    output_path: Path,
    max_examples: int = 6,
) -> None:
    """Draw observed, predicted, and ground-truth future trajectories."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    example_count = min(max_examples, len(samples), len(predictions))
    if example_count == 0:
        _draw_empty_prediction_figure(output_path)
        return

    plt = _load_pyplot()
    columns = min(3, example_count)
    rows = int(np.ceil(example_count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 4.0 * rows))
    axes_array = np.asarray(axes).reshape(-1)

    for axis_index, axis in enumerate(axes_array):
        if axis_index >= example_count:
            axis.axis("off")
            continue

        sample = samples[axis_index]
        prediction = predictions[axis_index]
        axis.plot(
            sample.observed[:, 0],
            sample.observed[:, 1],
            marker="o",
            label="observed",
            color="#1f77b4",
        )
        axis.plot(
            sample.future[:, 0],
            sample.future[:, 1],
            marker="o",
            label="ground truth",
            color="#2ca02c",
        )
        axis.plot(
            prediction[:, 0],
            prediction[:, 1],
            marker="x",
            label="prediction",
            color="#d62728",
        )
        axis.set_title(f"sample {sample.sample_id}, track {sample.track_id}")
        axis.set_xlabel("world_x")
        axis.set_ylabel("world_y")
        axis.grid(True, alpha=0.3)
        axis.axis("equal")

    axes_array[0].legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _draw_empty_prediction_figure(output_path: Path) -> None:
    """Write a placeholder figure when no valid samples are available."""
    plt = _load_pyplot()
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.text(0.5, 0.5, "No prediction samples available", ha="center", va="center")
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _load_pyplot() -> Any:
    """Import pyplot after MPLCONFIGDIR has been pointed at a writable path."""
    import matplotlib.pyplot as plt

    return plt

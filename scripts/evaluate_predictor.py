"""Evaluate trajectory prediction baselines and Stage 6 deep models."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for predictor evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate trajectory prediction baselines and deep models."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to trajectories_bev.csv.",
    )
    parser.add_argument(
        "--method",
        default="constant_velocity",
        choices=["constant_velocity", "cnn", "transformer"],
        help="Prediction method to evaluate.",
    )
    parser.add_argument("--obs-len", type=int, default=8, help="Observed history length.")
    parser.add_argument("--pred-len", type=int, default=12, help="Prediction horizon length.")
    parser.add_argument("--seed", type=int, default=42, help="Seed used to reproduce splits.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument(
        "--eval-split",
        choices=["all", "train", "val"],
        default="all",
        help="Evaluate on all samples, train split, or validation split.",
    )
    parser.add_argument(
        "--split-mode",
        choices=["track_id", "random"],
        default="track_id",
        help="Split strategy used when checkpoint split metadata is unavailable.",
    )
    parser.add_argument(
        "--velocity-window",
        type=int,
        default=3,
        help="Recent observed velocity count used by Constant Velocity.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Path to output prediction CSV.",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Path to output metrics JSON.",
    )
    parser.add_argument(
        "--output-figure",
        type=Path,
        default=None,
        help="Path to output prediction example figure.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path for cnn or transformer evaluation.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "mps", "cpu"],
        help="Use auto for MPS when available, otherwise CPU.",
    )
    return parser.parse_args()


def main() -> None:
    """Evaluate the requested predictor and write artifacts."""
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from prediction.baseline_constant_velocity import (
        ConstantVelocityPredictor,
        prediction_records_from_arrays,
        write_predictions_csv,
    )
    from prediction.dataset import (
        load_prediction_samples,
        select_samples_for_split,
    )
    from prediction.evaluate import evaluate_predictions, write_metrics_json
    from prediction.train import (
        load_checkpoint,
        load_checkpoint_metadata,
        predict_samples,
        resolve_torch_device,
    )
    from visualization.draw_prediction import draw_prediction_examples

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("evaluate_predictor")

    method_prefix = _method_prefix(args.method)
    output_csv = args.output_csv or Path(f"outputs/predictions/{method_prefix}_predictions.csv")
    metrics_json = args.metrics_json or Path(f"outputs/logs/{method_prefix}_metrics.json")
    output_figure = args.output_figure or Path(
        f"outputs/figures/{method_prefix}_prediction_examples.png"
    )

    obs_len = args.obs_len
    pred_len = args.pred_len
    checkpoint_payload = None
    model = None
    normalizer = None
    if args.method in {"cnn", "transformer"}:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when --method is cnn or transformer.")
        model, normalizer, checkpoint_payload = load_checkpoint(args.checkpoint, device=args.device)
        obs_len = int(checkpoint_payload["obs_len"])
        pred_len = int(checkpoint_payload["pred_len"])
    elif args.checkpoint is not None:
        checkpoint_payload = load_checkpoint_metadata(args.checkpoint, device="cpu")
        obs_len = int(checkpoint_payload.get("obs_len", obs_len))
        pred_len = int(checkpoint_payload.get("pred_len", pred_len))

    samples = load_prediction_samples(input_csv=args.input, obs_len=obs_len, pred_len=pred_len)
    split_info = resolve_split_info(
        samples=samples,
        checkpoint_payload=checkpoint_payload,
        split_mode=args.split_mode,
        seed=args.seed,
        val_ratio=args.val_ratio,
        eval_split=args.eval_split,
    )
    eval_samples = select_samples_for_split(
        samples=samples,
        eval_split=args.eval_split,
        split_info=split_info,
    )
    logger.info(
        "Built %s prediction samples from %s; evaluating %s samples.",
        len(samples),
        args.input,
        len(eval_samples),
    )

    if args.method == "constant_velocity":
        predictor = ConstantVelocityPredictor(
            pred_len=pred_len,
            velocity_window=args.velocity_window,
        )
        predictions = predictor.predict_samples(eval_samples)
    else:
        device = resolve_torch_device(args.device)
        if model is None or normalizer is None:
            raise RuntimeError("Deep model checkpoint was not loaded.")
        predictions = predict_samples(
            model=model,
            samples=eval_samples,
            normalizer=normalizer,
            device=device,
        )

    ground_truths = [sample.future for sample in eval_samples]
    metrics = evaluate_predictions(predictions=predictions, ground_truths=ground_truths)
    metrics.update(
        {
            "method": args.method,
            "obs_len": obs_len,
            "pred_len": pred_len,
            "eval_split": args.eval_split,
            "split_mode": split_info["split_mode"],
            "seed": split_info["seed"],
            "val_ratio": split_info["val_ratio"],
            "num_track_ids_used": len({sample.track_id for sample in eval_samples}),
        }
    )
    if args.method == "constant_velocity":
        metrics["velocity_window"] = args.velocity_window
    if args.checkpoint is not None:
        metrics["checkpoint"] = str(args.checkpoint)

    prediction_records = prediction_records_from_arrays(
        samples=eval_samples,
        predictions=predictions,
    )
    write_predictions_csv(records=prediction_records, output_csv=output_csv)
    write_metrics_json(metrics=metrics, output_json=metrics_json)
    draw_prediction_examples(
        samples=samples,
        predictions=predictions,
        output_path=output_figure,
    )

    logger.info("Wrote predictions to %s.", output_csv)
    logger.info("Wrote metrics to %s: %s", metrics_json, metrics)
    logger.info("Wrote prediction examples to %s.", output_figure)


def _method_prefix(method: str) -> str:
    """Return the artifact filename prefix for a prediction method."""
    if method == "constant_velocity":
        return "cv"
    return method


def resolve_split_info(
    samples: list,
    checkpoint_payload: dict[str, Any] | None,
    split_mode: str,
    seed: int,
    val_ratio: float,
    eval_split: str,
) -> dict[str, Any]:
    """Resolve split metadata from checkpoint or local split settings."""
    from prediction.dataset import split_samples_with_info

    if checkpoint_payload is not None and checkpoint_payload.get("split_info"):
        return checkpoint_payload["split_info"]
    if eval_split == "all":
        all_track_ids = sorted({sample.track_id for sample in samples})
        all_sample_ids = [sample.sample_id for sample in samples]
        return {
            "train_track_ids": all_track_ids,
            "val_track_ids": all_track_ids,
            "train_sample_ids": all_sample_ids,
            "val_sample_ids": all_sample_ids,
            "num_train_samples": len(samples),
            "num_val_samples": len(samples),
            "split_mode": split_mode,
            "seed": seed,
            "val_ratio": val_ratio,
        }
    _, _, generated_split_info = split_samples_with_info(
        samples=samples,
        val_ratio=val_ratio,
        seed=seed,
        split_mode=split_mode,
    )
    return generated_split_info


if __name__ == "__main__":
    main()

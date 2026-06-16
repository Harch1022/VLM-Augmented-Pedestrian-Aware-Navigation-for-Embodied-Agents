"""Train Stage 6 deep trajectory prediction models."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for predictor training."""
    parser = argparse.ArgumentParser(description="Train CNN or Transformer trajectory predictors.")
    parser.add_argument("--input", type=Path, required=True, help="Path to trajectories_bev.csv.")
    parser.add_argument("--model", choices=["cnn", "transformer"], required=True)
    parser.add_argument("--obs-len", type=int, default=8)
    parser.add_argument("--pred-len", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience. 0 disables early stopping.",
    )
    parser.add_argument(
        "--split-mode",
        choices=["track_id", "random"],
        default="track_id",
        help="Sample split strategy. track_id prevents the same track appearing in train and val.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu"],
        default="auto",
        help="Use auto for MPS when available, otherwise CPU.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to save best model checkpoint.",
    )
    parser.add_argument(
        "--last-checkpoint",
        type=Path,
        default=None,
        help="Optional path to save the last epoch model checkpoint.",
    )
    parser.add_argument(
        "--log-jsonl",
        type=Path,
        default=None,
        help="Path to per-epoch training log JSONL.",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Path to final validation metrics JSON.",
    )
    return parser.parse_args()


def main() -> None:
    """Train the requested deep predictor."""
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from prediction.dataset import load_prediction_samples
    from prediction.evaluate import write_metrics_json
    from prediction.train import TrainConfig, save_checkpoint, train_predictor

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("train_predictor")

    checkpoint_path = args.checkpoint or Path(f"outputs/predictions/{args.model}_predictor.pt")
    last_checkpoint_path = args.last_checkpoint or Path(
        f"outputs/predictions/{args.model}_last_predictor.pt"
    )
    log_jsonl = args.log_jsonl or Path(f"outputs/logs/{args.model}_train_log.jsonl")
    metrics_json = args.metrics_json or Path(f"outputs/logs/{args.model}_train_metrics.json")

    samples = load_prediction_samples(
        input_csv=args.input,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
    )
    logger.info("Built %s samples from %s.", len(samples), args.input)

    config = TrainConfig(
        model_name=args.model,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        val_ratio=args.val_ratio,
        seed=args.seed,
        device=args.device,
        split_mode=args.split_mode,
        patience=args.patience,
    )
    result = train_predictor(samples=samples, config=config, log_jsonl=log_jsonl)
    save_checkpoint(
        output_path=checkpoint_path,
        model=result.model,
        config=config,
        normalizer=result.normalizer,
        split_info=result.split_info,
        history=result.history,
        metrics=result.metrics,
        state_dict=result.best_state_dict,
    )
    save_checkpoint(
        output_path=last_checkpoint_path,
        model=result.model,
        config=config,
        normalizer=result.normalizer,
        split_info=result.split_info,
        history=result.history,
        metrics=result.metrics,
        state_dict=result.last_state_dict,
    )
    write_metrics_json(result.metrics, metrics_json)

    logger.info("Saved best checkpoint to %s.", checkpoint_path)
    logger.info("Saved last checkpoint to %s.", last_checkpoint_path)
    logger.info("Saved training log to %s.", log_jsonl)
    logger.info("Saved validation metrics to %s: %s", metrics_json, result.metrics)


if __name__ == "__main__":
    main()

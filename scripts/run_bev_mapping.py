"""Run Stage 4 homography and BEV mapping from tracked trajectories."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for BEV mapping."""
    parser = argparse.ArgumentParser(
        description="Map image trajectories into BEV/world coordinates."
    )
    parser.add_argument(
        "--trajectories",
        type=Path,
        required=True,
        help="Path to Stage 3 trajectories CSV.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/calibration.yaml"),
        help="Path to homography calibration YAML.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/predictions/trajectories_bev.csv"),
        help="Path to the output BEV trajectory CSV.",
    )
    parser.add_argument(
        "--output-image",
        type=Path,
        default=Path("outputs/figures/bev_trajectories.png"),
        help="Path to the output BEV summary image.",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=Path("outputs/videos/bev_trajectories.mp4"),
        help="Path to the output BEV video.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Only compute BEV CSV and audit JSON; skip BEV image/video rendering.",
    )
    parser.add_argument(
        "--drop-out-of-bounds",
        action="store_true",
        help="Write an additional filtered CSV with finite points inside the configured bounds.",
    )
    parser.add_argument("--x-min", type=float, default=None, help="Minimum valid BEV world_x.")
    parser.add_argument("--x-max", type=float, default=None, help="Maximum valid BEV world_x.")
    parser.add_argument("--y-min", type=float, default=None, help="Minimum valid BEV world_y.")
    parser.add_argument("--y-max", type=float, default=None, help="Maximum valid BEV world_y.")
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=Path("outputs/logs/bev_audit.json"),
        help="Path to BEV coordinate audit JSON.",
    )
    parser.add_argument(
        "--filtered-csv",
        type=Path,
        default=Path("outputs/predictions/trajectories_bev_filtered.csv"),
        help="Path to filtered BEV CSV when --drop-out-of-bounds is enabled.",
    )
    return parser.parse_args()


def main() -> None:
    """Compute homography, map trajectories, and render BEV artifacts."""
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from calibration.bev_mapper import (
        audit_bev_coordinate_ranges,
        filter_bev_records_in_bounds,
        map_trajectories_csv,
        write_bev_trajectories_csv,
    )
    from calibration.homography import compute_homography_from_config, load_calibration_config
    from visualization.draw_bev import draw_bev_image, draw_bev_video

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("run_bev_mapping")

    config = load_calibration_config(args.config)
    homography_matrix = compute_homography_from_config(config)
    records = map_trajectories_csv(
        trajectories_csv=args.trajectories,
        output_csv=args.output_csv,
        homography_matrix=homography_matrix,
    )
    logger.info("Wrote BEV trajectory CSV to %s (%s records).", args.output_csv, len(records))

    visualization = config.get("visualization", {})
    bounds = visualization.get("bounds", {})
    width = int(visualization.get("width_pixels", 800))
    height = int(visualization.get("height_pixels", 800))
    fps = float(visualization.get("fps", 15.0))
    trail_length = int(visualization.get("trail_length", 60))
    x_min = args.x_min if args.x_min is not None else float(bounds.get("x_min", -5.0))
    x_max = args.x_max if args.x_max is not None else float(bounds.get("x_max", 5.0))
    y_min = args.y_min if args.y_min is not None else float(bounds.get("y_min", 0.0))
    y_max = args.y_max if args.y_max is not None else float(bounds.get("y_max", 12.0))

    audit = audit_bev_coordinate_ranges(
        records=records,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )
    write_json(payload=audit, output_path=args.audit_json)
    logger.info(
        "Wrote BEV audit to %s: %s/%s records out of bounds.",
        args.audit_json,
        audit["out_of_bounds_records"],
        audit["total_records"],
    )

    render_records = records
    if args.drop_out_of_bounds:
        filtered_records = filter_bev_records_in_bounds(
            records=records,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
        )
        write_bev_trajectories_csv(records=filtered_records, output_csv=args.filtered_csv)
        render_records = filtered_records
        logger.info(
            "Wrote filtered BEV CSV to %s (%s records kept).",
            args.filtered_csv,
            len(filtered_records),
        )

    if args.audit_only:
        logger.info("Audit-only mode enabled; skipping BEV image and video rendering.")
        return

    draw_bev_image(
        records=render_records,
        output_path=args.output_image,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        width=width,
        height=height,
    )
    frames_written = draw_bev_video(
        records=render_records,
        output_path=args.output_video,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        width=width,
        height=height,
        fps=fps,
        trail_length=trail_length,
    )
    logger.info("Wrote BEV video to %s (%s frames).", args.output_video, frames_written)


def write_json(payload: dict, output_path: Path) -> None:
    """Write a JSON payload to disk."""
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

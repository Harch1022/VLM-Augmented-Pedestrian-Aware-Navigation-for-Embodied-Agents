"""Tests for the Stage 3 SimpleIoUTracker fallback."""

from detection.yolo_detector import Detection
from tracking.simple_tracker import SimpleIoUTracker, compute_iou


def make_detection(frame_id: int, x1: float, y1: float, x2: float, y2: float) -> Detection:
    """Create a synthetic person detection for tracker tests."""
    return Detection(
        frame_id=frame_id,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        confidence=0.9,
    )


def test_compute_iou_for_overlapping_boxes() -> None:
    """IoU should match the expected area ratio for simple boxes."""
    iou = compute_iou((0.0, 0.0, 10.0, 10.0), (5.0, 5.0, 15.0, 15.0))

    assert round(iou, 6) == round(25.0 / 175.0, 6)


def test_same_target_keeps_track_id_across_consecutive_frames() -> None:
    """A slightly moving target should retain the same track ID."""
    tracker = SimpleIoUTracker(iou_threshold=0.3, max_missing=2)

    frame_0_tracks = tracker.update(0, [make_detection(0, 10.0, 10.0, 30.0, 40.0)])
    frame_1_tracks = tracker.update(1, [make_detection(1, 12.0, 12.0, 32.0, 42.0)])

    assert len(frame_0_tracks) == 1
    assert len(frame_1_tracks) == 1
    assert frame_0_tracks[0].track_id == frame_1_tracks[0].track_id


def test_track_is_deleted_after_exceeding_max_missing() -> None:
    """Tracks should be removed once they are missing for too many frames."""
    tracker = SimpleIoUTracker(iou_threshold=0.3, max_missing=1)

    first_tracks = tracker.update(0, [make_detection(0, 10.0, 10.0, 30.0, 40.0)])
    tracker.update(1, [])
    tracker.update(2, [])

    assert first_tracks[0].track_id not in tracker.active_track_ids

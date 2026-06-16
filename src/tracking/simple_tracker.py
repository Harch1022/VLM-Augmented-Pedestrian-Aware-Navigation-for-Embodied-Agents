"""Simple IoU-based multi-object tracker.

This tracker is the Stage 3 fallback implementation for macOS Apple Silicon. It
does not require CUDA or any tracking-specific dependency, and it is intended to
remain available even if ByteTrack or another tracker is added later.
"""

from __future__ import annotations

from dataclasses import dataclass

from detection.yolo_detector import Detection


@dataclass(frozen=True)
class Track:
    """Tracked pedestrian box emitted for a single video frame."""

    frame_id: int
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


@dataclass
class _TrackState:
    """Internal active track state."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    missing: int = 0


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute intersection over union for two `x1, y1, x2, y2` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)
    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(0.0, intersection_x2 - intersection_x1)
    intersection_height = max(0.0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - intersection_area
    if union_area <= 0.0:
        return 0.0

    return intersection_area / union_area


class SimpleIoUTracker:
    """Assign stable pedestrian IDs by greedily matching boxes with IoU."""

    def __init__(self, iou_threshold: float = 0.3, max_missing: int = 30) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1.")
        if max_missing < 0:
            raise ValueError("max_missing must be non-negative.")

        self.iou_threshold = iou_threshold
        self.max_missing = max_missing
        self._next_track_id = 1
        self._active_tracks: dict[int, _TrackState] = {}

    @property
    def active_track_ids(self) -> set[int]:
        """Return the currently active track IDs."""
        return set(self._active_tracks)

    def update(self, frame_id: int, detections: list[Detection]) -> list[Track]:
        """Update tracker state with detections from one frame."""
        matched_track_ids: set[int] = set()
        matched_detection_indices: set[int] = set()
        emitted_tracks: list[Track] = []

        candidate_matches = self._candidate_matches(detections)
        for iou_score, track_id, detection_index in candidate_matches:
            if iou_score < self.iou_threshold:
                continue
            if track_id in matched_track_ids or detection_index in matched_detection_indices:
                continue

            detection = detections[detection_index]
            state = self._active_tracks[track_id]
            self._update_state(state=state, detection=detection)
            matched_track_ids.add(track_id)
            matched_detection_indices.add(detection_index)
            emitted_tracks.append(self._state_to_track(frame_id=frame_id, state=state))

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detection_indices:
                continue

            state = _TrackState(
                track_id=self._next_track_id,
                x1=detection.x1,
                y1=detection.y1,
                x2=detection.x2,
                y2=detection.y2,
                confidence=detection.confidence,
            )
            self._active_tracks[state.track_id] = state
            self._next_track_id += 1
            matched_track_ids.add(state.track_id)
            emitted_tracks.append(self._state_to_track(frame_id=frame_id, state=state))

        self._age_unmatched_tracks(matched_track_ids=matched_track_ids)
        return sorted(emitted_tracks, key=lambda track: track.track_id)

    def _candidate_matches(self, detections: list[Detection]) -> list[tuple[float, int, int]]:
        """Return all track-detection IoU candidates sorted by descending IoU."""
        candidates: list[tuple[float, int, int]] = []
        for track_id, state in self._active_tracks.items():
            track_box = (state.x1, state.y1, state.x2, state.y2)
            for detection_index, detection in enumerate(detections):
                detection_box = (detection.x1, detection.y1, detection.x2, detection.y2)
                iou_score = compute_iou(track_box, detection_box)
                candidates.append((iou_score, track_id, detection_index))

        return sorted(candidates, key=lambda candidate: candidate[0], reverse=True)

    def _age_unmatched_tracks(self, matched_track_ids: set[int]) -> None:
        """Increment missing counters and remove stale tracks."""
        stale_track_ids: list[int] = []
        for track_id, state in self._active_tracks.items():
            if track_id in matched_track_ids:
                continue
            state.missing += 1
            if state.missing > self.max_missing:
                stale_track_ids.append(track_id)

        for track_id in stale_track_ids:
            del self._active_tracks[track_id]

    @staticmethod
    def _update_state(state: _TrackState, detection: Detection) -> None:
        """Copy detection box data into an existing track state."""
        state.x1 = detection.x1
        state.y1 = detection.y1
        state.x2 = detection.x2
        state.y2 = detection.y2
        state.confidence = detection.confidence
        state.missing = 0

    @staticmethod
    def _state_to_track(frame_id: int, state: _TrackState) -> Track:
        """Convert active state into a per-frame public track record."""
        return Track(
            frame_id=frame_id,
            track_id=state.track_id,
            x1=state.x1,
            y1=state.y1,
            x2=state.x2,
            y2=state.y2,
            confidence=state.confidence,
        )

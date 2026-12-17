"""Lightweight class-aware IoU object tracker."""

from dataclasses import dataclass
from enum import Enum
import time
from typing import Callable, Iterable


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"


@dataclass
class TrackedObstacle:
    track_id: str
    colour: str
    bounding_box: tuple[int, int, int, int]
    centroid: tuple[float, float]
    confidence: float | None
    age: int = 1
    hits: int = 1
    missed_frames: int = 0
    state: TrackState = TrackState.TENTATIVE
    velocity_px_per_frame: tuple[float, float] = (0.0, 0.0)
    last_seen_time: float = 0.0


class ObjectTracker:
    """Associate detections across frames using class-aware IoU."""

    def __init__(
        self,
        iou_threshold=0.3,
        max_missed_frames=5,
        min_hits=2,
        max_lost_seconds=None,
        clock: Callable[[], float] | None = None,
    ):
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1.")

        if max_missed_frames < 0:
            raise ValueError("max_missed_frames cannot be negative.")

        if min_hits < 1:
            raise ValueError("min_hits must be at least 1.")

        if max_lost_seconds is not None and max_lost_seconds <= 0:
            raise ValueError("max_lost_seconds must be positive.")

        self.iou_threshold = float(iou_threshold)
        self.max_missed_frames = int(max_missed_frames)
        self.min_hits = int(min_hits)
        self.max_lost_seconds = (
            None if max_lost_seconds is None
            else float(max_lost_seconds)
        )

        self._clock = clock or time.monotonic
        self._tracks = {}
        self._next_track_id = 1
        self.frame_count = 0

    @staticmethod
    def calculate_iou(box_a, box_b):
        """Calculate Intersection over Union for two XYWH boxes."""

        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b

        if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
            return 0.0

        left = max(ax, bx)
        top = max(ay, by)
        right = min(ax + aw, bx + bw)
        bottom = min(ay + ah, by + bh)

        intersection_width = max(0, right - left)
        intersection_height = max(0, bottom - top)
        intersection_area = intersection_width * intersection_height

        area_a = aw * ah
        area_b = bw * bh
        union_area = area_a + area_b - intersection_area

        if union_area <= 0:
            return 0.0

        return intersection_area / union_area

    @staticmethod
    def _validate_detection(detection):
        required = ("colour", "bounding_box", "centroid")

        for attribute in required:
            if not hasattr(detection, attribute):
                raise ValueError(f"Detection is missing '{attribute}'.")

        _, _, width, height = detection.bounding_box

        if width <= 0 or height <= 0:
            raise ValueError("Detection bounding box must be positive.")

    def _create_track(self, detection, now):
        track_id = f"TRACK-{self._next_track_id:03d}"
        self._next_track_id += 1

        state = (
            TrackState.CONFIRMED
            if self.min_hits == 1
            else TrackState.TENTATIVE
        )

        track = TrackedObstacle(
            track_id=track_id,
            colour=detection.colour,
            bounding_box=detection.bounding_box,
            centroid=detection.centroid,
            confidence=getattr(detection, "confidence", None),
            state=state,
            last_seen_time=now,
        )

        self._tracks[track_id] = track
        return track

    def _update_track(self, track, detection, now):
        previous_x, previous_y = track.centroid
        current_x, current_y = detection.centroid

        track.velocity_px_per_frame = (
            current_x - previous_x,
            current_y - previous_y,
        )

        track.bounding_box = detection.bounding_box
        track.centroid = detection.centroid
        track.confidence = getattr(detection, "confidence", None)

        track.age += 1
        track.hits += 1
        track.missed_frames = 0
        track.last_seen_time = now

        track.state = (
            TrackState.CONFIRMED
            if track.hits >= self.min_hits
            else TrackState.TENTATIVE
        )

    def _expire_stale_tracks(self, now):
        if self.max_lost_seconds is None:
            return

        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if (
                track.state == TrackState.LOST
                and now - track.last_seen_time > self.max_lost_seconds
            )
        ]

        for track_id in expired:
            del self._tracks[track_id]

    def update(self, detections: Iterable):
        detections = list(detections)

        for detection in detections:
            self._validate_detection(detection)

        now = self._clock()
        self.frame_count += 1

        # Expire stale tracks before matching returning detections.
        self._expire_stale_tracks(now)

        existing_tracks = list(self._tracks.values())
        candidates = []

        for track in existing_tracks:
            for detection_index, detection in enumerate(detections):
                if track.colour != detection.colour:
                    continue

                iou = self.calculate_iou(
                    track.bounding_box,
                    detection.bounding_box,
                )

                if iou >= self.iou_threshold:
                    candidates.append(
                        (iou, track.track_id, detection_index)
                    )

        candidates.sort(
            key=lambda item: (-item[0], item[1], item[2])
        )

        matched_tracks = set()
        matched_detections = set()

        for iou, track_id, detection_index in candidates:
            if track_id in matched_tracks:
                continue

            if detection_index in matched_detections:
                continue

            track = self._tracks[track_id]
            detection = detections[detection_index]

            self._update_track(track, detection, now)

            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        for track in existing_tracks:
            if track.track_id in matched_tracks:
                continue

            track.age += 1
            track.missed_frames += 1
            track.state = TrackState.LOST

            if (
                self.max_lost_seconds is None
                and track.missed_frames > self.max_missed_frames
            ):
                self._tracks.pop(track.track_id, None)

        for detection_index, detection in enumerate(detections):
            if detection_index not in matched_detections:
                self._create_track(detection, now)

        return self.get_tracks()

    def get_tracks(self, include_lost=True):
        tracks = sorted(
            self._tracks.values(),
            key=lambda track: track.track_id,
        )

        if not include_lost:
            tracks = [
                track for track in tracks
                if track.state != TrackState.LOST
            ]

        return tuple(tracks)

    def reset(self):
        self._tracks.clear()
        self._next_track_id = 1
        self.frame_count = 0

    @property
    def active_track_count(self):
        return sum(
            track.state != TrackState.LOST
            for track in self._tracks.values()
        )

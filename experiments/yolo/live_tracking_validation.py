"""M6.4.26: Live Gazebo YOLO object tracking performance validation."""

import argparse
import csv
import json
import sys
import threading
import time

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from camera.gazebo_subscriber import GazeboCameraSubscriber
from perception.tracking import ObjectTracker, TrackState


DEFAULT_MODEL = (
    PROJECT_ROOT
    / "runs/detect/experiments/yolo/training/"
    / "polygon_corrected_10_epochs/weights/best.pt"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiments/yolo/results/live_tracking"
)

REQUIRED_CLASSES = {
    "red_cube",
    "blue_cylinder",
    "green_wall",
}


class ExperimentFrameBuffer:
    """Thread-safe latest-frame buffer for the experiment."""

    def __init__(self):
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.received_at = None

    def publish(self, frame, received_at=None):
        with self.condition:
            self.frame = frame.copy()
            self.sequence += 1
            self.received_at = received_at or time.monotonic()
            self.condition.notify_all()

    def wait_for_newer(self, last_sequence, timeout):
        with self.condition:
            available = self.condition.wait_for(
                lambda: self.sequence > last_sequence,
                timeout=timeout,
            )

            if not available:
                return None

            return (
                self.sequence,
                self.frame.copy(),
                self.received_at,
            )


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Live Gazebo YOLO tracking validation."
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=20.0,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=150,
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        choices=[256, 320, 416],
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        choices=[1, 2],
        help="Number of PyTorch CPU inference threads.",
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
    )

    parser.add_argument(
        "--no-video",
        action="store_true",
    )

    return parser.parse_args()


def get_class_name(model, class_id):
    names = model.names

    if isinstance(names, dict):
        return str(names[int(class_id)])

    return str(names[int(class_id)])


def extract_detections(result, model):
    """Convert Ultralytics detections to tracker-compatible objects."""

    detections = []

    if result.boxes is None:
        return detections

    boxes = result.boxes

    coordinates = boxes.xyxy.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()

    height, width = result.orig_shape

    for box, class_id, confidence in zip(
        coordinates,
        class_ids,
        confidences,
    ):

        x1, y1, x2, y2 = box

        x1 = max(0, min(width, int(round(x1))))
        y1 = max(0, min(height, int(round(y1))))
        x2 = max(0, min(width, int(round(x2))))
        y2 = max(0, min(height, int(round(y2))))

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width <= 0 or box_height <= 0:
            continue

        class_name = get_class_name(
            model,
            int(class_id),
        )

        detections.append(
            SimpleNamespace(
                colour=class_name,
                bounding_box=(
                    x1,
                    y1,
                    box_width,
                    box_height,
                ),
                centroid=(
                    (x1 + x2) / 2,
                    (y1 + y2) / 2,
                ),
                confidence=float(confidence),
            )
        )

    return detections


def draw_tracks(frame, tracks, frame_index, inference_ms):
    """Draw visible tracks and their persistent IDs."""

    output = frame.copy()

    class_colours = {
        "red_cube": (0, 0, 255),
        "blue_cylinder": (255, 0, 0),
        "green_wall": (0, 255, 0),
    }

    for track in tracks:

        if track.state == TrackState.LOST:
            continue

        x, y, width, height = track.bounding_box

        colour = class_colours.get(
            track.colour,
            (255, 255, 255),
        )

        cv2.rectangle(
            output,
            (x, y),
            (x + width, y + height),
            colour,
            2,
        )

        label = (
            f"{track.track_id} "
            f"{track.colour} "
            f"{track.confidence:.2f}"
            if track.confidence is not None
            else f"{track.track_id} {track.colour}"
        )

        cv2.putText(
            output,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            colour,
            2,
        )

    cv2.putText(
        output,
        f"Frame: {frame_index}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        output,
        f"Inference: {inference_ms:.1f} ms",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    return output


def run_experiment(args):

    if not args.model.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {args.model}"
        )

    if args.duration <= 0 or args.max_frames <= 0:
        raise ValueError(
            "Duration and max-frames must be positive."
        )

    print("=" * 70)
    print("M6.4.26: LIVE GAZEBO TRACKING VALIDATION")
    print("=" * 70)

    print(f"Model: {args.model}")
    print(f"Duration: {args.duration}s")
    print(f"Maximum frames: {args.max_frames}")
    print(f"Confidence threshold: {args.confidence}")
    print(f"Image size: {args.imgsz}")
    print(f"PyTorch CPU threads: {args.threads}")

    # Configure CPU execution before loading the model.
    torch.set_num_threads(args.threads)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    cv2.setNumThreads(1)

    print("\nLoading YOLO model...")

    model = YOLO(str(args.model))

    model_classes = set(
        model.names.values()
        if isinstance(model.names, dict)
        else model.names
    )

    missing_classes = REQUIRED_CLASSES - model_classes

    if missing_classes:
        raise RuntimeError(
            f"Model is missing expected classes: {missing_classes}"
        )

    print("YOLO model loaded.")
    print(f"Classes: {model.names}")

    tracker = ObjectTracker(
        iou_threshold=args.iou_threshold,
        max_missed_frames=5,
        min_hits=2,
        max_lost_seconds=2.0,
    )

    frame_buffer = ExperimentFrameBuffer()

    subscriber = GazeboCameraSubscriber(
        frame_buffer=frame_buffer,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = OUTPUT_ROOT / timestamp
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_path = output_dir / "track_history.csv"
    events_path = output_dir / "tracking_events.csv"
    summary_path = output_dir / "summary.json"
    video_path = output_dir / "tracking.mp4"

    history_fields = [
        "frame",
        "sequence",
        "track_id",
        "class",
        "state",
        "confidence",
        "x",
        "y",
        "width",
        "height",
        "centroid_x",
        "centroid_y",
        "velocity_x",
        "velocity_y",
        "age",
        "hits",
        "missed_frames",
    ]

    event_fields = [
        "frame",
        "event",
        "track_id",
        "class",
        "missed_frames",
    ]

    history_file = open(
        history_path,
        "w",
        newline="",
    )

    events_file = open(
        events_path,
        "w",
        newline="",
    )

    history_writer = csv.DictWriter(
        history_file,
        fieldnames=history_fields,
    )

    events_writer = csv.DictWriter(
        events_file,
        fieldnames=event_fields,
    )

    history_writer.writeheader()
    events_writer.writeheader()

    video_writer = None

    inference_times = []

    processed_frames = 0
    total_detections = 0
    total_track_observations = 0

    created_tracks = 0
    recovered_tracks = 0
    lost_events = 0
    expired_tracks = 0

    peak_active_tracks = 0

    last_sequence = 0
    sequence_gaps = 0

    start_time = None
    experiment_error = None

    print("\nStarting Gazebo camera subscriber...")

    try:

        subscriber.start()

        print("Camera subscriber started.")
        print("\nWaiting for live camera frames...")

        start_time = time.monotonic()
        deadline = start_time + args.duration

        while (
            time.monotonic() < deadline
            and processed_frames < args.max_frames
        ):

            remaining = deadline - time.monotonic()

            packet = frame_buffer.wait_for_newer(
                last_sequence,
                timeout=min(1.0, max(0.0, remaining)),
            )

            if packet is None:
                continue

            sequence, frame, received_at = packet

            if last_sequence:
                sequence_gaps += max(
                    0,
                    sequence - last_sequence - 1,
                )

            last_sequence = sequence

            frame_index = processed_frames + 1

            # Snapshot track values BEFORE updating the tracker.
            # Do not store references to mutable track objects.
            previous_tracks = {
                track.track_id: {
                    "colour": track.colour,
                    "missed_frames": track.missed_frames,
                    "state": track.state,
                }
                for track in tracker.get_tracks()
            }

            inference_start = time.perf_counter()

            result = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.confidence,
                device="cpu",
                verbose=False,
            )[0]

            inference_ms = (
                time.perf_counter() - inference_start
            ) * 1000

            inference_times.append(inference_ms)

            detections = extract_detections(
                result,
                model,
            )

            total_detections += len(detections)

            tracks = tracker.update(detections)

            current_tracks = {
                track.track_id: track
                for track in tracks
            }

            # Record newly created tracks.
            for track_id, track in current_tracks.items():

                if track_id not in previous_tracks:
                    created_tracks += 1

                    events_writer.writerow({
                        "frame": frame_index,
                        "event": "created",
                        "track_id": track_id,
                        "class": track.colour,
                        "missed_frames": 0,
                    })

            # Record tracks that have recovered after being lost.
            for track_id, track in current_tracks.items():

                previous = previous_tracks.get(track_id)

                if (
                    previous is not None
                    and previous["state"] == TrackState.LOST
                    and track.state != TrackState.LOST
                ):
                    recovered_tracks += 1

                    events_writer.writerow({
                        "frame": frame_index,
                        "event": "recovered",
                        "track_id": track_id,
                        "class": track.colour,
                        "missed_frames": 0,
                    })

            # Record tracks that have just become lost.
            for track_id, track in current_tracks.items():

                previous = previous_tracks.get(track_id)

                if (
                    previous is not None
                    and previous["state"] != TrackState.LOST
                    and track.state == TrackState.LOST
                ):
                    lost_events += 1

                    events_writer.writerow({
                        "frame": frame_index,
                        "event": "lost",
                        "track_id": track_id,
                        "class": track.colour,
                        "missed_frames": track.missed_frames,
                    })

            # Record tracks that expired during this update.
            for track_id, previous in previous_tracks.items():

                if track_id not in current_tracks:
                    expired_tracks += 1

                    events_writer.writerow({
                        "frame": frame_index,
                        "event": "expired",
                        "track_id": track_id,
                        "class": previous["colour"],
                        "missed_frames": previous["missed_frames"],
                    })

            visible_tracks = [
                track for track in tracks
                if track.missed_frames == 0
            ]

            total_track_observations += len(visible_tracks)

            peak_active_tracks = max(
                peak_active_tracks,
                tracker.active_track_count,
            )

            # Save every track's state for this processed frame.
            for track in tracks:

                x, y, width, height = track.bounding_box
                cx, cy = track.centroid
                vx, vy = track.velocity_px_per_frame

                history_writer.writerow({
                    "frame": frame_index,
                    "sequence": sequence,
                    "track_id": track.track_id,
                    "class": track.colour,
                    "state": track.state.value,
                    "confidence": track.confidence,
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                    "centroid_x": cx,
                    "centroid_y": cy,
                    "velocity_x": vx,
                    "velocity_y": vy,
                    "age": track.age,
                    "hits": track.hits,
                    "missed_frames": track.missed_frames,
                })

            annotated = draw_tracks(
                frame,
                tracks,
                frame_index,
                inference_ms,
            )

            if not args.no_video:

                if video_writer is None:

                    height, width = annotated.shape[:2]

                    video_writer = cv2.VideoWriter(
                        str(video_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        10.0,
                        (width, height),
                    )

                    if not video_writer.isOpened():
                        print(
                            "WARNING: Could not initialize video writer."
                        )
                        video_writer.release()
                        video_writer = None

                if video_writer is not None:
                    video_writer.write(annotated)

            processed_frames += 1

            if processed_frames % 25 == 0:

                print(
                    f"Frames: {processed_frames:3d} | "
                    f"Detections: {total_detections:3d} | "
                    f"Active tracks: "
                    f"{tracker.active_track_count:2d} | "
                    f"Inference: {inference_ms:.1f} ms"
                )

    except KeyboardInterrupt:

        print("\nExperiment interrupted by user.")

    except Exception as exc:

        experiment_error = (
            f"{type(exc).__name__}: {exc}"
        )

        raise

    finally:

        subscriber.stop()

        if video_writer is not None:
            video_writer.release()

        history_file.close()
        events_file.close()

    elapsed = (
        time.monotonic() - start_time
        if start_time is not None
        else 0.0
    )

    subscriber_stats = subscriber.get_statistics()

    if inference_times:

        avg_inference = float(
            np.mean(inference_times)
        )

        median_inference = float(
            np.median(inference_times)
        )

        p95_inference = float(
            np.percentile(inference_times, 95)
        )

        max_inference = float(
            np.max(inference_times)
        )

    else:

        avg_inference = 0.0
        median_inference = 0.0
        p95_inference = 0.0
        max_inference = 0.0

    fps = (
        processed_frames / elapsed
        if elapsed > 0
        else 0.0
    )

    summary = {
        "experiment": "M6.4.26",
        "timestamp": timestamp,
        "model": str(args.model),
        "duration_seconds": round(elapsed, 3),
        "processed_frames": processed_frames,
        "camera_frames_received": subscriber_stats[
            "frames_received"
        ],
        "camera_frames_rejected": subscriber_stats[
            "frames_rejected"
        ],
        "processed_frame_sequence_gaps": sequence_gaps,
        "processing_fps": round(fps, 3),
        "total_detections": total_detections,
        "unique_track_ids_created": created_tracks,
        "recovered_tracks": recovered_tracks,
        "lost_events": lost_events,
        "expired_tracks": expired_tracks,
        "peak_active_tracks": peak_active_tracks,
        "track_observations": total_track_observations,
        "inference_ms": {
            "average": round(avg_inference, 3),
            "median": round(median_inference, 3),
            "p95": round(p95_inference, 3),
            "maximum": round(max_inference, 3),
        },
        "id_switches_measurable": False,
        "id_switches_note": (
            "Ground-truth object identities are unavailable. "
            "Track continuity is measured through created, "
            "lost, recovered and expired track events."
        ),
        "subscriber_error": subscriber_stats["last_error"],
        "experiment_error": experiment_error,
    }

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("M6.4.26: EXPERIMENT SUMMARY")
    print("=" * 70)

    print(f"Processed frames:       {processed_frames}")
    print(
        f"Camera frames received:"
        f"{subscriber_stats['frames_received']:5d}"
    )
    print(
        f"Camera frames rejected:"
        f"{subscriber_stats['frames_rejected']:5d}"
    )
    print(f"Sequence gaps:          {sequence_gaps}")
    print(f"Processing FPS:         {fps:.2f}")
    print(f"Total detections:       {total_detections}")
    print(f"Created tracks:         {created_tracks}")
    print(f"Recovered tracks:       {recovered_tracks}")
    print(f"Lost events:            {lost_events}")
    print(f"Expired tracks:         {expired_tracks}")
    print(f"Peak active tracks:     {peak_active_tracks}")

    print("\nInference performance:")
    print(f"Average: {avg_inference:.2f} ms")
    print(f"Median:  {median_inference:.2f} ms")
    print(f"P95:     {p95_inference:.2f} ms")
    print(f"Maximum: {max_inference:.2f} ms")

    print("\nResults saved to:")
    print(output_dir)

    print("\nFiles:")
    print(f"  {history_path.name}")
    print(f"  {events_path.name}")
    print(f"  {summary_path.name}")

    if video_writer is not None:
        print(f"  {video_path.name}")


if __name__ == "__main__":
    run_experiment(parse_arguments())

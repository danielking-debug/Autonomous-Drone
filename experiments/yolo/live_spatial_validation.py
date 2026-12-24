"""Live YOLO spatial validation against Gazebo ground truth."""

import argparse
import csv
import json
import math
import statistics
import sys
import threading
import time

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import gz.transport
from gz.msgs.pose_v_pb2 import Pose_V

from camera.frame_buffer import LatestFrameBuffer
from camera.gazebo_subscriber import GazeboCameraSubscriber

from perception.spatial import (
    detection_to_camera_position,
    camera_position_to_body_position,
)

from perception.yolo_adapter import YOLOPerceptionAdapter
from perception.geometry import BLUE_CYLINDER_RADIUS_M


POSE_TOPIC = "/world/automou_obstacles/pose/info"

DRONE_MODEL_NAME = "x500_mono_cam_0"

DEFAULT_MODEL = (
    PROJECT_ROOT
    / "runs/detect/experiments/yolo/training/"
    "polygon_corrected_10_epochs/weights/best.pt"
)

OUTPUT_ROOT = PROJECT_ROOT / "experiments/yolo/results/live_spatial"

EXPECTED_OBJECTS = (
    "red_cube",
    "blue_cylinder",
    "green_wall",
)

CUBE_HALF_WIDTH_M = 0.5


class GazeboPoseBuffer:
    """Thread-safe storage for the latest Gazebo model poses."""

    def __init__(self):
        self._lock = threading.Lock()
        self.poses = {}
        self.received_at = None
        self.messages_received = 0

    def callback(self, message):
        poses = {}

        for pose in message.pose:
            poses[pose.name] = {
                "position": np.array(
                    [
                        pose.position.x,
                        pose.position.y,
                        pose.position.z,
                    ],
                    dtype=float,
                ),
                "quaternion": np.array(
                    [
                        pose.orientation.x,
                        pose.orientation.y,
                        pose.orientation.z,
                        pose.orientation.w,
                    ],
                    dtype=float,
                ),
            }

        with self._lock:
            self.poses = poses
            self.received_at = time.monotonic()
            self.messages_received += 1

    def snapshot(self):
        with self._lock:
            if not self.poses:
                return None, None

            return self.poses.copy(), self.received_at


def quaternion_rotation_matrix(q):
    """Convert an x,y,z,w quaternion to a rotation matrix."""

    x, y, z, w = q

    norm = math.sqrt(x*x + y*y + z*z + w*w)

    if norm < 1e-12:
        raise ValueError("Invalid zero quaternion.")

    x, y, z, w = (
        x / norm,
        y / norm,
        z / norm,
        w / norm,
    )

    return np.array([
        [
            1 - 2*(y*y + z*z),
            2*(x*y - z*w),
            2*(x*z + y*w),
        ],
        [
            2*(x*y + z*w),
            1 - 2*(x*x + z*z),
            2*(y*z - x*w),
        ],
        [
            2*(x*z - y*w),
            2*(y*z + x*w),
            1 - 2*(x*x + y*y),
        ],
    ])


def quaternion_multiply(q1, q2):
    """Multiply two quaternions in x,y,z,w format."""

    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ], dtype=float)


def world_to_local(world_point, origin, quaternion):
    """Transform a world point into a pose's local frame."""

    rotation = quaternion_rotation_matrix(quaternion)

    return rotation.T @ (world_point - origin)


def camera_world_pose(poses):
    """
    Calculate the camera's world pose.

    The drone model pose is in the world frame.
    The camera_link pose is treated as local to the drone model.

    World camera pose:
        position = model_position + R_model @ camera_local_position
        orientation = model_quaternion * camera_local_quaternion
    """

    if DRONE_MODEL_NAME not in poses:
        raise ValueError(
            f"{DRONE_MODEL_NAME} root pose missing from Gazebo poses."
        )

    if "camera_link" not in poses:
        raise ValueError(
            "camera_link missing from Gazebo poses."
        )

    model = poses[DRONE_MODEL_NAME]
    camera = poses["camera_link"]

    model_position = model["position"]
    model_quaternion = model["quaternion"]

    model_rotation = quaternion_rotation_matrix(
        model_quaternion
    )

    camera_world_position = (
        model_position
        + model_rotation @ camera["position"]
    )

    camera_world_quaternion = quaternion_multiply(
        model_quaternion,
        camera["quaternion"],
    )

    return camera_world_position, camera_world_quaternion


def ground_truth_for_object(colour, poses):
    """Calculate camera-relative ground truth for one obstacle."""

    if colour not in poses:
        raise ValueError(
            f"{colour} missing from Gazebo poses."
        )

    camera_position, camera_quaternion = (
        camera_world_pose(poses)
    )

    obstacle = poses[colour]
    obstacle_position = obstacle["position"]

    camera_coordinates = world_to_local(
        obstacle_position,
        camera_position,
        camera_quaternion,
    )

    forward = float(camera_coordinates[0])
    left = float(camera_coordinates[1])

    bearing = math.degrees(
        math.atan2(-left, forward)
    )

    horizontal_range = math.hypot(
        forward,
        left,
    )

    result = {
        "bearing_deg": bearing,
        "forward_m": forward,
        "left_m": left,
        "horizontal_range_m": horizontal_range,
    }

    if colour == "red_cube":
        # Camera's forward direction expressed in world coordinates.
        camera_rotation = quaternion_rotation_matrix(
            camera_quaternion
        )

        forward_world = camera_rotation[:, 0]

        # Express the viewing direction in the cube's local frame.
        cube_rotation = quaternion_rotation_matrix(
            obstacle["quaternion"]
        )

        forward_cube = cube_rotation.T @ forward_world

        # Calculate the cube's support distance along the
        # camera's viewing direction.
        cube_support = CUBE_HALF_WIDTH_M * float(
            np.sum(np.abs(forward_cube))
        )

        # Frontmost projected depth of the cube.
        result["front_face_depth_m"] = (
            forward - cube_support
        )

    return result

def calculate_statistics(values):
    """Calculate basic error statistics."""

    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "mae": None,
            "rmse": None,
        }

    absolute = [abs(value) for value in values]

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "mae": statistics.mean(absolute),
        "rmse": math.sqrt(
            statistics.mean(
                value * value for value in values
            )
        ),
    }


def percentile(values, value):
    if not values:
        return None

    return float(np.percentile(values, value))


def raw_yolo_box_metadata(result, detection):
    """Recover original YOLO coordinates for an adapted detection."""

    if result.boxes is None:
        return {}

    names = result.names

    target_x, target_y, target_width, target_height = (
        detection.bounding_box
    )

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        colour = str(names[class_id])

        if colour != detection.colour:
            continue

        raw_x1, raw_y1, raw_x2, raw_y2 = (
            box.xyxy[0].cpu().tolist()
        )

        image_height, image_width = result.orig_shape

        x1 = max(0, min(image_width, round(raw_x1)))
        y1 = max(0, min(image_height, round(raw_y1)))
        x2 = max(0, min(image_width, round(raw_x2)))
        y2 = max(0, min(image_height, round(raw_y2)))

        if (
            x1 == target_x
            and y1 == target_y
            and x2 - x1 == target_width
            and y2 - y1 == target_height
        ):
            return {
                "raw_x1": raw_x1,
                "raw_y1": raw_y1,
                "raw_x2": raw_x2,
                "raw_y2": raw_y2,
                "rounded_x1": x1,
                "rounded_y1": y1,
                "rounded_x2": x2,
                "rounded_y2": y2,
                "confidence": float(
                    box.conf[0].item()
                ),
            }

    return {}


def expected_cylinder_bbox_width(ground_truth, calibration):
    """Project the ideal cylinder silhouette into image pixels."""

    radius = BLUE_CYLINDER_RADIUS_M
    distance = ground_truth["horizontal_range_m"]

    if distance <= radius:
        raise ValueError(
            "Cylinder range must exceed its radius."
        )

    centre_bearing = math.atan2(
        -ground_truth["left_m"],
        ground_truth["forward_m"],
    )

    half_angle = math.asin(radius / distance)

    left_bearing = centre_bearing - half_angle
    right_bearing = centre_bearing + half_angle

    left_pixel = (
        calibration.cx
        + calibration.fx * math.tan(left_bearing)
    )

    right_pixel = (
        calibration.cx
        + calibration.fx * math.tan(right_bearing)
    )

    return abs(right_pixel - left_pixel)


def main():

    parser = argparse.ArgumentParser(
        description="Live Gazebo YOLO spatial validation."
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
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
        choices=[256, 320, 416, 640],
        default=320,
    )

    parser.add_argument(
        "--threads",
        type=int,
        choices=[1, 2],
        default=2,
    )

    parser.add_argument(
        "--no-video",
        action="store_true",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )

    args = parser.parse_args()

    if args.duration <= 0 or args.max_frames <= 0:
        parser.error(
            "Duration and max-frames must be positive."
        )

    if not 0 < args.confidence < 1:
        parser.error(
            "Confidence must be between 0 and 1."
        )

    if not args.model.is_file():
        raise FileNotFoundError(args.model)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = OUTPUT_ROOT / timestamp
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = output_dir / "spatial_measurements.csv"
    summary_path = output_dir / "summary.json"

    print("\n===== M6.5.5 LIVE SPATIAL VALIDATION =====")
    print("Model:", args.model)
    print("Output:", output_dir)
    print("Duration:", args.duration)
    print("Maximum frames:", args.max_frames)

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)

    print("\nLoading YOLO model...")

    model = YOLO(str(args.model))

    names = model.names

    class_names = (
        list(names.values())
        if isinstance(names, dict)
        else list(names)
    )

    missing = set(EXPECTED_OBJECTS) - set(class_names)

    if missing:
        raise RuntimeError(
            f"Model is missing expected classes: {sorted(missing)}"
        )

    adapter = YOLOPerceptionAdapter()

    frame_buffer = LatestFrameBuffer()

    camera = GazeboCameraSubscriber(
        frame_buffer=frame_buffer
    )

    pose_buffer = GazeboPoseBuffer()
    pose_node = gz.transport.Node()

    pose_subscribed = False
    camera_started = False

    rows = []

    bearing_errors = {
        colour: [] for colour in EXPECTED_OBJECTS
    }

    distance_errors = {
        colour: [] for colour in EXPECTED_OBJECTS
    }

    detection_counts = {
        colour: {
            "total": 0,
            "valid": 0,
            "truncated": 0,
            "bearing_evaluated": 0,
            "distance_evaluated": 0,
        }
        for colour in EXPECTED_OBJECTS
    }

    processed_frames = 0
    inference_times = []
    warmup_ms = None

    missing_pose_frames = 0
    stale_pose_frames = 0

    try:

        print(
            "\nSubscribing to Gazebo pose information..."
        )

        pose_subscribed = pose_node.subscribe(
            Pose_V,
            POSE_TOPIC,
            pose_buffer.callback,
        )

        if pose_subscribed is False:
            raise RuntimeError(
                "Failed to subscribe to Gazebo pose topic."
            )

        deadline = time.monotonic() + 10.0

        required = {
            DRONE_MODEL_NAME,
            "camera_link",
            "red_cube",
            "blue_cylinder",
            "green_wall",
        }

        while time.monotonic() < deadline:

            poses, received_at = pose_buffer.snapshot()

            if poses and required.issubset(poses):
                break

            time.sleep(0.1)

        else:
            raise RuntimeError(
                "Required Gazebo poses were not received."
            )

        print("Gazebo poses received.")

        # Verify that the camera world pose can be reconstructed.
        camera_position, camera_quaternion = (
            camera_world_pose(poses)
        )

        print("\nCamera world pose:")
        print(
            "Position:",
            np.round(camera_position, 6),
        )
        print(
            "Quaternion:",
            np.round(camera_quaternion, 6),
        )

        print("\nStarting camera subscriber...")

        camera.start()
        camera_started = True

        print("Camera subscriber started.")

        # Obtain a real camera frame before model warm-up.
        warmup_frame = frame_buffer.wait_for_newer(
            0,
            timeout=10.0,
        )

        if warmup_frame is None:
            raise RuntimeError(
                "No camera frame received for model warm-up."
            )

        print("\nWarming up YOLO model...")

        warmup_start = time.perf_counter()

        model.predict(
            source=warmup_frame.frame,
            imgsz=args.imgsz,
            conf=args.confidence,
            device="cpu",
            verbose=False,
        )

        warmup_ms = (
            time.perf_counter() - warmup_start
        ) * 1000.0

        print(
            f"Warm-up completed: {warmup_ms:.1f} ms"
        )

        print("\nRunning spatial validation...\n")

        start_time = time.monotonic()
        last_sequence = warmup_frame.sequence

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            fieldnames = [
                "frame",
                "sequence",
                "colour",
                "bearing_estimated_deg",
                "bearing_ground_truth_deg",
                "bearing_error_deg",
                "distance_type",
                "distance_estimated_m",
                "distance_ground_truth_m",
                "distance_error_m",
                "camera_forward_estimated_m",
                "camera_left_estimated_m",
                "body_forward_estimated_m",
                "body_left_estimated_m",
                "truncated",
                "position_valid",
                "inference_ms",
                "raw_x1",
                "raw_y1",
                "raw_x2",
                "raw_y2",
                "rounded_x1",
                "rounded_y1",
                "rounded_x2",
                "rounded_y2",
                "bbox_width_px",
                "bbox_height_px",
                "confidence",
                "expected_bbox_width_px",
                "bbox_width_error_px",
            ]

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            while (
                time.monotonic() - start_time < args.duration
                and processed_frames < args.max_frames
            ):

                snapshot = frame_buffer.wait_for_newer(
                    last_sequence,
                    timeout=2.0,
                )

                if snapshot is None:
                    continue

                last_sequence = snapshot.sequence

                poses, pose_received_at = (
                    pose_buffer.snapshot()
                )

                if not poses:
                    missing_pose_frames += 1
                    continue

                if (
                    pose_received_at is None
                    or time.monotonic() - pose_received_at > 2.0
                ):
                    stale_pose_frames += 1
                    continue

                inference_start = time.perf_counter()

                result = model.predict(
                    source=snapshot.frame,
                    imgsz=args.imgsz,
                    conf=args.confidence,
                    device="cpu",
                    verbose=False,
                )[0]

                inference_ms = (
                    time.perf_counter() - inference_start
                ) * 1000.0

                inference_times.append(inference_ms)

                perception = adapter.process(result)

                processed_frames += 1

                selected = {}

                for detection in perception.detections:

                    colour = detection.colour

                    if colour not in EXPECTED_OBJECTS:
                        continue

                    previous = selected.get(colour)

                    if (
                        previous is None
                        or detection.area_px > previous.area_px
                    ):
                        selected[colour] = detection

                for colour, detection in selected.items():

                    counts = detection_counts[colour]

                    counts["total"] += 1

                    if detection.truncated:
                        counts["truncated"] += 1
                    else:
                        counts["valid"] += 1

                    ground_truth = ground_truth_for_object(
                        colour,
                        poses,
                    )

                    estimated = detection_to_camera_position(
                        detection
                    )

                    body = camera_position_to_body_position(
                        estimated
                    )

                    bearing_error = (
                        detection.bearing_deg
                        - ground_truth["bearing_deg"]
                    )

                    bearing_error = (
                        bearing_error + 180.0
                    ) % 360.0 - 180.0

                    # Truncated detections remain in the CSV,
                    # but are excluded from bearing accuracy.
                    if not detection.truncated:

                        bearing_errors[colour].append(
                            bearing_error
                        )

                        counts["bearing_evaluated"] += 1

                    distance_estimated = detection.distance_m
                    distance_ground_truth = None
                    distance_error = None

                    if (
                        detection.distance_valid
                        and not detection.truncated
                    ):

                        if colour == "red_cube":
                            distance_ground_truth = (
                                ground_truth["front_face_depth_m"]
                            )

                        elif colour == "blue_cylinder":
                            distance_ground_truth = (
                                ground_truth["horizontal_range_m"]
                            )

                        if distance_ground_truth is not None:

                            distance_error = (
                                distance_estimated
                                - distance_ground_truth
                            )

                            distance_errors[colour].append(
                                distance_error
                            )

                            counts["distance_evaluated"] += 1

                    raw_metadata = raw_yolo_box_metadata(
                        result,
                        detection,
                    )

                    expected_width = None

                    if colour == "blue_cylinder":
                        expected_width = (
                            expected_cylinder_bbox_width(
                                ground_truth,
                                adapter.calibration,
                            )
                        )

                    actual_width = detection.bounding_box[2]

                    row = {
                        "frame": processed_frames,
                        "sequence": snapshot.sequence,
                        "colour": colour,
                        "bearing_estimated_deg": detection.bearing_deg,
                        "bearing_ground_truth_deg": ground_truth["bearing_deg"],
                        "bearing_error_deg": (
                            bearing_error
                            if not detection.truncated
                            else None
                        ),
                        "distance_type": (
                            detection.distance_type.value
                            if detection.distance_type
                            else None
                        ),
                        "distance_estimated_m": distance_estimated,
                        "distance_ground_truth_m": distance_ground_truth,
                        "distance_error_m": distance_error,
                        "camera_forward_estimated_m": estimated.forward_m,
                        "camera_left_estimated_m": estimated.left_m,
                        "body_forward_estimated_m": body.forward_m,
                        "body_left_estimated_m": body.left_m,
                        "truncated": detection.truncated,
                        "position_valid": estimated.position_valid,
                        "inference_ms": inference_ms,
                        **raw_metadata,
                        "bbox_width_px": actual_width,
                        "bbox_height_px": detection.bounding_box[3],
                        "expected_bbox_width_px": expected_width,
                        "bbox_width_error_px": (
                            actual_width - expected_width
                            if expected_width is not None
                            else None
                        ),
                    }

                    rows.append(row)
                    writer.writerow(row)

                if processed_frames % 10 == 0:
                    print(
                        f"Frames: {processed_frames:3d} | "
                        f"Detections: {len(rows):3d} | "
                        f"Inference: {inference_ms:.1f} ms"
                    )

            csv_file.flush()

    finally:

        if camera_started:
            camera.stop()

        frame_buffer.close()

        if pose_subscribed:
            pose_node.unsubscribe(POSE_TOPIC)

    camera_stats = camera.get_statistics()

    summary = {
        "experiment": "M6.5.5_live_spatial_validation",
        "timestamp": timestamp,
        "model": str(args.model),
        "duration_requested_s": args.duration,
        "frames_processed": processed_frames,
        "detection_rows": len(rows),
        "camera_statistics": camera_stats,
        "pose_messages_received": pose_buffer.messages_received,
        "missing_pose_frames": missing_pose_frames,
        "stale_pose_frames": stale_pose_frames,

        "warmup_ms": warmup_ms,

        "inference_ms": {
            "sample_count": len(inference_times),
            "mean": (
                statistics.mean(inference_times)
                if inference_times else None
            ),
            "median": (
                statistics.median(inference_times)
                if inference_times else None
            ),
            "p95": percentile(inference_times, 95),
            "maximum": (
                max(inference_times)
                if inference_times else None
            ),
        },

        "detection_counts": detection_counts,

        "bearing_errors_deg": {
            colour: calculate_statistics(values)
            for colour, values in bearing_errors.items()
        },

        "distance_errors_m": {
            colour: calculate_statistics(values)
            for colour, values in distance_errors.items()
        },

        "measurement_definitions": {
            "red_cube": (
                "Optical-axis depth compared with the "
                "camera-relative front-face depth."
            ),
            "blue_cylinder": (
                "Horizontal range compared with the "
                "camera-relative cylinder-axis range."
            ),
            "green_wall": (
                "Bearing only. No distance comparison."
            ),
            "bearing_accuracy": (
                "Truncated detections are excluded."
            ),
            "inference_timing": (
                "One warm-up inference excluded from measured "
                "inference statistics."
            ),
        },
    }

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n===== VALIDATION SUMMARY =====")

    print("Frames processed:", processed_frames)
    print("Detection rows:", len(rows))

    print(
        "Camera frames received:",
        camera_stats["frames_received"],
    )

    print(
        "Camera frames rejected:",
        camera_stats["frames_rejected"],
    )

    print("\nDetection counts:")

    for colour, counts in detection_counts.items():
        print(
            f"  {colour:16s} "
            f"total={counts['total']:3d} "
            f"valid={counts['valid']:3d} "
            f"truncated={counts['truncated']:3d}"
        )

    print("\nBearing MAE (non-truncated detections):")

    for colour, values in bearing_errors.items():
        stats = calculate_statistics(values)

        print(
            f"  {colour:16s} "
            f"{stats['mae'] if stats['mae'] is not None else 'N/A'}"
        )

    print("\nDistance MAE:")

    for colour, values in distance_errors.items():
        stats = calculate_statistics(values)

        print(
            f"  {colour:16s} "
            f"{stats['mae'] if stats['mae'] is not None else 'N/A'}"
        )

    print("\nInference timing (warm-up excluded):")
    print("Warm-up:", warmup_ms)
    print("Mean:", summary["inference_ms"]["mean"])
    print("Median:", summary["inference_ms"]["median"])
    print("P95:", summary["inference_ms"]["p95"])
    print("Maximum:", summary["inference_ms"]["maximum"])

    print("\nResults saved:")
    print(csv_path)
    print(summary_path)


if __name__ == "__main__":
    main()

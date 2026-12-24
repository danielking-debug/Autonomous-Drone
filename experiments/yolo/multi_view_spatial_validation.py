"""M6.5.7 multi-view spatial validation of YOLO depth estimation."""

import sys
import argparse
import csv
import json
import math
import statistics
import subprocess
import threading
import time

from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from ultralytics import YOLO

from camera.frame_buffer import LatestFrameBuffer
from camera.gazebo_subscriber import GazeboCameraSubscriber

from perception.spatial import (
    detection_to_camera_position,
    camera_position_to_body_position,
)

from perception.yolo_adapter import YOLOPerceptionAdapter

from experiments.yolo.live_spatial_validation import (
    EXPECTED_OBJECTS,
    DRONE_MODEL_NAME,
    POSE_TOPIC,
    camera_world_pose,
    quaternion_rotation_matrix,
    ground_truth_for_object,
    calculate_statistics,
    percentile,
    raw_yolo_box_metadata,
)

import gz.transport
from gz.msgs.pose_v_pb2 import Pose_V


DEFAULT_MODEL = (
    PROJECT_ROOT
    / "runs/detect/experiments/yolo/training/"
    "polygon_corrected_10_epochs/weights/best.pt"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiments/yolo/results/multi_view_spatial"
)

WORLD = "automou_obstacles"
SET_POSE_SERVICE = f"/world/{WORLD}/set_pose"

POSITION_TOLERANCE_M = 0.03
QUATERNION_TOLERANCE = 0.02

# Camera calibration from the Gazebo camera.
CAMERA_FX = 539.9363327026367
CAMERA_FY = 539.9363708496094
CAMERA_CX = 640.0
CAMERA_CY = 480.0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 960

VISIBILITY_NEAR_PLANE_M = 0.10

# Obstacle dimensions in metres.
OBSTACLE_DIMENSIONS = {
    "red_cube": (1.0, 1.0, 1.0),
    "blue_cylinder": (0.35, 1.0),
    "green_wall": (0.3, 4.0, 2.0),
}

# Surface sampling resolution.
BOX_SURFACE_SPACING_M = 0.10
CYLINDER_ANGULAR_SAMPLES = 128
CYLINDER_HEIGHT_SAMPLES = 11
CYLINDER_RADIAL_SAMPLES = 7


EXPECTED_VIEWPOINTS = [
    {
        "name": "A",
        "position": (0.50, -0.625, -0.013),
        "yaw_deg": -51.3,
        "nominal_distance_m": 5.60,
        "series": "distance",
    },
    {
        "name": "B",
        "position": (1.25, -1.5625, -0.013),
        "yaw_deg": -51.3,
        "nominal_distance_m": 4.40,
        "series": "distance_and_angle",
    },
    {
        "name": "C",
        "position": (2.00, -2.50, -0.013),
        "yaw_deg": -51.3,
        "nominal_distance_m": 3.20,
        "series": "distance",
    },
    {
        "name": "D",
        "position": (2.75, -3.4375, -0.013),
        "yaw_deg": -51.3,
        "nominal_distance_m": 2.00,
        "series": "distance",
    },
    {
        "name": "E",
        "position": (0.69, -2.10, -0.013),
        "yaw_deg": -41.3,
        "nominal_distance_m": 4.40,
        "series": "angle",
    },
    {
        "name": "F",
        "position": (1.89, -1.14, -0.013),
        "yaw_deg": -61.3,
        "nominal_distance_m": 4.40,
        "series": "angle",
    },
]


def box_surface_points(colour, obstacle):
    """Generate sampled surface points for a rectangular obstacle."""

    dimensions = OBSTACLE_DIMENSIONS[colour]

    half_dimensions = np.asarray(
        dimensions,
        dtype=float,
    ) / 2.0

    axes = []

    for dimension in dimensions:
        count = max(
            2,
            int(
                math.ceil(
                    dimension / BOX_SURFACE_SPACING_M
                )
            ) + 1,
        )

        axes.append(
            np.linspace(
                -dimension / 2.0,
                dimension / 2.0,
                count,
            )
        )

    local_points = []

    # Sample all six faces.
    for axis_index in range(3):
        other_axes = [
            index
            for index in range(3)
            if index != axis_index
        ]

        for sign in (-1.0, 1.0):
            first_grid, second_grid = np.meshgrid(
                axes[other_axes[0]],
                axes[other_axes[1]],
            )

            face_points = np.zeros(
                (first_grid.size, 3),
                dtype=float,
            )

            face_points[:, axis_index] = (
                sign * half_dimensions[axis_index]
            )

            face_points[:, other_axes[0]] = (
                first_grid.ravel()
            )

            face_points[:, other_axes[1]] = (
                second_grid.ravel()
            )

            local_points.extend(face_points)

    local_points = np.asarray(
        local_points,
        dtype=float,
    )

    rotation = quaternion_rotation_matrix(
        obstacle["quaternion"]
    )

    world_points = (
        rotation @ local_points.T
    ).T

    return world_points + obstacle["position"]


def cylinder_surface_points(obstacle):
    """Generate sampled surface points for the blue cylinder."""

    radius, height = OBSTACLE_DIMENSIONS["blue_cylinder"]

    angles = np.linspace(
        0.0,
        2.0 * math.pi,
        CYLINDER_ANGULAR_SAMPLES,
        endpoint=False,
    )

    heights = np.linspace(
        -height / 2.0,
        height / 2.0,
        CYLINDER_HEIGHT_SAMPLES,
    )

    local_points = []

    # Curved cylinder surface.
    for z in heights:
        for angle in angles:
            local_points.append((
                radius * math.cos(angle),
                radius * math.sin(angle),
                z,
            ))

    # Sample both circular end faces.
    radial_values = np.linspace(
        0.0,
        radius,
        CYLINDER_RADIAL_SAMPLES,
    )

    for z in (-height / 2.0, height / 2.0):
        for radial in radial_values:
            for angle in angles:
                local_points.append((
                    radial * math.cos(angle),
                    radial * math.sin(angle),
                    z,
                ))

    local_points = np.asarray(
        local_points,
        dtype=float,
    )

    rotation = quaternion_rotation_matrix(
        obstacle["quaternion"]
    )

    world_points = (
        rotation @ local_points.T
    ).T

    return world_points + obstacle["position"]


def obstacle_surface_points(colour, obstacle):
    """Generate representative obstacle surface points in world coordinates."""

    if colour in ("red_cube", "green_wall"):
        return box_surface_points(
            colour,
            obstacle,
        )

    if colour == "blue_cylinder":
        return cylinder_surface_points(obstacle)

    raise ValueError(
        f"Unknown obstacle type: {colour}"
    )


def classify_object_visibility(colour, poses):
    """
    Classify obstacle visibility in the camera image.

    Returns:
        visibility: fully_visible, partially_visible,
                    not_visible, or unknown
        visibility_fraction: approximate visible sample fraction
    """

    try:
        camera_position, camera_quaternion = (
            camera_world_pose(poses)
        )

        obstacle = poses[colour]

        world_points = obstacle_surface_points(
            colour,
            obstacle,
        )

        camera_rotation = quaternion_rotation_matrix(
            camera_quaternion
        )

        # Transform world points into camera coordinates.
        #
        # Camera coordinate convention:
        # X = forward
        # Y = left
        # Z = up

        camera_points = (
            camera_rotation.T
            @ (world_points - camera_position).T
        ).T

        forward = camera_points[:, 0]
        left = camera_points[:, 1]
        up = camera_points[:, 2]

        in_front = (
            forward > VISIBILITY_NEAR_PLANE_M
        )

        if not np.any(in_front):
            return "not_visible", 0.0

        visible_forward = forward[in_front]
        visible_left = left[in_front]
        visible_up = up[in_front]

        # Projection into image coordinates.
        #
        # U increases to the right.
        # V increases downward.
        #
        # Since camera Y points left:
        # U = cx - fx * Y/X
        #
        # Since camera Z points up:
        # V = cy - fy * Z/X

        image_u = (
            CAMERA_CX
            - CAMERA_FX * visible_left / visible_forward
        )

        image_v = (
            CAMERA_CY
            - CAMERA_FY * visible_up / visible_forward
        )

        inside_image = (
            (image_u >= 0.0)
            & (image_u < CAMERA_WIDTH)
            & (image_v >= 0.0)
            & (image_v < CAMERA_HEIGHT)
        )

        visible_sample_count = int(
            np.count_nonzero(inside_image)
        )

        total_sample_count = len(world_points)

        visibility_fraction = (
            visible_sample_count / total_sample_count
            if total_sample_count
            else 0.0
        )

        if visible_sample_count == 0:
            return "not_visible", visibility_fraction

        all_points_in_front = bool(
            np.all(in_front)
        )

        fully_inside_image = bool(
            np.all(inside_image)
            and len(visible_forward) == total_sample_count
        )

        if all_points_in_front and fully_inside_image:
            return "fully_visible", visibility_fraction

        return "partially_visible", visibility_fraction

    except (
        KeyError,
        ValueError,
        IndexError,
        FloatingPointError,
        TypeError,
    ):
        return "unknown", None


class GazeboPoseBuffer:
    """Thread-safe Gazebo pose storage with update synchronization."""

    def __init__(self):
        self.condition = threading.Condition()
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

        with self.condition:
            self.poses = poses
            self.received_at = time.monotonic()
            self.messages_received += 1
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            if not self.poses:
                return None, None

            return (
                {
                    name: {
                        "position": data["position"].copy(),
                        "quaternion": data["quaternion"].copy(),
                    }
                    for name, data in self.poses.items()
                },
                self.received_at,
            )

    def message_count(self):
        """Read the pose-message counter safely."""
        with self.condition:
            return self.messages_received

    def wait_for_target(
        self,
        target_position,
        target_quaternion,
        previous_message_count,
        timeout=15.0,
    ):
        """Wait for a fresh pose message confirming the requested pose."""

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            with self.condition:
                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    break

                self.condition.wait_for(
                    lambda: (
                        self.messages_received > previous_message_count
                    ),
                    timeout=remaining,
                )

                if self.messages_received <= previous_message_count:
                    break

                previous_message_count = self.messages_received

                actual = self.poses.get(DRONE_MODEL_NAME)

                if actual is None:
                    continue

                position_error = np.linalg.norm(
                    actual["position"] - target_position
                )

                actual_q = actual["quaternion"]

                quaternion_error = min(
                    np.linalg.norm(actual_q - target_quaternion),
                    np.linalg.norm(actual_q + target_quaternion),
                )

                if (
                    position_error <= POSITION_TOLERANCE_M
                    and quaternion_error <= QUATERNION_TOLERANCE
                ):
                    return True, position_error, quaternion_error

        return False, None, None


def quaternion_from_yaw(yaw_deg):
    """Create an x,y,z,w quaternion for a world-frame yaw."""

    yaw = math.radians(yaw_deg)

    return np.array(
        [
            0.0,
            0.0,
            math.sin(yaw / 2.0),
            math.cos(yaw / 2.0),
        ],
        dtype=float,
    )


def compare_drone_pose(reference_pose, current_pose):
    """Measure drone movement relative to its verified viewpoint pose."""

    position_error = np.linalg.norm(
        current_pose["position"] - reference_pose["position"]
    )

    reference_q = reference_pose["quaternion"]
    current_q = current_pose["quaternion"]

    quaternion_error = min(
        np.linalg.norm(current_q - reference_q),
        np.linalg.norm(current_q + reference_q),
    )

    stationary = (
        position_error <= POSITION_TOLERANCE_M
        and quaternion_error <= QUATERNION_TOLERANCE
    )

    return stationary, position_error, quaternion_error


def set_model_pose(position, quaternion):
    """Request a Gazebo model pose and require explicit confirmation."""

    x, y, z = position
    qx, qy, qz, qw = quaternion

    request = (
        f'name: "{DRONE_MODEL_NAME}" '
        f'position {{ x: {x} y: {y} z: {z} }} '
        f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }}'
    )

    command = [
        "gz",
        "service",
        "-s",
        SET_POSE_SERVICE,
        "--reqtype",
        "gz.msgs.Pose",
        "--reptype",
        "gz.msgs.Boolean",
        "--timeout",
        "3000",
        "--req",
        request,
    ]

    last_error = None

    for attempt in range(1, 4):
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"Gazebo set_pose failed: "
                    f"returncode={result.returncode}, "
                    f"stdout={result.stdout!r}, "
                    f"stderr={result.stderr!r}"
                )

            if "data: true" not in result.stdout:
                raise RuntimeError(
                    f"Gazebo did not confirm pose: "
                    f"{result.stdout!r}"
                )

            return

        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            last_error = exc

            print(
                f"Pose request attempt {attempt}/3 failed: {exc}"
            )

            if attempt < 3:
                time.sleep(1)

    raise RuntimeError(
        f"Gazebo pose request failed: {last_error}"
    ) from last_error


def select_detections(perception):
    """Select the largest detection for each expected object."""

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

    return selected


def calculate_viewpoint_summary(rows):
    """Calculate visibility-aware detection and accuracy metrics."""

    summary = {}

    for colour in EXPECTED_OBJECTS:
        object_rows = [
            row for row in rows
            if row["colour"] == colour
        ]

        fully_visible = [
            row for row in object_rows
            if row["visibility"] == "fully_visible"
        ]

        partially_visible = [
            row for row in object_rows
            if row["visibility"] == "partially_visible"
        ]

        not_visible = [
            row for row in object_rows
            if row["visibility"] == "not_visible"
        ]

        unknown = [
            row for row in object_rows
            if row["visibility"] == "unknown"
        ]

        raw_detected = [
            row for row in object_rows
            if row["detected"]
        ]

        detected = [
            row for row in fully_visible
            if row["detected"]
        ]

        partial_detections = [
            row for row in partially_visible
            if row["detected"]
        ]

        valid = [
            row for row in detected
            if not row["truncated"]
        ]

        bearing_errors = [
            row["bearing_error_deg"]
            for row in valid
            if row["bearing_error_deg"] is not None
        ]

        distance_errors = [
            row["distance_error_m"]
            for row in valid
            if row["distance_error_m"] is not None
        ]

        visibility_fractions = [
            row["visibility_fraction"]
            for row in object_rows
            if row["visibility_fraction"] is not None
        ]

        summary[colour] = {
            "expected_frames": len(object_rows),
            "fully_visible_frames": len(fully_visible),
            "partially_visible_frames": len(partially_visible),
            "not_visible_frames": len(not_visible),
            "unknown_visibility_frames": len(unknown),
            "raw_detected_frames": len(raw_detected),
            "detected_frames": len(detected),
            "partial_detections": len(partial_detections),
            "valid_frames": len(valid),
            "truncated_frames": sum(
                row["truncated"]
                for row in detected
            ),
            "detection_rate": (
                len(detected) / len(fully_visible)
                if fully_visible else None
            ),
            "valid_detection_rate": (
                len(valid) / len(fully_visible)
                if fully_visible else None
            ),
            "mean_visibility_fraction": (
                statistics.mean(visibility_fractions)
                if visibility_fractions else None
            ),
            "bearing_error_deg": calculate_statistics(
                bearing_errors
            ),
            "distance_error_m": calculate_statistics(
                distance_errors
            ),
        }

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="M6.5.7 multi-view spatial validation."
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--frames-per-view",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        choices=[256, 320, 416, 640],
        default=416,
    )

    parser.add_argument(
        "--threads",
        type=int,
        choices=[1, 2],
        default=2,
    )

    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--frame-timeout",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--views",
        nargs="+",
        choices=[view["name"] for view in EXPECTED_VIEWPOINTS],
        default=["A", "B", "C", "D", "E", "F"],
    )

    args = parser.parse_args()

    if args.frames_per_view < 1:
        parser.error("--frames-per-view must be positive.")

    if args.confidence <= 0 or args.confidence >= 1:
        parser.error("--confidence must be between 0 and 1.")

    if args.settle_seconds < 0:
        parser.error("--settle-seconds cannot be negative.")

    if args.frame_timeout <= 0:
        parser.error("--frame-timeout must be positive.")

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    selected_viewpoints = [
        view for view in EXPECTED_VIEWPOINTS
        if view["name"] in args.views
    ]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = OUTPUT_ROOT / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)

    diagnostic_frames_dir = output_dir / "diagnostic_frames"
    diagnostic_frames_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "per_frame.csv"
    summary_path = output_dir / "summary.json"
    viewpoint_csv_path = output_dir / "viewpoint_summary.csv"

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)

    print("\n========== M6.5.7 MULTI-VIEW VALIDATION ==========")
    print("Model:", args.model)
    print("Confidence:", args.confidence)
    print("Image size:", args.imgsz)
    print("Frames per viewpoint:", args.frames_per_view)
    print("Selected viewpoints:", len(selected_viewpoints))
    print("Position tolerance:", POSITION_TOLERANCE_M, "m")
    print("Quaternion tolerance:", QUATERNION_TOLERANCE)
    print("Output:", output_dir)

    print(
        "Visibility sampling:",
        "box spacing =", BOX_SURFACE_SPACING_M,
        "m, cylinder angular samples =",
        CYLINDER_ANGULAR_SAMPLES,
    )

    if "D" in args.views:
        print("D diagnostic images:", diagnostic_frames_dir)

    print("\nLoading YOLO model...")

    model = YOLO(str(args.model))

    names = model.names

    class_names = (
        list(names.values())
        if isinstance(names, dict)
        else list(names)
    )

    missing_classes = (
        set(EXPECTED_OBJECTS) - set(class_names)
    )

    if missing_classes:
        raise RuntimeError(
            f"Model is missing required classes: {missing_classes}"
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

    all_rows = []
    inference_times = []
    viewpoint_summaries = []

    processed_frames = 0
    camera_frames_attempted = 0
    missing_pose_frames = 0
    stale_pose_frames = 0
    moving_pose_frames = 0

    maximum_position_deviation_m = 0.0
    maximum_quaternion_deviation = 0.0

    warmup_ms = None

    try:
        pose_subscribed = pose_node.subscribe(
            Pose_V,
            POSE_TOPIC,
            pose_buffer.callback,
        )

        if pose_subscribed is False:
            raise RuntimeError(
                f"Failed to subscribe to {POSE_TOPIC}"
            )

        print("\nWaiting for Gazebo pose information...")

        deadline = time.monotonic() + 15.0

        while time.monotonic() < deadline:
            poses, received_at = pose_buffer.snapshot()

            if (
                poses is not None
                and received_at is not None
                and DRONE_MODEL_NAME in poses
                and "camera_link" in poses
                and all(
                    colour in poses
                    for colour in EXPECTED_OBJECTS
                )
            ):
                break

            time.sleep(0.1)

        else:
            raise RuntimeError(
                "Timed out waiting for required Gazebo poses."
            )

        print("Gazebo poses available.")

        camera.start()
        camera_started = True

        print("Waiting for first camera frame...")

        initial_frame = frame_buffer.wait_for_newer(
            0,
            timeout=15.0,
        )

        if initial_frame is None:
            raise RuntimeError(
                "No camera frame received."
            )

        print("Warming up YOLO...")

        warmup_start = time.perf_counter()

        model.predict(
            source=initial_frame.frame,
            imgsz=args.imgsz,
            conf=args.confidence,
            device="cpu",
            verbose=False,
        )

        warmup_ms = (
            time.perf_counter() - warmup_start
        ) * 1000.0

        print(f"Warm-up: {warmup_ms:.2f} ms")

        fieldnames = [
            "viewpoint",
            "series",
            "nominal_distance_m",
            "target_x",
            "target_y",
            "target_z",
            "target_yaw_deg",
            "actual_x",
            "actual_y",
            "actual_z",
            "actual_qx",
            "actual_qy",
            "actual_qz",
            "actual_qw",
            "frame",
            "camera_sequence",
            "camera_age_ms",
            "colour",
            "visibility",
            "visibility_fraction",
            "detected",
            "truncated",
            "position_valid",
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
            "bbox_x",
            "bbox_y",
            "bbox_width_px",
            "bbox_height_px",
            "confidence",
            "inference_ms",
        ]

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for viewpoint_index, viewpoint in enumerate(
                selected_viewpoints,
                start=1,
            ):
                name = viewpoint["name"]

                target_position = np.array(
                    viewpoint["position"],
                    dtype=float,
                )

                target_quaternion = quaternion_from_yaw(
                    viewpoint["yaw_deg"]
                )

                print("\n----------------------------------------")
                print(
                    f"VIEWPOINT {viewpoint_index}/"
                    f"{len(selected_viewpoints)}: {name}"
                )

                print("Position:", target_position.tolist())
                print("Yaw:", viewpoint["yaw_deg"])
                print(
                    "Nominal distance:",
                    viewpoint["nominal_distance_m"],
                )

                previous_message_count = pose_buffer.message_count()

                set_model_pose(
                    target_position,
                    target_quaternion,
                )

                confirmed, position_error, quaternion_error = (
                    pose_buffer.wait_for_target(
                        target_position,
                        target_quaternion,
                        previous_message_count,
                        timeout=15.0,
                    )
                )

                if not confirmed:
                    raise RuntimeError(
                        f"Gazebo did not reach viewpoint {name}."
                    )

                print(
                    f"Pose verified. "
                    f"Position error: {position_error:.4f} m, "
                    f"quaternion error: {quaternion_error:.5f}"
                )

                time.sleep(args.settle_seconds)

                poses, pose_received_at = pose_buffer.snapshot()

                if poses is None or pose_received_at is None:
                    raise RuntimeError(
                        "Gazebo pose information disappeared."
                    )

                if time.monotonic() - pose_received_at > 2.0:
                    stale_pose_frames += 1
                    raise RuntimeError(
                        f"Pose information became stale at viewpoint {name}."
                    )

                if DRONE_MODEL_NAME not in poses:
                    raise RuntimeError(
                        "Drone pose missing after viewpoint settling."
                    )

                actual_pose = poses[DRONE_MODEL_NAME]

                last_sequence = frame_buffer.sequence

                viewpoint_rows = []
                viewpoint_inference_times = []

                viewpoint_attempted = 0
                viewpoint_missing_pose = 0
                viewpoint_stale_pose = 0
                viewpoint_moving_pose = 0

                viewpoint_max_position_deviation = 0.0
                viewpoint_max_quaternion_deviation = 0.0

                frame_index = 0

                print("Collecting frames...")

                viewpoint_deadline = (
                    time.monotonic()
                    + max(
                        120.0,
                        args.frames_per_view * args.frame_timeout,
                    )
                )

                while frame_index < args.frames_per_view:

                    if time.monotonic() >= viewpoint_deadline:
                        raise RuntimeError(
                            f"Timed out collecting valid frames "
                            f"at viewpoint {name}. "
                            f"Processed {frame_index}/"
                            f"{args.frames_per_view}; "
                            f"camera frames attempted: "
                            f"{viewpoint_attempted}; "
                            f"moving-pose frames rejected: "
                            f"{viewpoint_moving_pose}."
                        )

                    snapshot = frame_buffer.wait_for_newer(
                        last_sequence,
                        timeout=args.frame_timeout,
                    )

                    if snapshot is None:
                        continue

                    last_sequence = snapshot.sequence

                    viewpoint_attempted += 1
                    camera_frames_attempted += 1

                    current_poses, current_pose_time = (
                        pose_buffer.snapshot()
                    )

                    if (
                        current_poses is None
                        or current_pose_time is None
                    ):
                        missing_pose_frames += 1
                        viewpoint_missing_pose += 1
                        continue

                    if time.monotonic() - current_pose_time > 2.0:
                        stale_pose_frames += 1
                        viewpoint_stale_pose += 1
                        continue

                    current_drone_pose = current_poses.get(
                        DRONE_MODEL_NAME
                    )

                    if current_drone_pose is None:
                        missing_pose_frames += 1
                        viewpoint_missing_pose += 1
                        continue

                    stationary, position_deviation, quaternion_deviation = (
                        compare_drone_pose(
                            actual_pose,
                            current_drone_pose,
                        )
                    )

                    viewpoint_max_position_deviation = max(
                        viewpoint_max_position_deviation,
                        float(position_deviation),
                    )

                    viewpoint_max_quaternion_deviation = max(
                        viewpoint_max_quaternion_deviation,
                        float(quaternion_deviation),
                    )

                    maximum_position_deviation_m = max(
                        maximum_position_deviation_m,
                        float(position_deviation),
                    )

                    maximum_quaternion_deviation = max(
                        maximum_quaternion_deviation,
                        float(quaternion_deviation),
                    )

                    if not stationary:
                        moving_pose_frames += 1
                        viewpoint_moving_pose += 1
                        continue

                    next_frame_index = frame_index + 1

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
                    viewpoint_inference_times.append(inference_ms)

                    raw_box_count = (
                        len(result.boxes)
                        if result.boxes is not None
                        else 0
                    )

                    perception = adapter.process(result)
                    selected = select_detections(perception)

                    if name == "D":
                        frame_filename = (
                            f"D_frame_{next_frame_index:02d}_"
                            f"seq_{snapshot.sequence}.jpg"
                        )

                        frame_path = (
                            diagnostic_frames_dir / frame_filename
                        )

                        image_saved = cv2.imwrite(
                            str(frame_path),
                            snapshot.frame,
                        )

                        print(
                            f"\n[DIAGNOSTIC] Viewpoint D "
                            f"frame {next_frame_index}:"
                        )

                        print(
                            "  Camera sequence:",
                            snapshot.sequence,
                        )

                        print(
                            "  Raw YOLO boxes:",
                            raw_box_count,
                        )

                        print(
                            "  Adapter detections:",
                            len(perception.detections),
                        )

                        print(
                            "  Selected detections:",
                            len(selected),
                        )

                        print(
                            "  Image saved:",
                            image_saved,
                        )

                        print(
                            "  Image path:",
                            frame_path,
                        )

                        for detection in perception.detections:
                            metadata = raw_yolo_box_metadata(
                                result,
                                detection,
                            )

                            print(
                                f"    {detection.colour}: "
                                f"confidence="
                                f"{metadata.get('confidence')}, "
                                f"bbox={detection.bounding_box}"
                            )

                        for colour in EXPECTED_OBJECTS:
                            if colour not in selected:
                                print(
                                    f"    {colour}: NOT SELECTED"
                                )

                    frame_index = next_frame_index
                    processed_frames += 1

                    camera_age_ms = (
                        time.monotonic() - snapshot.received_at
                    ) * 1000.0

                    for colour in EXPECTED_OBJECTS:
                        detection = selected.get(colour)

                        ground_truth = ground_truth_for_object(
                            colour,
                            current_poses,
                        )

                        visibility, visibility_fraction = (
                            classify_object_visibility(
                                colour,
                                current_poses,
                            )
                        )

                        row = {
                            "viewpoint": name,
                            "series": viewpoint["series"],
                            "nominal_distance_m": (
                                viewpoint["nominal_distance_m"]
                            ),
                            "target_x": target_position[0],
                            "target_y": target_position[1],
                            "target_z": target_position[2],
                            "target_yaw_deg": viewpoint["yaw_deg"],
                            "actual_x": actual_pose["position"][0],
                            "actual_y": actual_pose["position"][1],
                            "actual_z": actual_pose["position"][2],
                            "actual_qx": actual_pose["quaternion"][0],
                            "actual_qy": actual_pose["quaternion"][1],
                            "actual_qz": actual_pose["quaternion"][2],
                            "actual_qw": actual_pose["quaternion"][3],
                            "frame": frame_index,
                            "camera_sequence": snapshot.sequence,
                            "camera_age_ms": camera_age_ms,
                            "colour": colour,
                            "visibility": visibility,
                            "visibility_fraction": visibility_fraction,
                            "detected": detection is not None,
                            "truncated": (
                                detection.truncated
                                if detection is not None
                                else False
                            ),
                            "position_valid": False,
                            "bearing_estimated_deg": None,
                            "bearing_ground_truth_deg": (
                                ground_truth["bearing_deg"]
                            ),
                            "bearing_error_deg": None,
                            "distance_type": None,
                            "distance_estimated_m": None,
                            "distance_ground_truth_m": None,
                            "distance_error_m": None,
                            "camera_forward_estimated_m": None,
                            "camera_left_estimated_m": None,
                            "body_forward_estimated_m": None,
                            "body_left_estimated_m": None,
                            "bbox_x": None,
                            "bbox_y": None,
                            "bbox_width_px": None,
                            "bbox_height_px": None,
                            "confidence": None,
                            "inference_ms": inference_ms,
                        }

                        if detection is not None:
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

                            row.update({
                                "position_valid": (
                                    estimated.position_valid
                                ),
                                "bearing_estimated_deg": (
                                    detection.bearing_deg
                                ),
                                "bbox_x": detection.bounding_box[0],
                                "bbox_y": detection.bounding_box[1],
                                "bbox_width_px": (
                                    detection.bounding_box[2]
                                ),
                                "bbox_height_px": (
                                    detection.bounding_box[3]
                                ),
                            })

                            # Spatial accuracy is evaluated only
                            # when the complete object is geometrically
                            # visible inside the camera image.
                            if (
                                not detection.truncated
                                and visibility == "fully_visible"
                            ):
                                row["bearing_error_deg"] = (
                                    bearing_error
                                )

                                if detection.distance_valid:
                                    if colour == "red_cube":
                                        distance_gt = (
                                            ground_truth[
                                                "front_face_depth_m"
                                            ]
                                        )

                                    elif colour == "blue_cylinder":
                                        distance_gt = (
                                            ground_truth[
                                                "horizontal_range_m"
                                            ]
                                        )

                                    else:
                                        distance_gt = None

                                    if distance_gt is not None:
                                        row.update({
                                            "distance_type": (
                                                detection.distance_type.value
                                                if detection.distance_type
                                                else None
                                            ),
                                            "distance_estimated_m": (
                                                detection.distance_m
                                            ),
                                            "distance_ground_truth_m": (
                                                distance_gt
                                            ),
                                            "distance_error_m": (
                                                detection.distance_m
                                                - distance_gt
                                            ),
                                        })

                            if estimated.position_valid:
                                row.update({
                                    "camera_forward_estimated_m": (
                                        estimated.forward_m
                                    ),
                                    "camera_left_estimated_m": (
                                        estimated.left_m
                                    ),
                                    "body_forward_estimated_m": (
                                        body.forward_m
                                    ),
                                    "body_left_estimated_m": (
                                        body.left_m
                                    ),
                                })

                            metadata = raw_yolo_box_metadata(
                                result,
                                detection,
                            )

                            row["confidence"] = metadata.get(
                                "confidence"
                            )

                        writer.writerow(row)

                        viewpoint_rows.append(row)
                        all_rows.append(row)

                    if frame_index % 10 == 0:
                        print(
                            f"  {name}: {frame_index}/"
                            f"{args.frames_per_view} valid frames | "
                            f"Inference: {inference_ms:.1f} ms"
                        )

                    csv_file.flush()

                view_summary = calculate_viewpoint_summary(
                    viewpoint_rows
                )

                viewpoint_summaries.append({
                    "viewpoint": name,
                    "series": viewpoint["series"],
                    "position": target_position.tolist(),
                    "yaw_deg": viewpoint["yaw_deg"],
                    "nominal_distance_m": (
                        viewpoint["nominal_distance_m"]
                    ),
                    "frames_processed": frame_index,
                    "frames_requested": args.frames_per_view,
                    "camera_frames_attempted": viewpoint_attempted,
                    "missing_pose_frames": viewpoint_missing_pose,
                    "stale_pose_frames": viewpoint_stale_pose,
                    "moving_pose_frames": viewpoint_moving_pose,
                    "maximum_position_deviation_m": (
                        viewpoint_max_position_deviation
                    ),
                    "maximum_quaternion_deviation": (
                        viewpoint_max_quaternion_deviation
                    ),
                    "inference_ms": {
                        "mean": (
                            statistics.mean(viewpoint_inference_times)
                            if viewpoint_inference_times
                            else None
                        ),
                        "median": (
                            statistics.median(viewpoint_inference_times)
                            if viewpoint_inference_times
                            else None
                        ),
                    },
                    "objects": view_summary,
                })

                red_stats = view_summary["red_cube"]

                print(f"\nViewpoint {name} complete:")

                print(
                    "  Valid frames:",
                    frame_index,
                    "/",
                    args.frames_per_view,
                )

                print(
                    "  Camera frames attempted:",
                    viewpoint_attempted,
                )

                print(
                    "  Frames skipped for missing pose:",
                    viewpoint_missing_pose,
                )

                print(
                    "  Frames skipped for stale pose:",
                    viewpoint_stale_pose,
                )

                print(
                    "  Frames rejected for drone movement:",
                    viewpoint_moving_pose,
                )

                print(
                    "  Maximum position deviation:",
                    f"{viewpoint_max_position_deviation:.6f} m",
                )

                print(
                    "  Maximum quaternion deviation:",
                    f"{viewpoint_max_quaternion_deviation:.6f}",
                )

                print(
                    "  Red cube fully visible:",
                    red_stats["fully_visible_frames"],
                    "/",
                    red_stats["expected_frames"],
                )

                print(
                    "  Red cube partially visible:",
                    red_stats["partially_visible_frames"],
                )

                print(
                    "  Red cube detections:",
                    red_stats["detected_frames"],
                    "/",
                    red_stats["fully_visible_frames"],
                )

                print(
                    "  Red cube depth MAE:",
                    red_stats["distance_error_m"]["mae"],
                )

                print(
                    "  Red cube bearing MAE:",
                    red_stats["bearing_error_deg"]["mae"],
                )

                print(
                    "  Red cube detection rate:",
                    red_stats["detection_rate"],
                )

    finally:
        if camera_started:
            camera.stop()

        frame_buffer.close()

        if pose_subscribed:
            pose_node.unsubscribe(POSE_TOPIC)

    camera_stats = camera.get_statistics()

    overall_summary = {}

    for colour in EXPECTED_OBJECTS:
        object_rows = [
            row for row in all_rows
            if row["colour"] == colour
        ]

        fully_visible = [
            row for row in object_rows
            if row["visibility"] == "fully_visible"
        ]

        partially_visible = [
            row for row in object_rows
            if row["visibility"] == "partially_visible"
        ]

        not_visible = [
            row for row in object_rows
            if row["visibility"] == "not_visible"
        ]

        unknown = [
            row for row in object_rows
            if row["visibility"] == "unknown"
        ]

        raw_detected = [
            row for row in object_rows
            if row["detected"]
        ]

        detected_rows = [
            row for row in fully_visible
            if row["detected"]
        ]

        partial_detections = [
            row for row in partially_visible
            if row["detected"]
        ]

        valid_rows = [
            row for row in detected_rows
            if not row["truncated"]
        ]

        bearing_errors = [
            row["bearing_error_deg"]
            for row in valid_rows
            if row["bearing_error_deg"] is not None
        ]

        distance_errors = [
            row["distance_error_m"]
            for row in valid_rows
            if row["distance_error_m"] is not None
        ]

        visibility_fractions = [
            row["visibility_fraction"]
            for row in object_rows
            if row["visibility_fraction"] is not None
        ]

        overall_summary[colour] = {
            "expected_frames": len(object_rows),
            "fully_visible_frames": len(fully_visible),
            "partially_visible_frames": len(partially_visible),
            "not_visible_frames": len(not_visible),
            "unknown_visibility_frames": len(unknown),
            "raw_detected_frames": len(raw_detected),
            "detected_frames": len(detected_rows),
            "partial_detections": len(partial_detections),
            "valid_frames": len(valid_rows),
            "truncated_frames": sum(
                row["truncated"]
                for row in detected_rows
            ),
            "detection_rate": (
                len(detected_rows) / len(fully_visible)
                if fully_visible else None
            ),
            "valid_detection_rate": (
                len(valid_rows) / len(fully_visible)
                if fully_visible else None
            ),
            "mean_visibility_fraction": (
                statistics.mean(visibility_fractions)
                if visibility_fractions else None
            ),
            "bearing_error_deg": calculate_statistics(
                bearing_errors
            ),
            "distance_error_m": calculate_statistics(
                distance_errors
            ),
        }

    summary = {
        "experiment": "M6.5.7_multi_view_spatial_validation",
        "timestamp": timestamp,
        "model": str(args.model),
        "confidence": args.confidence,
        "imgsz": args.imgsz,
        "threads": args.threads,
        "frames_per_view_requested": args.frames_per_view,
        "total_frames_requested": (
            args.frames_per_view * len(selected_viewpoints)
        ),
        "viewpoints": [
            {
                "name": view["name"],
                "position": list(view["position"]),
                "yaw_deg": view["yaw_deg"],
                "nominal_distance_m": view["nominal_distance_m"],
                "series": view["series"],
            }
            for view in selected_viewpoints
        ],
        "frames_processed": processed_frames,
        "camera_frames_attempted": camera_frames_attempted,
        "detection_rows": len(all_rows),
        "camera_statistics": camera_stats,
        "pose_messages_received": pose_buffer.message_count(),
        "missing_pose_frames": missing_pose_frames,
        "stale_pose_frames": stale_pose_frames,
        "moving_pose_frames": moving_pose_frames,
        "maximum_position_deviation_m": (
            maximum_position_deviation_m
        ),
        "maximum_quaternion_deviation": (
            maximum_quaternion_deviation
        ),
        "stationary_pose_tolerances": {
            "position_tolerance_m": POSITION_TOLERANCE_M,
            "quaternion_tolerance": QUATERNION_TOLERANCE,
        },
        "visibility_configuration": {
            "near_plane_m": VISIBILITY_NEAR_PLANE_M,
            "camera_fx": CAMERA_FX,
            "camera_fy": CAMERA_FY,
            "camera_cx": CAMERA_CX,
            "camera_cy": CAMERA_CY,
            "image_width": CAMERA_WIDTH,
            "image_height": CAMERA_HEIGHT,
            "box_surface_spacing_m": BOX_SURFACE_SPACING_M,
            "cylinder_angular_samples": CYLINDER_ANGULAR_SAMPLES,
            "cylinder_height_samples": CYLINDER_HEIGHT_SAMPLES,
            "cylinder_radial_samples": CYLINDER_RADIAL_SAMPLES,
        },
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
        "overall": overall_summary,
        "per_viewpoint": viewpoint_summaries,
        "measurement_definitions": {
            "red_cube": (
                "Height-based optical-axis depth compared with "
                "camera-relative front-face optical depth."
            ),
            "blue_cylinder": (
                "Horizontal range compared with camera-relative "
                "cylinder-axis range."
            ),
            "green_wall": "Bearing only.",
            "visibility": (
                "Obstacle surfaces are sampled in world coordinates "
                "and projected into the calibrated camera image. "
                "Fully visible means all sampled surface points are "
                "in front of the near plane and inside the image. "
                "Partially visible means at least one sampled surface "
                "point is inside the image but the complete sampled "
                "surface is not. Not visible means no sampled surface "
                "point is inside the image. Unknown indicates missing "
                "or invalid geometry. Visibility fraction is the "
                "fraction of sampled surface points inside the image "
                "and in front of the near plane. It is an approximate "
                "sample-based measure, not exact visible pixel area."
            ),
            "visibility_occlusion": (
                "Geometric field-of-view visibility does not test "
                "whether another obstacle physically occludes the "
                "object."
            ),
            "detection_rate": (
                "Detected fully visible objects divided by fully "
                "visible object frames. Partially visible, not visible, "
                "and unknown visibility frames are excluded."
            ),
            "raw_detections": (
                "All selected detections are counted separately, "
                "including detections made when an object is partially "
                "visible or geometrically outside the image."
            ),
            "truncated_detections": (
                "Excluded from bearing and distance accuracy."
            ),
            "spatial_accuracy": (
                "Bearing and distance errors are evaluated only for "
                "non-truncated detections classified as fully visible."
            ),
            "missed_detections": (
                "A missed detection is recorded as detected=false. "
                "Only fully visible frames contribute to the primary "
                "detection-rate denominator."
            ),
            "invalid_pose_frames": (
                "Camera frames with missing or stale pose information "
                "are skipped and counted separately. They do not consume "
                "a valid measurement-frame slot."
            ),
            "moving_pose_frames": (
                "Camera frames are rejected if the drone deviates from "
                "its verified viewpoint pose beyond either stationary "
                "pose tolerance. Rejected frames do not consume a "
                "valid measurement-frame slot."
            ),
            "viewpoint_independence": (
                "Frames collected at one stationary viewpoint are "
                "repeated measurements, not independent viewpoints."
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

    with viewpoint_csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        fields = [
            "viewpoint",
            "series",
            "nominal_distance_m",
            "yaw_deg",
            "colour",
            "expected_frames",
            "fully_visible_frames",
            "partially_visible_frames",
            "not_visible_frames",
            "unknown_visibility_frames",
            "raw_detected_frames",
            "detected_frames",
            "partial_detections",
            "valid_frames",
            "truncated_frames",
            "detection_rate",
            "mean_visibility_fraction",
            "bearing_mae_deg",
            "distance_mae_m",
            "distance_bias_m",
            "distance_rmse_m",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for viewpoint in viewpoint_summaries:
            for colour, metrics in viewpoint["objects"].items():
                distance_stats = metrics["distance_error_m"]
                bearing_stats = metrics["bearing_error_deg"]

                writer.writerow({
                    "viewpoint": viewpoint["viewpoint"],
                    "series": viewpoint["series"],
                    "nominal_distance_m": (
                        viewpoint["nominal_distance_m"]
                    ),
                    "yaw_deg": viewpoint["yaw_deg"],
                    "colour": colour,
                    "expected_frames": metrics["expected_frames"],
                    "fully_visible_frames": (
                        metrics["fully_visible_frames"]
                    ),
                    "partially_visible_frames": (
                        metrics["partially_visible_frames"]
                    ),
                    "not_visible_frames": (
                        metrics["not_visible_frames"]
                    ),
                    "unknown_visibility_frames": (
                        metrics["unknown_visibility_frames"]
                    ),
                    "raw_detected_frames": (
                        metrics["raw_detected_frames"]
                    ),
                    "detected_frames": metrics["detected_frames"],
                    "partial_detections": (
                        metrics["partial_detections"]
                    ),
                    "valid_frames": metrics["valid_frames"],
                    "truncated_frames": metrics["truncated_frames"],
                    "detection_rate": metrics["detection_rate"],
                    "mean_visibility_fraction": (
                        metrics["mean_visibility_fraction"]
                    ),
                    "bearing_mae_deg": bearing_stats["mae"],
                    "distance_mae_m": distance_stats["mae"],
                    "distance_bias_m": distance_stats["mean"],
                    "distance_rmse_m": distance_stats["rmse"],
                })

    print("\n========== M6.5.7 FINAL SUMMARY ==========")

    print("Frames processed:", processed_frames)
    print("Camera frames attempted:", camera_frames_attempted)
    print("Detection rows:", len(all_rows))
    print("Missing-pose frames:", missing_pose_frames)
    print("Stale-pose frames:", stale_pose_frames)
    print("Moving-pose frames:", moving_pose_frames)

    print(
        "Maximum position deviation:",
        f"{maximum_position_deviation_m:.6f} m",
    )

    print(
        "Maximum quaternion deviation:",
        f"{maximum_quaternion_deviation:.6f}",
    )

    print("\nOverall detection, visibility and accuracy:")

    for colour, metrics in overall_summary.items():
        print(f"\n{colour}:")

        print(
            "  Fully visible frames:",
            metrics["fully_visible_frames"],
        )

        print(
            "  Partially visible frames:",
            metrics["partially_visible_frames"],
        )

        print(
            "  Not visible frames:",
            metrics["not_visible_frames"],
        )

        print(
            "  Unknown visibility frames:",
            metrics["unknown_visibility_frames"],
        )

        print(
            "  Raw detections:",
            metrics["raw_detected_frames"],
        )

        print(
            "  Fully visible detections:",
            metrics["detected_frames"],
        )

        print(
            "  Partial detections:",
            metrics["partial_detections"],
        )

        print(
            "  Detection rate:",
            metrics["detection_rate"],
        )

        print(
            "  Valid frames:",
            metrics["valid_frames"],
        )

        print(
            "  Mean visibility fraction:",
            metrics["mean_visibility_fraction"],
        )

        print(
            "  Bearing MAE:",
            metrics["bearing_error_deg"]["mae"],
        )

        print(
            "  Distance MAE:",
            metrics["distance_error_m"]["mae"],
        )

        print(
            "  Distance bias:",
            metrics["distance_error_m"]["mean"],
        )

    print("\nInference timing (warm-up excluded):")
    print("Mean:", summary["inference_ms"]["mean"])
    print("Median:", summary["inference_ms"]["median"])
    print("P95:", summary["inference_ms"]["p95"])
    print("Maximum:", summary["inference_ms"]["maximum"])

    print("\nResults saved:")
    print(csv_path)
    print(viewpoint_csv_path)
    print(summary_path)

    if "D" in args.views:
        print("Diagnostic frames:", diagnostic_frames_dir)


if __name__ == "__main__":
    main()

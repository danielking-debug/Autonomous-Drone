"""Compare YOLO blue-cylinder bounding-box accuracy across resolutions."""

import sys
import time
import csv
import math
import threading
from pathlib import Path
from datetime import datetime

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

from perception.geometry import BLUE_CYLINDER_RADIUS_M

# Reuse the exact geometry and projection implementation
# used to generate the synthetic training labels.
GENERATOR_DIR = PROJECT_ROOT / "experiments/yolo/dataset_generation"
sys.path.insert(0, str(GENERATOR_DIR))

from generate_labels import (
    project_cylinder_to_image,
    generate_bbox,
    quaternion_to_rotation_matrix,
    WIDTH,
    HEIGHT,
)

POSE_TOPIC = "/world/automou_obstacles/pose/info"

MODEL_PATH = (
    PROJECT_ROOT
    / "runs/detect/experiments/yolo/training/"
    "polygon_corrected_10_epochs/weights/best.pt"
)

OUTPUT_ROOT = PROJECT_ROOT / "experiments/yolo/results/bbox_diagnostic"

# Camera calibration.
FX = 539.9363
FY = 539.9364
CX = 640.0
CY = 480.0

# Only this parameter changes between inference runs.
RESOLUTIONS = [256, 320, 416, 640]

CONFIDENCE_THRESHOLD = 0.25


class PoseBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.poses = {}
        self.received_at = None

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

        with self.lock:
            self.poses = poses
            self.received_at = time.monotonic()

    def snapshot(self):
        with self.lock:
            return self.poses.copy(), self.received_at


def estimate_horizontal_range(left_edge, right_edge):
    """Estimate cylinder-axis horizontal range from its image width."""

    left_angle = math.atan((left_edge - CX) / FX)
    right_angle = math.atan((right_edge - CX) / FX)

    half_angular_width = (right_angle - left_angle) / 2.0

    if half_angular_width <= 0:
        return None

    return BLUE_CYLINDER_RADIUS_M / math.sin(half_angular_width)


def save_projection_only(image, output_dir, bbox):
    """Save the original frame and projected cylinder if all detections fail."""

    gx1, gy1, gx2, gy2 = bbox

    original_path = output_dir / "original.png"
    projection_path = output_dir / "projection_only.png"

    cv2.imwrite(str(original_path), image)

    projection_only = image.copy()

    cv2.rectangle(
        projection_only,
        (round(gx1), round(gy1)),
        (round(gx2), round(gy2)),
        (0, 255, 0),
        2,
    )

    cv2.putText(
        projection_only,
        "Projected cylinder",
        (max(5, round(gx1)), max(25, round(gy1) - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    cv2.imwrite(str(projection_path), projection_only)

    print("\nProjection-only diagnostic saved:")
    print(projection_path)


def annotate_detection(image, projected_bbox, detection, resolution):
    """Draw the projected and YOLO bounding boxes."""

    gx1, gy1, gx2, gy2 = projected_bbox
    annotated = image.copy()

    # Ground-truth projection: green.
    cv2.rectangle(
        annotated,
        (round(gx1), round(gy1)),
        (round(gx2), round(gy2)),
        (0, 255, 0),
        2,
    )

    cv2.putText(
        annotated,
        "3D projected geometry",
        (max(5, round(gx1)), max(25, round(gy1) - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )

    # YOLO prediction: red.
    x1, y1, x2, y2 = detection["box"]

    cv2.rectangle(
        annotated,
        (round(x1), round(y1)),
        (round(x2), round(y2)),
        (0, 0, 255),
        2,
    )

    label = (
        f"YOLO {resolution} "
        f"conf={detection['confidence']:.3f}"
    )

    cv2.putText(
        annotated,
        label,
        (max(5, round(x1)), min(HEIGHT - 10, round(y2) + 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
    )

    return annotated


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== YOLO RESOLUTION COMPARISON =====")
    print("Model:", MODEL_PATH)
    print("Output:", output_dir)
    print("Resolutions:", RESOLUTIONS)
    print("Confidence threshold:", CONFIDENCE_THRESHOLD)

    torch.set_num_threads(1)
    cv2.setNumThreads(1)

    model = YOLO(str(MODEL_PATH))

    frame_buffer = LatestFrameBuffer()
    camera = GazeboCameraSubscriber(frame_buffer=frame_buffer)

    pose_buffer = PoseBuffer()
    pose_node = gz.transport.Node()

    pose_subscribed = False
    camera_started = False

    try:
        print("\nSubscribing to Gazebo poses...")

        pose_subscribed = pose_node.subscribe(
            Pose_V,
            POSE_TOPIC,
            pose_buffer.callback,
        )

        if pose_subscribed is False:
            raise RuntimeError("Pose subscription failed.")

        deadline = time.monotonic() + 15.0
        required = {"camera_link", "blue_cylinder"}

        while time.monotonic() < deadline:
            poses, received_at = pose_buffer.snapshot()

            if poses and required.issubset(poses):
                break

            time.sleep(0.1)
        else:
            raise RuntimeError("Required Gazebo poses not received.")

        print("Gazebo poses received.")

        print("\nStarting camera...")
        camera.start()
        camera_started = True

        snapshot = frame_buffer.wait_for_newer(
            0,
            timeout=15.0,
        )

        if snapshot is None:
            raise RuntimeError("No camera frame received.")

        image = snapshot.frame.copy()

        if image.shape[:2] != (HEIGHT, WIDTH):
            raise RuntimeError(
                f"Unexpected image dimensions: {image.shape}"
            )

        print("Camera frame:", image.shape)
        print("Frame sequence:", snapshot.sequence)

        poses, received_at = pose_buffer.snapshot()

        camera_pose = poses["camera_link"]
        cylinder_pose = poses["blue_cylinder"]

        camera_position = camera_pose["position"]

        camera_rotation = quaternion_to_rotation_matrix(
            camera_pose["quaternion"]
        )

        cylinder_center = cylinder_pose["position"]

        print("\n===== GAZEBO GROUND TRUTH =====")
        print("Camera position:", camera_position)
        print("Cylinder centre:", cylinder_center)
        print("Camera quaternion:", camera_pose["quaternion"])

        # Horizontal world-space distance between camera and cylinder axis.
        dx = cylinder_center[0] - camera_position[0]
        dy = cylinder_center[1] - camera_position[1]

        ground_truth_range = math.hypot(dx, dy)

        print("Ground-truth horizontal range:", ground_truth_range, "m")

        print("\n===== 3D PROJECTED CYLINDER =====")

        projected_points = project_cylinder_to_image(
            center=cylinder_center,
            radius=BLUE_CYLINDER_RADIUS_M,
            height=1.0,
            camera_position=camera_position,
            camera_rotation=camera_rotation,
        )

        projected_bbox = generate_bbox(projected_points)

        if projected_bbox is None:
            raise RuntimeError(
                "Projected cylinder does not intersect the image."
            )

        gx1, gy1, gx2, gy2 = projected_bbox

        generator_width = gx2 - gx1
        generator_height = gy2 - gy1

        print("Projected bbox:", projected_bbox)
        print("Projected width:", generator_width)
        print("Projected height:", generator_height)

        original_path = output_dir / "original.png"
        cv2.imwrite(str(original_path), image)

        results = []

        print("\n===== RUNNING RESOLUTION TESTS =====")

        for resolution in RESOLUTIONS:
            print(f"\nTesting imgsz={resolution}...")

            start = time.perf_counter()

            result = model.predict(
                source=image,
                imgsz=resolution,
                conf=CONFIDENCE_THRESHOLD,
                device="cpu",
                verbose=False,
            )[0]

            inference_ms = (time.perf_counter() - start) * 1000.0

            names = result.names
            candidates = []

            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    name = str(names[class_id])

                    if name != "blue_cylinder":
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

                    candidates.append(
                        {
                            "box": (x1, y1, x2, y2),
                            "confidence": float(box.conf[0].item()),
                            "area": (x2 - x1) * (y2 - y1),
                        }
                    )

            if not candidates:
                print("No blue-cylinder detection.")

                results.append(
                    {
                        "resolution": resolution,
                        "detected": False,
                        "confidence": None,
                        "x1": None,
                        "y1": None,
                        "x2": None,
                        "y2": None,
                        "yolo_width": None,
                        "yolo_height": None,
                        "width_error": None,
                        "height_error": None,
                        "centre_x_error": None,
                        "estimated_range": None,
                        "range_error": None,
                        "inference_ms": inference_ms,
                    }
                )

                continue

            detection = max(
                candidates,
                key=lambda item: item["area"],
            )

            x1, y1, x2, y2 = detection["box"]

            yolo_width = x2 - x1
            yolo_height = y2 - y1

            width_error = yolo_width - generator_width
            height_error = yolo_height - generator_height

            generator_centre_x = (gx1 + gx2) / 2.0
            yolo_centre_x = (x1 + x2) / 2.0

            centre_x_error = yolo_centre_x - generator_centre_x

            estimated_range = estimate_horizontal_range(x1, x2)

            if estimated_range is not None:
                range_error = estimated_range - ground_truth_range
            else:
                range_error = None

            print("Detection:", detection["box"])
            print("Confidence:", detection["confidence"])
            print("Width:", yolo_width)
            print("Height:", yolo_height)
            print("Width error:", width_error)
            print("Height error:", height_error)
            print("Centre X error:", centre_x_error)
            print("Estimated range:", estimated_range)
            print("Range error:", range_error)
            print(f"Inference time: {inference_ms:.2f} ms")

            annotated = annotate_detection(
                image=image,
                projected_bbox=projected_bbox,
                detection=detection,
                resolution=resolution,
            )

            annotated_path = output_dir / f"comparison_{resolution}.png"
            cv2.imwrite(str(annotated_path), annotated)

            # Save a crop around both bounding boxes.
            margin = 70

            crop_x1 = max(0, int(min(gx1, x1)) - margin)
            crop_y1 = max(0, int(min(gy1, y1)) - margin)
            crop_x2 = min(WIDTH, int(max(gx2, x2)) + margin)
            crop_y2 = min(HEIGHT, int(max(gy2, y2)) + margin)

            crop = annotated[crop_y1:crop_y2, crop_x1:crop_x2]

            crop_path = output_dir / f"crop_{resolution}.png"
            cv2.imwrite(str(crop_path), crop)

            results.append(
                {
                    "resolution": resolution,
                    "detected": True,
                    "confidence": detection["confidence"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "yolo_width": yolo_width,
                    "yolo_height": yolo_height,
                    "width_error": width_error,
                    "height_error": height_error,
                    "centre_x_error": centre_x_error,
                    "estimated_range": estimated_range,
                    "range_error": range_error,
                    "inference_ms": inference_ms,
                }
            )

        # Save CSV results.
        csv_path = output_dir / "resolution_comparison.csv"

        fieldnames = [
            "resolution",
            "detected",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "yolo_width",
            "yolo_height",
            "width_error",
            "height_error",
            "centre_x_error",
            "estimated_range",
            "range_error",
            "inference_ms",
        ]

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        # Print final comparison.
        print("\n===== RESOLUTION COMPARISON SUMMARY =====")

        print(
            f"{'SIZE':<8}"
            f"{'DETECTED':<12}"
            f"{'CONF':<10}"
            f"{'WIDTH':<12}"
            f"{'WIDTH ERR':<13}"
            f"{'RANGE ERR':<13}"
            f"{'TIME (ms)':<12}"
        )

        print("-" * 80)

        for row in results:
            if row["detected"]:
                print(
                    f"{row['resolution']:<8}"
                    f"{'YES':<12}"
                    f"{row['confidence']:<10.3f}"
                    f"{row['yolo_width']:<12.2f}"
                    f"{row['width_error']:<13.2f}"
                    f"{row['range_error']:<13.3f}"
                    f"{row['inference_ms']:<12.2f}"
                )
            else:
                print(
                    f"{row['resolution']:<8}"
                    f"{'NO':<12}"
                    f"{'-':<10}"
                    f"{'-':<12}"
                    f"{'-':<13}"
                    f"{'-':<13}"
                    f"{row['inference_ms']:<12.2f}"
                )

        print("\n===== SAVED RESULTS =====")
        print("Original image:", original_path)
        print("CSV:", csv_path)

        for resolution in RESOLUTIONS:
            image_path = output_dir / f"comparison_{resolution}.png"

            if image_path.exists():
                print(f"Comparison {resolution}:", image_path)

        if not any(row["detected"] for row in results):
            save_projection_only(
                image=image,
                output_dir=output_dir,
                bbox=projected_bbox,
            )

    finally:
        if camera_started:
            camera.stop()

        frame_buffer.close()

        if pose_subscribed:
            pose_node.unsubscribe(POSE_TOPIC)

    print("\nResolution comparison complete.")


if __name__ == "__main__":
    main()

import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = (
    "runs/detect/experiments/yolo/training/"
    "baseline_10_epochs/weights/best.pt"
)

DATASET_DIR = Path(
    "experiments/yolo/dataset_generation/dataset_split"
)

METADATA_DIR = Path(
    "experiments/yolo/dataset_generation/staging_full/metadata"
)

CONFIDENCE = 0.25
IMAGE_SIZE = 416

FX = 539.9363
CX = 640.0
FY = 539.9364
CY = 480.0


OBSTACLES = {
    "red_cube": np.array([4.0, -5.0, 0.5]),
    "blue_cylinder": np.array([5.0, 4.91, 0.5]),
    "green_wall": np.array([8.0, 0.0, 1.0]),
}


# ==========================================
# QUATERNION ROTATION
# ==========================================

def quaternion_to_matrix(q):

    x, y, z, w = q

    return np.array([
        [
            1 - 2 * (y*y + z*z),
            2 * (x*y - z*w),
            2 * (x*z + y*w),
        ],
        [
            2 * (x*y + z*w),
            1 - 2 * (x*x + z*z),
            2 * (y*z - x*w),
        ],
        [
            2 * (x*z - y*w),
            2 * (y*z + x*w),
            1 - 2 * (x*x + y*y),
        ],
    ])


# ==========================================
# GROUND-TRUTH BEARING
# ==========================================

def ground_truth_bearing(camera_position, quaternion, obstacle_position):

    camera_position = np.array(camera_position)
    obstacle_position = np.array(obstacle_position)

    rotation = quaternion_to_matrix(quaternion)

    # World displacement from camera to obstacle.
    world_vector = obstacle_position - camera_position

    # Transform into camera-link coordinates.
    link_vector = rotation.T @ world_vector

    # Convert to camera optical coordinates.
    optical_x = -link_vector[1]
    optical_y = -link_vector[2]
    optical_z = link_vector[0]

    if optical_z <= 0:
        return None

    horizontal = math.degrees(
        math.atan2(optical_x, optical_z)
    )

    vertical = math.degrees(
        math.atan2(-optical_y, optical_z)
    )

    return horizontal, vertical


# ==========================================
# YOLO BEARING
# ==========================================

def estimate_detection_bearing(box):

    x1, y1, x2, y2 = box

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    horizontal = math.degrees(
        math.atan2(center_x - CX, FX)
    )

    vertical = math.degrees(
        math.atan2(CY - center_y, FY)
    )

    return horizontal, vertical


def angle_error(estimated, actual):

    return abs(estimated - actual)


# ==========================================
# MAIN VALIDATION
# ==========================================

def main():

    model = YOLO(MODEL_PATH)

    test_images = sorted(
        (DATASET_DIR / "images" / "test").glob("*.png")
    )

    errors = defaultdict(list)
    successful = 0
    missed = 0
    skipped = 0

    print("\n========== BEARING VALIDATION ==========")
    print(f"Test images: {len(test_images)}")

    for image_path in test_images:

        metadata_path = (
            METADATA_DIR / f"{image_path.stem}.json"
        )

        if not metadata_path.exists():
            print(f"Missing metadata: {image_path.name}")
            skipped += 1
            continue

        with open(metadata_path, "r") as file:
            metadata = json.load(file)

        camera_position = metadata["camera_world_position"]

        quaternion = metadata["actual_pose"]["quaternion"]

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False,
        )[0]

        detections = {}

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            coordinates = box.xyxy[0].tolist()

            if (
                class_name not in detections
                or confidence > detections[class_name][0]
            ):
                detections[class_name] = (
                    confidence,
                    coordinates,
                )

        print(f"\nImage: {image_path.name}")

        for class_name, obstacle_position in OBSTACLES.items():

            ground_truth = ground_truth_bearing(
                camera_position,
                quaternion,
                obstacle_position,
            )

            if ground_truth is None:
                continue

            # Only evaluate obstacles in front of the camera
            # whose projected direction falls inside the image.
            gt_horizontal, gt_vertical = ground_truth

            horizontal_limit = math.degrees(
                math.atan((IMAGE_SIZE * 0 + 640) / FX)
            )

            vertical_limit = math.degrees(
                math.atan(480 / FY)
            )

            if (
                abs(gt_horizontal) > horizontal_limit
                or abs(gt_vertical) > vertical_limit
            ):
                continue

            if class_name not in detections:

                print(f"  {class_name}: NOT DETECTED")
                missed += 1
                continue

            confidence, box = detections[class_name]

            predicted_horizontal, predicted_vertical = (
                estimate_detection_bearing(box)
            )

            horizontal_error = angle_error(
                predicted_horizontal,
                gt_horizontal,
            )

            vertical_error = angle_error(
                predicted_vertical,
                gt_vertical,
            )

            errors[class_name].append(
                (horizontal_error, vertical_error)
            )

            successful += 1

            print(
                f"  {class_name}: "
                f"confidence={confidence:.3f}, "
                f"H error={horizontal_error:.2f}°, "
                f"V error={vertical_error:.2f}°"
            )

    # ======================================
    # SUMMARY
    # ======================================

    print("\n========== VALIDATION SUMMARY ==========")
    print(f"Successful comparisons: {successful}")
    print(f"Missed detections:      {missed}")
    print(f"Skipped images:         {skipped}")

    for class_name, values in errors.items():

        horizontal_errors = [v[0] for v in values]
        vertical_errors = [v[1] for v in values]

        print(f"\n{class_name}")
        print(f"  Comparisons: {len(values)}")

        print(
            f"  Mean horizontal error: "
            f"{np.mean(horizontal_errors):.2f}°"
        )

        print(
            f"  Maximum horizontal error: "
            f"{np.max(horizontal_errors):.2f}°"
        )

        print(
            f"  Mean vertical error: "
            f"{np.mean(vertical_errors):.2f}°"
        )

        print(
            f"  Maximum vertical error: "
            f"{np.max(vertical_errors):.2f}°"
        )

    print("\n========================================")


if __name__ == "__main__":
    main()

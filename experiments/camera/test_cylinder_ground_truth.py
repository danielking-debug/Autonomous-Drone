import cv2
import math

import distance_estimation as estimator


# ============================================================
# AUTOMOU M5.4.2: CYLINDER GROUND-TRUTH VALIDATION
# ============================================================

IMAGE_PATH = "experiments/camera/results/robustness/baseline.png"

# Gazebo drone world pose (measured)
DRONE_X = 0.0
DRONE_Y = 0.0
DRONE_Z = -0.013

# Camera mounting offset relative to drone base_link
CAMERA_OFFSET_X = 0.12
CAMERA_OFFSET_Y = 0.03
CAMERA_OFFSET_Z = 0.242

# Camera orientation relative to drone
CAMERA_YAW = 0.0

# Gazebo blue cylinder centre / axis
CYLINDER_X = 5.00
CYLINDER_Y = 4.91
CYLINDER_Z = 0.50

CYLINDER_RADIUS = 0.35


def calculate_ground_truth():

    camera_x = DRONE_X + CAMERA_OFFSET_X
    camera_y = DRONE_Y + CAMERA_OFFSET_Y
    camera_z = DRONE_Z + CAMERA_OFFSET_Z

    dx = CYLINDER_X - camera_x
    dy = CYLINDER_Y - camera_y
    dz = CYLINDER_Z - camera_z

    horizontal_distance = math.sqrt(dx**2 + dy**2)

    centre_distance = math.sqrt(
        dx**2 + dy**2 + dz**2
    )

    world_bearing = math.degrees(
        math.atan2(dy, dx)
    )

    return {
        "camera_x": camera_x,
        "camera_y": camera_y,
        "camera_z": camera_z,
        "horizontal_distance": horizontal_distance,
        "centre_distance": centre_distance,
        "world_bearing": world_bearing
    }


def main():

    print("=" * 70)
    print("AUTOMOU M5.4.2 CYLINDER GROUND-TRUTH VALIDATION")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Calculate Gazebo ground truth
    # --------------------------------------------------------

    truth = calculate_ground_truth()

    print("\n===== CAMERA WORLD POSITION =====")

    print(f"X: {truth['camera_x']:.3f} m")
    print(f"Y: {truth['camera_y']:.3f} m")
    print(f"Z: {truth['camera_z']:.3f} m")

    print("\n===== CYLINDER GROUND TRUTH =====")

    print(
        f"Horizontal axis distance: "
        f"{truth['horizontal_distance']:.4f} m"
    )

    print(
        f"3D centre distance: "
        f"{truth['centre_distance']:.4f} m"
    )

    print(
        f"World bearing: "
        f"{truth['world_bearing']:.3f} degrees"
    )

    # --------------------------------------------------------
    # 2. Load baseline image
    # --------------------------------------------------------

    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    height, width = image.shape[:2]

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # --------------------------------------------------------
    # 3. Detect blue cylinder using production detector
    # --------------------------------------------------------

    detection = estimator.detect_object(
        hsv,
        estimator.BLUE_LOWER,
        estimator.BLUE_UPPER
    )

    if detection is None:
        raise RuntimeError(
            "Blue cylinder was not detected."
        )

    truncated = estimator.detect_boundary_truncation(
        detection,
        width,
        height
    )

    print("\n===== IMAGE DETECTION =====")

    print(
        f"Bounding box: "
        f"x={detection['x']}, "
        f"y={detection['y']}, "
        f"width={detection['width']}, "
        f"height={detection['height']}"
    )

    print(f"Contour area: {detection['area']:.1f}")
    print(f"Boundary truncated: {truncated}")

    if truncated:
        raise RuntimeError(
            "Cylinder detection is truncated. "
            "Ground-truth comparison is invalid."
        )

    # --------------------------------------------------------
    # 4. Estimate horizontal range using production estimator
    # --------------------------------------------------------

    left_edge = detection["x"]

    right_edge = (
        detection["x"] + detection["width"]
    )

    estimated_range, estimated_bearing = (
        estimator.estimate_cylinder_range(
            estimator.FX,
            estimator.CX,
            left_edge,
            right_edge,
            estimator.BLUE_CYLINDER_RADIUS
        )
    )

    # --------------------------------------------------------
    # 5. Compare estimate with ground truth
    # --------------------------------------------------------

    ground_truth = truth["horizontal_distance"]

    absolute_error = abs(
        estimated_range - ground_truth
    )

    percentage_error = (
        absolute_error / ground_truth
    ) * 100.0

    print("\n===== DISTANCE VALIDATION =====")

    print(
        f"Ground-truth horizontal range: "
        f"{ground_truth:.4f} m"
    )

    print(
        f"Estimated horizontal range: "
        f"{estimated_range:.4f} m"
    )

    print(
        f"Absolute error: "
        f"{absolute_error:.4f} m"
    )

    print(
        f"Percentage error: "
        f"{percentage_error:.3f}%"
    )

    print(
        f"Estimated image bearing: "
        f"{estimated_bearing:.3f} degrees"
    )

    # --------------------------------------------------------
    # 6. Report
    # --------------------------------------------------------

    print("\n===== VALIDATION RESULT =====")

    print("Detection: VALID")
    print("Estimator: CYLINDER ANGULAR SILHOUETTE")

    if percentage_error <= 2.0:
        print("Result: WITHIN 2% ERROR")
    else:
        print("Result: EXCEEDS 2% ERROR")

    print("\n" + "=" * 70)
    print("GROUND-TRUTH VALIDATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

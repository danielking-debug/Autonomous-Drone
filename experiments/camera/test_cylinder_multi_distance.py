import csv
import math
import re
import subprocess
import time
from pathlib import Path

import cv2

import distance_estimation as estimator
from save_frame import CameraCapture


# ============================================================
# AUTOMOU M5.4.3: MULTI-DISTANCE VALIDATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "robustness"
    / "multi_distance_validation"
)

CSV_PATH = RESULT_DIR / "multi_distance_results.csv"

WORLD = "automou_obstacles"
CYLINDER_NAME = "blue_cylinder"
DRONE_NAME = "x500_mono_cam_0"

SET_POSE_SERVICE = f"/world/{WORLD}/set_pose"

CYLINDER_Z = 0.5
CYLINDER_RADIUS = 0.35

CAMERA_OFFSET_X = 0.12
CAMERA_OFFSET_Y = 0.03
CAMERA_OFFSET_Z = 0.242

# Relative bearing from camera to cylinder.
# Positive world bearing corresponds to negative image bearing
# in the current camera coordinate convention.
RELATIVE_BEARING_DEG = 30.0

TEST_DISTANCES = [3.0, 5.0, 7.0, 9.0]

ACCEPTANCE_ERROR_PERCENT = 2.0

CAPTURE_SETTLE_TIME = 0.5


# ============================================================
# GAZEBO COMMANDS
# ============================================================

def run_command(command):

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=15
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}\n"
            f"{result.stderr}"
        )

    return result.stdout


def get_model_pose(model_name):

    output = run_command([
        "gz",
        "model",
        "-m",
        model_name,
        "-p"
    ])

    match = re.search(
        r"Pose \[ XYZ \(m\) \] \[ RPY \(rad\) \]:"
        r"\s*\[([^\]]+)\]\s*\[([^\]]+)\]",
        output
    )

    if not match:
        raise RuntimeError(
            f"Could not parse pose for {model_name}."
        )

    position = [
        float(value)
        for value in match.group(1).split()
    ]

    orientation = [
        float(value)
        for value in match.group(2).split()
    ]

    return {
        "x": position[0],
        "y": position[1],
        "z": position[2],
        "roll": orientation[0],
        "pitch": orientation[1],
        "yaw": orientation[2]
    }


def set_cylinder_pose(x, y, z):

    request = (
        f'name: "{CYLINDER_NAME}" '
        f'position {{ x: {x} y: {y} z: {z} }} '
        f'orientation {{ w: 1.0 }}'
    )

    output = run_command([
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
        request
    ])

    if "data: true" not in output:
        raise RuntimeError(
            f"Gazebo rejected cylinder pose:\n{output}"
        )

    return output


# ============================================================
# CAMERA POSITION
# ============================================================

def calculate_camera_position(drone):

    yaw = drone["yaw"]

    offset_x = (
        math.cos(yaw) * CAMERA_OFFSET_X
        - math.sin(yaw) * CAMERA_OFFSET_Y
    )

    offset_y = (
        math.sin(yaw) * CAMERA_OFFSET_X
        + math.cos(yaw) * CAMERA_OFFSET_Y
    )

    return {
        "x": drone["x"] + offset_x,
        "y": drone["y"] + offset_y,
        "z": drone["z"] + CAMERA_OFFSET_Z,
        "yaw": yaw
    }


# ============================================================
# CAMERA CAPTURE
# ============================================================

def capture_image(output_path):

    camera = CameraCapture()

    try:

        camera.start()

        time.sleep(CAPTURE_SETTLE_TIME)

        image = camera.capture()

        success = cv2.imwrite(
            str(output_path),
            image
        )

        if not success:
            raise RuntimeError(
                f"Could not save image: {output_path}"
            )

        return image

    finally:

        camera.stop()


# ============================================================
# DISTANCE VALIDATION
# ============================================================

def run_distance_test(target_distance):

    print("\n" + "=" * 70)
    print(f"TESTING TARGET DISTANCE: {target_distance:.1f} m")
    print("=" * 70)

    # Obtain actual drone and camera positions.
    drone = get_model_pose(DRONE_NAME)
    camera = calculate_camera_position(drone)

    # Place cylinder at the desired distance and bearing.
    world_bearing = (
        camera["yaw"]
        + math.radians(RELATIVE_BEARING_DEG)
    )

    target_x = (
        camera["x"]
        + target_distance * math.cos(world_bearing)
    )

    target_y = (
        camera["y"]
        + target_distance * math.sin(world_bearing)
    )

    print("\n===== TARGET POSITION =====")
    print(f"X: {target_x:.4f} m")
    print(f"Y: {target_y:.4f} m")
    print(f"Z: {CYLINDER_Z:.4f} m")

    # Move cylinder.
    set_cylinder_pose(
        target_x,
        target_y,
        CYLINDER_Z
    )

    time.sleep(0.5)

    # Verify actual Gazebo cylinder position.
    actual = get_model_pose(CYLINDER_NAME)

    print("\n===== VERIFIED CYLINDER POSITION =====")
    print(
        f"X: {actual['x']:.4f} m, "
        f"Y: {actual['y']:.4f} m, "
        f"Z: {actual['z']:.4f} m"
    )

    # Calculate ground-truth horizontal distance.
    dx = actual["x"] - camera["x"]
    dy = actual["y"] - camera["y"]

    ground_truth = math.sqrt(
        dx**2 + dy**2
    )

    # Capture a fresh image.
    image_path = (
        RESULT_DIR
        / f"distance_{target_distance:.0f}m.png"
    )

    image = capture_image(image_path)

    height, width = image.shape[:2]

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Production blue-cylinder detector.
    detection = estimator.detect_object(
        hsv,
        estimator.BLUE_LOWER,
        estimator.BLUE_UPPER
    )

    if detection is None:

        print("\nRESULT: DETECTION FAILED")

        return {
            "target_distance_m": target_distance,
            "ground_truth_m": ground_truth,
            "estimated_range_m": "",
            "absolute_error_m": "",
            "percentage_error": "",
            "bearing_deg": "",
            "bbox": "",
            "truncated": "",
            "status": "DETECTION_FAILED"
        }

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

        print("\nRESULT: INVALID, BOUNDARY TRUNCATION")

        return {
            "target_distance_m": target_distance,
            "ground_truth_m": ground_truth,
            "estimated_range_m": "",
            "absolute_error_m": "",
            "percentage_error": "",
            "bearing_deg": "",
            "bbox": (
                f"{detection['x']},"
                f"{detection['y']},"
                f"{detection['width']},"
                f"{detection['height']}"
            ),
            "truncated": True,
            "status": "TRUNCATED"
        }

    # Production angular-silhouette estimator.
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

    absolute_error = abs(
        estimated_range - ground_truth
    )

    percentage_error = (
        absolute_error / ground_truth
    ) * 100.0

    status = (
        "PASS"
        if percentage_error <= ACCEPTANCE_ERROR_PERCENT
        else "FAIL"
    )

    print("\n===== DISTANCE COMPARISON =====")
    print(f"Ground truth: {ground_truth:.4f} m")
    print(f"Estimated:    {estimated_range:.4f} m")
    print(f"Absolute error: {absolute_error:.4f} m")
    print(f"Percentage error: {percentage_error:.3f}%")
    print(f"Image bearing: {estimated_bearing:.3f} degrees")

    print(f"\nRESULT: {status}")

    return {
        "target_distance_m": target_distance,
        "ground_truth_m": round(ground_truth, 5),
        "estimated_range_m": round(estimated_range, 5),
        "absolute_error_m": round(absolute_error, 5),
        "percentage_error": round(percentage_error, 4),
        "bearing_deg": round(estimated_bearing, 4),
        "bbox": (
            f"{detection['x']},"
            f"{detection['y']},"
            f"{detection['width']},"
            f"{detection['height']}"
        ),
        "truncated": False,
        "status": status
    }


# ============================================================
# MAIN
# ============================================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("AUTOMOU M5.4.3 MULTI-DISTANCE VALIDATION")
    print("=" * 70)

    print("\nTest distances:", TEST_DISTANCES)
    print("Relative bearing:", RELATIVE_BEARING_DEG, "degrees")
    print("Acceptance error:", ACCEPTANCE_ERROR_PERCENT, "%")

    # Save original cylinder pose for restoration.
    original = get_model_pose(CYLINDER_NAME)

    print("\n===== ORIGINAL CYLINDER POSITION =====")
    print(
        f"X: {original['x']:.4f}, "
        f"Y: {original['y']:.4f}, "
        f"Z: {original['z']:.4f}"
    )

    results = []

    try:

        for distance in TEST_DISTANCES:

            try:

                result = run_distance_test(distance)
                results.append(result)

            except Exception as error:

                print("\nTEST ERROR:", error)

                results.append({
                    "target_distance_m": distance,
                    "ground_truth_m": "",
                    "estimated_range_m": "",
                    "absolute_error_m": "",
                    "percentage_error": "",
                    "bearing_deg": "",
                    "bbox": "",
                    "truncated": "",
                    "status": "ERROR"
                })

    finally:

        print("\n===== RESTORING ORIGINAL CYLINDER POSITION =====")

        set_cylinder_pose(
            original["x"],
            original["y"],
            original["z"]
        )

        restored = get_model_pose(CYLINDER_NAME)

        print(
            f"Restored position: "
            f"({restored['x']:.3f}, "
            f"{restored['y']:.3f}, "
            f"{restored['z']:.3f})"
        )

    # Save CSV.
    fieldnames = [
        "target_distance_m",
        "ground_truth_m",
        "estimated_range_m",
        "absolute_error_m",
        "percentage_error",
        "bearing_deg",
        "bbox",
        "truncated",
        "status"
    ]

    with open(
        CSV_PATH,
        "w",
        newline=""
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # Final report.
    passed = sum(
        result["status"] == "PASS"
        for result in results
    )

    failed = sum(
        result["status"] == "FAIL"
        for result in results
    )

    invalid = sum(
        result["status"] in (
            "DETECTION_FAILED",
            "TRUNCATED",
            "ERROR"
        )
        for result in results
    )

    print("\n" + "=" * 70)
    print("M5.4.3 MULTI-DISTANCE VALIDATION SUMMARY")
    print("=" * 70)

    print(f"Total tests: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Invalid/error: {invalid}")

    print("\n===== RESULTS TABLE =====")

    for result in results:

        print(
            f"{result['target_distance_m']:>4} m | "
            f"{str(result['estimated_range_m']):>10} | "
            f"{str(result['percentage_error']):>10}% | "
            f"{result['status']}"
        )

    if passed == len(TEST_DISTANCES):

        print("\nOVERALL RESULT: PASS")

    else:

        print("\nOVERALL RESULT: NOT PASSED")

    print("\nCSV:", CSV_PATH)

    print("=" * 70)
    print("MULTI-DISTANCE VALIDATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

import csv
import sys
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# AUTOMOU M5.4.6: MOTION BLUR SEVERITY INVESTIGATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent

sys.path.insert(0, str(BASE_DIR))

import distance_estimation as estimator


INPUT_IMAGE = BASE_DIR / "obstacle_scene.png"

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "robustness"
    / "motion_blur_severity"
)

ANNOTATED_DIR = OUTPUT_DIR / "annotated"
BLURRED_DIR = OUTPUT_DIR / "images"

CSV_PATH = OUTPUT_DIR / "motion_blur_results.csv"
REPORT_PATH = OUTPUT_DIR / "M5.4.6_Motion_Blur_Report.md"


GROUND_TRUTH_RANGE_M = 6.901362184
RANGE_TOLERANCE_PERCENT = 2.0

# None means the original, unmodified image.
KERNEL_SIZES = [None, 3, 5, 7, 9, 11, 15]

BLUE_COLOR = (255, 0, 0)
TEXT_COLOR = (255, 255, 255)


# ============================================================
# IMAGE GENERATION
# ============================================================

def load_baseline():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(
            f"Unable to load image: {INPUT_IMAGE}"
        )

    if image.shape[:2] != (960, 1280):
        raise ValueError(
            f"Unexpected image dimensions: {image.shape}"
        )

    return image


def apply_horizontal_motion_blur(image, kernel_size):
    if kernel_size is None:
        return image.copy()

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(
            "Kernel size must be an odd integer >= 3."
        )

    kernel = np.zeros(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    kernel[kernel_size // 2, :] = 1.0 / kernel_size

    return cv2.filter2D(
        image,
        -1,
        kernel
    )


# ============================================================
# PRODUCTION BLUE DETECTION AND RANGE ESTIMATION
# ============================================================

def measure_blue_cylinder(image):
    height, width = image.shape[:2]

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    detection = estimator.detect_object(
        hsv,
        estimator.BLUE_LOWER,
        estimator.BLUE_UPPER
    )

    if detection is None:
        return {
            "status": "NOT_DETECTED",
            "detection": None,
            "range_m": None,
            "bearing_deg": None,
            "absolute_error_m": None,
            "percentage_error": None,
        }

    truncated = estimator.detect_boundary_truncation(
        detection,
        width,
        height
    )

    if truncated:
        return {
            "status": "TRUNCATED",
            "detection": detection,
            "range_m": None,
            "bearing_deg": None,
            "absolute_error_m": None,
            "percentage_error": None,
        }

    left_edge = detection["x"]
    right_edge = (
        detection["x"] + detection["width"]
    )

    try:
        estimated_range, bearing = (
            estimator.estimate_cylinder_range(
                estimator.FX,
                estimator.CX,
                left_edge,
                right_edge,
                estimator.BLUE_CYLINDER_RADIUS
            )
        )

    except ValueError:
        return {
            "status": "INVALID_GEOMETRY",
            "detection": detection,
            "range_m": None,
            "bearing_deg": None,
            "absolute_error_m": None,
            "percentage_error": None,
        }

    absolute_error = abs(
        estimated_range - GROUND_TRUTH_RANGE_M
    )

    percentage_error = (
        absolute_error / GROUND_TRUTH_RANGE_M
    ) * 100.0

    status = (
        "WITHIN_2_PERCENT"
        if percentage_error <= RANGE_TOLERANCE_PERCENT
        else "OUT_OF_TOLERANCE"
    )

    return {
        "status": status,
        "detection": detection,
        "range_m": estimated_range,
        "bearing_deg": bearing,
        "absolute_error_m": absolute_error,
        "percentage_error": percentage_error,
    }


# ============================================================
# OUTPUT
# ============================================================

def annotate_result(image, kernel_size, measurement):
    annotated = image.copy()

    detection = measurement["detection"]

    label = (
        "NO BLUR"
        if kernel_size is None
        else f"HORIZONTAL BLUR {kernel_size}x{kernel_size}"
    )

    if detection is not None:
        x = detection["x"]
        y = detection["y"]
        w = detection["width"]
        h = detection["height"]

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            BLUE_COLOR,
            3
        )

        cv2.putText(
            annotated,
            f"BLUE CYLINDER: {w}x{h}",
            (x, max(30, y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            TEXT_COLOR,
            2
        )

    cv2.putText(
        annotated,
        label,
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        TEXT_COLOR,
        2
    )

    if measurement["range_m"] is not None:
        result_text = (
            f"Range: {measurement['range_m']:.3f} m | "
            f"Error: {measurement['percentage_error']:.3f}%"
        )
    else:
        result_text = (
            f"Range unavailable: {measurement['status']}"
        )

    cv2.putText(
        annotated,
        result_text,
        (25, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        TEXT_COLOR,
        2
    )

    return annotated


def save_image(image, path):
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Unable to save image: {path}")


def evaluate_kernel(baseline, kernel_size):
    image = apply_horizontal_motion_blur(
        baseline,
        kernel_size
    )

    measurement = measure_blue_cylinder(image)

    name = (
        "no_blur"
        if kernel_size is None
        else f"horizontal_blur_{kernel_size}"
    )

    save_image(
        image,
        BLURRED_DIR / f"{name}.png"
    )

    annotated = annotate_result(
        image,
        kernel_size,
        measurement
    )

    save_image(
        annotated,
        ANNOTATED_DIR / f"{name}_annotated.png"
    )

    detection = measurement["detection"]

    if detection is None:
        x = y = box_width = box_height = None
    else:
        x = detection["x"]
        y = detection["y"]
        box_width = detection["width"]
        box_height = detection["height"]

    return {
        "kernel_size": (
            "NONE"
            if kernel_size is None
            else kernel_size
        ),
        "condition": name,
        "status": measurement["status"],
        "detected": detection is not None,
        "bbox_x": x,
        "bbox_y": y,
        "bbox_width": box_width,
        "bbox_height": box_height,
        "estimated_range_m": measurement["range_m"],
        "ground_truth_range_m": GROUND_TRUTH_RANGE_M,
        "absolute_error_m": measurement["absolute_error_m"],
        "percentage_error": measurement["percentage_error"],
        "bearing_deg": measurement["bearing_deg"],
    }


def save_csv(results):
    if not results:
        raise ValueError("No experiment results to save.")

    with open(
        CSV_PATH,
        "w",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)


def write_report(results):
    lines = [
        "# AUTOMOU M5.4.6 Motion Blur Severity Report",
        "",
        "## Test configuration",
        "",
        f"- Ground-truth horizontal range: {GROUND_TRUTH_RANGE_M:.5f} m",
        f"- Permitted range error: {RANGE_TOLERANCE_PERCENT:.1f}%",
        "- Blur direction: horizontal",
        "- Blur method: horizontal averaging filter",
        "- Production detector and range estimator: unchanged",
        "- Tested kernel sizes: NONE, 3, 5, 7, 9, 11, 15",
        "",
        "## Results",
        "",
        "| Kernel | Bounding-box width | Height | Estimated range (m) | Error (%) | Status |",
        "|---:|---:|---:|---:|---:|---|",
    ]

    for row in results:
        width = row["bbox_width"]
        height = row["bbox_height"]
        distance = row["estimated_range_m"]
        error = row["percentage_error"]

        lines.append(
            f"| {row['kernel_size']} "
            f"| {width if width is not None else 'N/A'} "
            f"| {height if height is not None else 'N/A'} "
            f"| {distance:.4f} "
            f"| {error:.3f} "
            f"| {row['status']} |"
            if distance is not None
            else
            f"| {row['kernel_size']} "
            f"| {width if width is not None else 'N/A'} "
            f"| {height if height is not None else 'N/A'} "
            f"| N/A | N/A | {row['status']} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "The experiment measures how horizontal image filtering "
        "changes the detected cylinder silhouette and estimated range.",
        "",
        "A larger bounding-box width can cause the angular silhouette "
        "estimator to report a shorter range.",
        "",
        "These are synthetic image-processing experiments. They do not "
        "establish performance under every real-world camera-motion condition.",
        "",
        "## Evidence",
        "",
        f"- CSV: `{CSV_PATH}`",
        f"- Annotated images: `{ANNOTATED_DIR}`",
        f"- Processed images: `{BLURRED_DIR}`",
        "",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ANNOTATED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    BLURRED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_baseline()

    print("=" * 72)
    print("AUTOMOU M5.4.6 MOTION BLUR SEVERITY INVESTIGATION")
    print("=" * 72)

    print(
        f"Ground-truth cylinder range: "
        f"{GROUND_TRUTH_RANGE_M:.5f} m"
    )

    results = []

    for kernel_size in KERNEL_SIZES:
        label = (
            "NO BLUR"
            if kernel_size is None
            else f"{kernel_size}x{kernel_size}"
        )

        print(f"\nTesting: {label}")

        result = evaluate_kernel(
            baseline,
            kernel_size
        )

        results.append(result)

        print(f"Status: {result['status']}")
        print(
            f"Bounding box: "
            f"{result['bbox_width']} x "
            f"{result['bbox_height']}"
        )

        if result["estimated_range_m"] is not None:
            print(
                f"Estimated range: "
                f"{result['estimated_range_m']:.4f} m"
            )

            print(
                f"Range error: "
                f"{result['percentage_error']:.3f}%"
            )

    save_csv(results)
    write_report(results)

    print("\n" + "=" * 72)
    print("M5.4.6 EXPERIMENT COMPLETE")
    print("=" * 72)

    print(f"CSV: {CSV_PATH}")
    print(f"Report: {REPORT_PATH}")
    print(f"Annotated images: {ANNOTATED_DIR}")

    passed = sum(
        row["status"] == "WITHIN_2_PERCENT"
        for row in results
    )

    print(
        f"\nMeasurements within 2%: "
        f"{passed}/{len(results)}"
    )


if __name__ == "__main__":
    main()

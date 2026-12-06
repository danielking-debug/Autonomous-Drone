import csv
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# AUTOMOU M5.4 CROSS-CONDITION GAUSSIAN BLUR VALIDATION
# ============================================================

BASE_DIR = Path("experiments/camera")
ROBUSTNESS_DIR = BASE_DIR / "results" / "robustness"
OUTPUT_DIR = ROBUSTNESS_DIR / "environment_blur_validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_CONTOUR_AREA = 300
MORPHOLOGY_KERNEL_SIZE = 3

COLOUR_RANGES = {
    "RED": [
        (
            np.array([0, 20, 20]),
            np.array([5, 255, 255]),
        ),
        (
            np.array([175, 20, 20]),
            np.array([179, 255, 255]),
        ),
    ],
    "GREEN": [
        (
            np.array([50, 40, 40]),
            np.array([70, 255, 255]),
        ),
    ],
    "BLUE": [
        (
            np.array([105, 40, 40]),
            np.array([135, 255, 255]),
        ),
    ],
}

CONDITIONS = {
    "BASELINE": ROBUSTNESS_DIR / "baseline.png",
    "GAUSSIAN_NOISE_20": ROBUSTNESS_DIR / "gaussian_noise.png",
    "MOTION_BLUR": ROBUSTNESS_DIR / "motion_blur.png",
    "SHADOW": ROBUSTNESS_DIR / "shadow.png",
    "FULL_OCCLUSION": ROBUSTNESS_DIR / "occlusion.png",

    "PARTIAL_OCCLUSION_0": (
        ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_0.png"
    ),
    "PARTIAL_OCCLUSION_25": (
        ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_25.png"
    ),
    "PARTIAL_OCCLUSION_50": (
        ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_50.png"
    ),
    "PARTIAL_OCCLUSION_75": (
        ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_75.png"
    ),

    "REDUCED_LIGHTING": (
        BASE_DIR / "results" / "lighting_reduced" / "obstacle_scene.png"
    ),
    "BRIGHT_LIGHTING": (
        BASE_DIR / "results" / "lighting_bright" / "obstacle_scene.png"
    ),
}


def create_colour_mask(hsv_image, colour):
    """Create a mask using the original HSV thresholds."""

    ranges = COLOUR_RANGES[colour]

    if colour == "RED":
        mask = cv2.inRange(
            hsv_image,
            ranges[0][0],
            ranges[0][1],
        )

        second_mask = cv2.inRange(
            hsv_image,
            ranges[1][0],
            ranges[1][1],
        )

        return cv2.bitwise_or(mask, second_mask)

    lower, upper = ranges[0]

    return cv2.inRange(
        hsv_image,
        lower,
        upper,
    )


def clean_mask(mask):
    """Apply candidate 3x3 morphological processing."""

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            MORPHOLOGY_KERNEL_SIZE,
            MORPHOLOGY_KERNEL_SIZE,
        ),
    )

    opened = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
    )

    closed = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel,
    )

    return closed


def detect_colour(image, colour, apply_blur):
    """Detect one colour and return valid bounding boxes."""

    processed = image.copy()

    if apply_blur:
        processed = cv2.GaussianBlur(
            processed,
            (3, 3),
            0,
        )

    hsv = cv2.cvtColor(
        processed,
        cv2.COLOR_BGR2HSV,
    )

    mask = create_colour_mask(
        hsv,
        colour,
    )

    mask = clean_mask(mask)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA:
            continue

        x, y, width, height = cv2.boundingRect(contour)

        boxes.append(
            {
                "box": (x, y, width, height),
                "area": round(area, 2),
            }
        )

    boxes.sort(
        key=lambda item: item["area"],
        reverse=True,
    )

    return boxes


def box_centre(box):
    x, y, width, height = box

    return (
        x + width / 2,
        y + height / 2,
    )


def calculate_box_difference(no_blur_box, blur_box):
    """Calculate geometry changes between processing methods."""

    centre_a = box_centre(no_blur_box)
    centre_b = box_centre(blur_box)

    centre_error = np.sqrt(
        (centre_a[0] - centre_b[0]) ** 2
        + (centre_a[1] - centre_b[1]) ** 2
    )

    width_difference = blur_box[2] - no_blur_box[2]
    height_difference = blur_box[3] - no_blur_box[3]

    return (
        round(float(centre_error), 2),
        width_difference,
        height_difference,
    )


def classify_result(no_blur_count, blur_count):
    """Classify detection outcomes without confusing count stability."""

    if no_blur_count == 0 and blur_count == 0:
        return "BOTH_MISSED"

    if no_blur_count == 0 and blur_count > 0:
        return "BLUR_RECOVERED"

    if no_blur_count > 0 and blur_count == 0:
        return "BLUR_LOST"

    if no_blur_count == blur_count == 1:
        return "BOTH_SINGLE_DETECTION"

    if no_blur_count == blur_count:
        return "SAME_MULTI_DETECTION_COUNT"

    return "COUNT_CHANGED"


def main():
    print("=" * 75)
    print("AUTOMOU M5.4 CROSS-CONDITION BLUR VALIDATION")
    print("=" * 75)

    results = []

    for condition, image_path in CONDITIONS.items():

        print(f"\n===== {condition} =====")

        if not image_path.exists():
            print(f"SKIPPED: Image not found: {image_path}")
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"SKIPPED: Could not load: {image_path}")
            continue

        print(f"Image dimensions: {image.shape[1]}x{image.shape[0]}")

        for colour in COLOUR_RANGES:

            no_blur = detect_colour(
                image,
                colour,
                apply_blur=False,
            )

            with_blur = detect_colour(
                image,
                colour,
                apply_blur=True,
            )

            no_blur_count = len(no_blur)
            blur_count = len(with_blur)

            no_blur_boxes = [
                item["box"] for item in no_blur
            ]

            blur_boxes = [
                item["box"] for item in with_blur
            ]

            if no_blur_count == 1 and blur_count == 1:

                centre_error, width_difference, height_difference = (
                    calculate_box_difference(
                        no_blur_boxes[0],
                        blur_boxes[0],
                    )
                )

                geometry = (
                    f"centre_delta={centre_error}px, "
                    f"width_delta={width_difference}px, "
                    f"height_delta={height_difference}px"
                )

            else:
                centre_error = ""
                width_difference = ""
                height_difference = ""
                geometry = "N/A (not exactly one detection in both)"

            status = classify_result(
                no_blur_count,
                blur_count,
            )

            print(f"\n{colour}")
            print(
                f"  No blur:  {no_blur_count} "
                f"detections {no_blur_boxes}"
            )
            print(
                f"  3x3 blur: {blur_count} "
                f"detections {blur_boxes}"
            )
            print(f"  Status: {status}")
            print(f"  Geometry: {geometry}")

            results.append(
                {
                    "condition": condition,
                    "colour": colour,
                    "no_blur_count": no_blur_count,
                    "blur_count": blur_count,
                    "no_blur_boxes": str(no_blur_boxes),
                    "blur_boxes": str(blur_boxes),
                    "centre_delta_px": centre_error,
                    "width_delta_px": width_difference,
                    "height_delta_px": height_difference,
                    "status": status,
                }
            )

    csv_path = OUTPUT_DIR / "cross_condition_results.csv"

    fieldnames = [
        "condition",
        "colour",
        "no_blur_count",
        "blur_count",
        "no_blur_boxes",
        "blur_boxes",
        "centre_delta_px",
        "width_delta_px",
        "height_delta_px",
        "status",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    # ========================================================
    # SUMMARY
    # ========================================================

    status_counts = {}

    for row in results:
        status = row["status"]

        status_counts[status] = (
            status_counts.get(status, 0) + 1
        )

    stable_counts = sum(
        row["no_blur_count"] == row["blur_count"]
        for row in results
    )

    changed_counts = sum(
        row["no_blur_count"] != row["blur_count"]
        for row in results
    )

    print("\n" + "=" * 75)
    print("CROSS-CONDITION VALIDATION SUMMARY")
    print("=" * 75)

    print(f"Total evaluations: {len(results)}")
    print(f"Stable detection counts: {stable_counts}")
    print(f"Changed detection counts: {changed_counts}")

    print("\nClassification breakdown:")

    for status, count in sorted(status_counts.items()):
        print(f"{status}: {count}")

    print(f"\nCSV report: {csv_path}")
    print("\n===== VALIDATION COMPLETE =====")


if __name__ == "__main__":
    main()

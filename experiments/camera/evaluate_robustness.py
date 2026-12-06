import sys
import cv2
import numpy as np

from pathlib import Path

# Allow importing the existing camera segmentation module.
CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as segmentation


# ============================================================
# AUTOMOU M5.4: PERCEPTION ROBUSTNESS EVALUATOR
# ============================================================

INPUT_DIR = CAMERA_DIR / "results" / "robustness"

OUTPUT_DIR = INPUT_DIR / "evaluated"

TEST_IMAGES = [
    "baseline",
    "gaussian_noise",
    "motion_blur",
    "shadow",
    "occlusion"
]


def count_regions(mask):
    """Count grouped obstacle regions using existing logic."""

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area >= segmentation.MIN_CONTOUR_AREA:
            boxes.append(
                cv2.boundingRect(contour)
            )

    grouped = segmentation.group_boxes(boxes)

    return len(boxes), len(grouped)


def evaluate_image(image_path):
    """Run the existing HSV segmentation on one image."""

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Red detection.
    red_low = segmentation.create_mask(
        hsv,
        segmentation.RED_LOW_LOWER,
        segmentation.RED_LOW_UPPER
    )

    red_high = segmentation.create_mask(
        hsv,
        segmentation.RED_HIGH_LOWER,
        segmentation.RED_HIGH_UPPER
    )

    red_mask = cv2.bitwise_or(
        red_low,
        red_high
    )

    # Green detection.
    green_mask = segmentation.create_mask(
        hsv,
        segmentation.GREEN_LOWER,
        segmentation.GREEN_UPPER
    )

    # Blue detection.
    blue_mask = segmentation.create_mask(
        hsv,
        segmentation.BLUE_LOWER,
        segmentation.BLUE_UPPER
    )

    masks = {
        "red": segmentation.clean_mask(red_mask),
        "green": segmentation.clean_mask(green_mask),
        "blue": segmentation.clean_mask(blue_mask)
    }

    results = {}

    for colour, mask in masks.items():
        original, grouped = count_regions(mask)

        results[colour] = {
            "contours": original,
            "regions": grouped
        }

    return image, masks, results


def save_visualization(image, masks, name):
    """Save an annotated detection image."""

    output = image.copy()

    colours = {
        "red": (0, 0, 255),
        "green": (0, 255, 0),
        "blue": (255, 0, 0)
    }

    for colour, mask in masks.items():
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        boxes = []

        for contour in contours:
            if cv2.contourArea(contour) >= (
                segmentation.MIN_CONTOUR_AREA
            ):
                boxes.append(
                    cv2.boundingRect(contour)
                )

        grouped = segmentation.group_boxes(boxes)

        for index, box in enumerate(grouped, start=1):
            x, y, width, height = box

            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                colours[colour],
                3
            )

            cv2.putText(
                output,
                f"{colour.upper()} {index}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colours[colour],
                2
            )

    output_path = OUTPUT_DIR / f"{name}_detections.png"

    if not cv2.imwrite(str(output_path), output):
        raise RuntimeError(
            f"Could not save {output_path}"
        )


def main():
    print("===== AUTOMOU M5.4 PERCEPTION EVALUATION =====")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = {}

    for name in TEST_IMAGES:
        print(f"\n===== TEST: {name.upper()} =====")

        image_path = INPUT_DIR / f"{name}.png"

        image, masks, results = evaluate_image(image_path)

        all_results[name] = results

        for colour, values in results.items():
            print(
                f"{colour.upper()}: "
                f"contours={values['contours']}, "
                f"grouped regions={values['regions']}"
            )

        save_visualization(
            image,
            masks,
            name
        )

    # Compare degraded images with the baseline.
    baseline = all_results["baseline"]

    print("\n===== ROBUSTNESS COMPARISON =====")

    for name in TEST_IMAGES[1:]:
        print(f"\n{name.upper()}")

        for colour in ("red", "green", "blue"):
            expected = baseline[colour]["regions"]
            detected = all_results[name][colour]["regions"]

            if expected == 0:
                status = "NO BASELINE DETECTION"
            elif detected == expected:
                status = "MATCH"
            elif detected < expected:
                status = "DETECTION LOSS"
            else:
                status = "EXTRA REGIONS"

            print(
                f"{colour.upper()}: "
                f"baseline={expected}, "
                f"detected={detected}, "
                f"status={status}"
            )

    print("\n===== EVALUATION COMPLETE =====")
    print("Results:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

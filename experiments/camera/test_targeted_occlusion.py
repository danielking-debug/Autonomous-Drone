import cv2
import csv
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = BASE_DIR / "obstacle_scene.png"

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "robustness"
    / "targeted_occlusion"
)

OCCLUSION_LEVELS = [0.10, 0.25, 0.50, 0.75]

# Baseline bounding boxes: x, y, width, height.
GROUND_TRUTH = {
    "RED": (1198, 371, 82, 142),
    "GREEN": (502, 356, 280, 140),
    "BLUE": (42, 388, 111, 120),
}

HSV_RANGES = {
    "RED": [
        ([0, 20, 20], [5, 255, 255]),
        ([175, 20, 20], [179, 255, 255]),
    ],
    "GREEN": [
        ([50, 40, 40], [70, 255, 255]),
    ],
    "BLUE": [
        ([105, 40, 40], [135, 255, 255]),
    ],
}

MIN_CONTOUR_AREA = 300


def load_baseline():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    return image


def create_colour_mask(hsv, colour):
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for lower, upper in HSV_RANGES[colour]:
        mask = cv2.inRange(
            hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )

        combined = cv2.bitwise_or(combined, mask)

    return combined


def detect_obstacles(image, colour):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask = create_colour_mask(hsv, colour)

    kernel = np.ones((5, 5), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes = []

    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue

        boxes.append(cv2.boundingRect(contour))

    return boxes


def create_occlusion(image, colour, fraction):
    result = image.copy()

    x, y, width, height = GROUND_TRUTH[colour]

    occlusion_width = max(
        1,
        int(width * fraction),
    )

    occlusion_height = max(
        1,
        int(height * fraction),
    )

    # Place the obstruction around the centre of the target.
    x1 = x + (width - occlusion_width) // 2
    y1 = y + (height - occlusion_height) // 2

    x2 = min(x1 + occlusion_width, image.shape[1])
    y2 = min(y1 + occlusion_height, image.shape[0])

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        (0, 0, 0),
        thickness=-1,
    )

    return result


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline = load_baseline()

    results = []

    for colour in GROUND_TRUTH:

        print(f"\n===== {colour} OCCLUSION =====")

        for fraction in OCCLUSION_LEVELS:

            image = create_occlusion(
                baseline,
                colour,
                fraction,
            )

            boxes = detect_obstacles(
                image,
                colour,
            )

            result = {
                "colour": colour,
                "occlusion_fraction": fraction,
                "detections": len(boxes),
                "boxes": str(boxes),
            }

            results.append(result)

            print(
                f"{fraction * 100:.0f}% occlusion | "
                f"detections={len(boxes)} | "
                f"boxes={boxes}"
            )

            filename = (
                f"{colour.lower()}_"
                f"{int(fraction * 100)}.png"
            )

            cv2.imwrite(
                str(OUTPUT_DIR / filename),
                image,
            )

    csv_path = OUTPUT_DIR / "occlusion_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "colour",
                "occlusion_fraction",
                "detections",
                "boxes",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n===== OCCLUSION EXPERIMENT COMPLETE =====")
    print("CSV:", csv_path)
    print("Images:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

import csv
import cv2
import numpy as np
from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent

IMAGE_PATH = CAMERA_DIR / "obstacle_scene.png"

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "background_false_positives"
)

MIN_CONTOUR_AREA = 300
KERNEL_SIZE = 5
EXCLUSION_MARGIN = 15

# Baseline obstacle bounding boxes: x, y, width, height.
OBSTACLES = {
    "RED": (1198, 371, 82, 142),
    "GREEN": (502, 356, 280, 140),
    "BLUE": (42, 388, 111, 120),
}

COLOUR_RANGES = {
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


def create_background_mask(height, width):
    background = np.ones((height, width), dtype=np.uint8) * 255

    for x, y, box_width, box_height in OBSTACLES.values():
        x1 = max(0, x - EXCLUSION_MARGIN)
        y1 = max(0, y - EXCLUSION_MARGIN)
        x2 = min(width, x + box_width + EXCLUSION_MARGIN)
        y2 = min(height, y + box_height + EXCLUSION_MARGIN)

        background[y1:y2, x1:x2] = 0

    return background


def create_colour_mask(hsv, colour):
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for lower, upper in COLOUR_RANGES[colour]:
        mask = cv2.inRange(
            hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )

        combined = cv2.bitwise_or(combined, mask)

    return combined


def evaluate_colour(hsv, background_mask, colour):
    raw_mask = create_colour_mask(hsv, colour)

    # Restrict evaluation to the background, excluding known obstacles.
    background_pixels = cv2.bitwise_and(
        raw_mask,
        background_mask,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (KERNEL_SIZE, KERNEL_SIZE),
    )

    cleaned = cv2.morphologyEx(
        background_pixels,
        cv2.MORPH_OPEN,
        kernel,
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel,
    )

    # Reapply the exclusion mask after morphology.
    cleaned = cv2.bitwise_and(cleaned, background_mask)

    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    detections = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA:
            continue

        x, y, width, height = cv2.boundingRect(contour)

        detections.append({
            "area": round(area, 2),
            "box": (x, y, width, height),
        })

    return cleaned, detections


def main():
    print("===== AUTOMOU M5.5 BACKGROUND FALSE-POSITIVE TEST =====")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    height, width = image.shape[:2]

    print("Image:", IMAGE_PATH)
    print("Resolution:", f"{width}x{height}")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    background_mask = create_background_mask(height, width)

    visualization = image.copy()

    # Mark excluded obstacle regions.
    for name, (x, y, box_width, box_height) in OBSTACLES.items():
        x1 = max(0, x - EXCLUSION_MARGIN)
        y1 = max(0, y - EXCLUSION_MARGIN)
        x2 = min(width - 1, x + box_width + EXCLUSION_MARGIN)
        y2 = min(height - 1, y + box_height + EXCLUSION_MARGIN)

        cv2.rectangle(
            visualization,
            (x1, y1),
            (x2, y2),
            (128, 128, 128),
            2,
        )

    results = []

    for colour in COLOUR_RANGES:
        cleaned, detections = evaluate_colour(
            hsv,
            background_mask,
            colour,
        )

        pixels = cv2.countNonZero(cleaned)

        print(f"\n===== {colour} =====")
        print("Background colour pixels:", pixels)
        print("Valid detections:", len(detections))

        for index, detection in enumerate(detections, start=1):
            print(f"Detection {index}:")
            print("Bounding box:", detection["box"])
            print("Contour area:", detection["area"])

            x, y, box_width, box_height = detection["box"]

            cv2.rectangle(
                visualization,
                (x, y),
                (x + box_width, y + box_height),
                (0, 0, 255),
                3,
            )

            cv2.putText(
                visualization,
                f"{colour} FALSE POSITIVE",
                (x, max(y - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

        results.append({
            "colour": colour,
            "background_pixels": pixels,
            "detections": len(detections),
            "result": (
                "NO FALSE POSITIVE"
                if len(detections) == 0
                else "FALSE POSITIVE DETECTED"
            ),
        })

    csv_path = OUTPUT_DIR / "background_false_positive_results.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "colour",
                "background_pixels",
                "detections",
                "result",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    image_path = OUTPUT_DIR / "background_false_positive_visualization.png"

    if not cv2.imwrite(str(image_path), visualization):
        raise RuntimeError("Could not save visualization.")

    print("\n===== SUMMARY =====")

    for result in results:
        print(
            f"{result['colour']}: "
            f"{result['detections']} detections | "
            f"{result['result']}"
        )

    print("\nCSV:", csv_path)
    print("Visualization:", image_path)
    print("\n===== EVALUATION COMPLETE =====")


if __name__ == "__main__":
    main()

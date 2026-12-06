import csv
import cv2
import numpy as np

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = BASE_DIR / "obstacle_scene.png"

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "robustness"
    / "edge_occlusion"
)

OCCLUSION_LEVELS = [0.10, 0.25, 0.50, 0.75]

GROUND_TRUTH = {
    "RED": (1198, 371, 82, 142),
    "GREEN": (502, 356, 280, 140),
    "BLUE": (42, 388, 111, 120),
}

EDGES = ["LEFT", "RIGHT", "TOP", "BOTTOM"]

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


def create_colour_mask(image, colour):
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    combined = np.zeros(
        hsv.shape[:2],
        dtype=np.uint8,
    )

    for lower, upper in HSV_RANGES[colour]:

        mask = cv2.inRange(
            hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )

        combined = cv2.bitwise_or(
            combined,
            mask,
        )

    kernel = np.ones((5, 5), dtype=np.uint8)

    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_OPEN,
        kernel,
    )

    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_CLOSE,
        kernel,
    )

    return combined


def detect_obstacles(image, colour):
    mask = create_colour_mask(
        image,
        colour,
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

        boxes.append(
            cv2.boundingRect(contour)
        )

    return boxes


def create_edge_occlusion(image, colour, edge, fraction):
    result = image.copy()

    x, y, width, height = GROUND_TRUTH[colour]

    if edge in ["LEFT", "RIGHT"]:
        covered = max(1, int(width * fraction))

        if edge == "LEFT":
            x1, x2 = x, x + covered
        else:
            x1, x2 = x + width - covered, x + width

        y1, y2 = y, y + height

    else:
        covered = max(1, int(height * fraction))

        if edge == "TOP":
            y1, y2 = y, y + covered
        else:
            y1, y2 = y + height - covered, y + height

        x1, x2 = x, x + width

    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(image.shape[1], x2)
    y2 = min(image.shape[0], y2)

    cv2.rectangle(
        result,
        (x1, y1),
        (x2 - 1, y2 - 1),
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

        print(f"\n===== {colour} =====")

        for edge in EDGES:

            for fraction in OCCLUSION_LEVELS:

                image = create_edge_occlusion(
                    baseline,
                    colour,
                    edge,
                    fraction,
                )

                boxes = detect_obstacles(
                    image,
                    colour,
                )

                filename = (
                    f"{colour.lower()}_"
                    f"{edge.lower()}_"
                    f"{int(fraction * 100)}.png"
                )

                cv2.imwrite(
                    str(OUTPUT_DIR / filename),
                    image,
                )

                result = {
                    "colour": colour,
                    "edge": edge,
                    "occlusion_percent": int(fraction * 100),
                    "detections": len(boxes),
                    "boxes": str(boxes),
                }

                results.append(result)

                print(
                    f"{edge} | "
                    f"{fraction * 100:.0f}% | "
                    f"detections={len(boxes)} | "
                    f"boxes={boxes}"
                )

    csv_path = OUTPUT_DIR / "edge_occlusion_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "colour",
                "edge",
                "occlusion_percent",
                "detections",
                "boxes",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n===== EDGE OCCLUSION COMPLETE =====")
    print("CSV:", csv_path)
    print("Images:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

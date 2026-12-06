import csv
import cv2
import numpy as np

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = BASE_DIR / "obstacle_scene.png"

OCCLUSION_DIR = (
    BASE_DIR
    / "results"
    / "robustness"
    / "targeted_occlusion"
)

OUTPUT_DIR = OCCLUSION_DIR

COLOURS = ["RED", "GREEN", "BLUE"]

OCCLUSION_LEVELS = [10, 25, 50, 75]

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


def create_colour_mask(image, colour):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask = np.zeros(
        hsv.shape[:2],
        dtype=np.uint8,
    )

    for lower, upper in HSV_RANGES[colour]:
        current = cv2.inRange(
            hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )

        mask = cv2.bitwise_or(mask, current)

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

    return mask


def detect_boxes(mask):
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


def visible_ground_truth(mask):
    points = cv2.findNonZero(mask)

    if points is None:
        return None

    return cv2.boundingRect(points)


def enclosing_box(boxes):
    if not boxes:
        return None

    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)

    x2 = max(
        box[0] + box[2]
        for box in boxes
    )

    y2 = max(
        box[1] + box[3]
        for box in boxes
    )

    return (
        x1,
        y1,
        x2 - x1,
        y2 - y1,
    )


def calculate_iou(box_a, box_b):
    if box_a is None or box_b is None:
        return 0.0

    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)

    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
        intersection_width * intersection_height
    )

    area_a = aw * ah
    area_b = bw * bh

    union = area_a + area_b - intersection

    if union == 0:
        return 0.0

    return intersection / union


def calculate_pixel_metrics(mask, boxes):
    detection_region = np.zeros(
        mask.shape,
        dtype=np.uint8,
    )

    for x, y, width, height in boxes:
        cv2.rectangle(
            detection_region,
            (x, y),
            (x + width - 1, y + height - 1),
            255,
            thickness=-1,
        )

    obstacle_pixels = cv2.countNonZero(mask)

    detected_pixels = cv2.countNonZero(
        cv2.bitwise_and(
            mask,
            detection_region,
        )
    )

    detection_area = cv2.countNonZero(
        detection_region
    )

    precision = (
        detected_pixels / detection_area
        if detection_area > 0
        else 0.0
    )

    recall = (
        detected_pixels / obstacle_pixels
        if obstacle_pixels > 0
        else 0.0
    )

    return precision, recall


def evaluate(image, colour):
    mask = create_colour_mask(
        image,
        colour,
    )

    boxes = detect_boxes(mask)

    reference_box = visible_ground_truth(mask)
    predicted_box = enclosing_box(boxes)

    iou = calculate_iou(
        predicted_box,
        reference_box,
    )

    precision, recall = calculate_pixel_metrics(
        mask,
        boxes,
    )

    return {
        "detections": len(boxes),
        "reference_box": reference_box,
        "predicted_box": predicted_box,
        "iou": iou,
        "pixel_precision": precision,
        "pixel_recall": recall,
        "visible_pixels": cv2.countNonZero(mask),
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline = cv2.imread(
        str(INPUT_IMAGE)
    )

    if baseline is None:
        raise FileNotFoundError(INPUT_IMAGE)

    results = []

    print("\n===== OCCLUSION LOCALISATION ACCURACY =====")

    for colour in COLOURS:

        print(f"\n===== {colour} =====")

        for level in OCCLUSION_LEVELS:

            filename = (
                f"{colour.lower()}_{level}.png"
            )

            image_path = OCCLUSION_DIR / filename

            image = cv2.imread(
                str(image_path)
            )

            if image is None:
                raise FileNotFoundError(image_path)

            metrics = evaluate(
                image,
                colour,
            )

            result = {
                "colour": colour,
                "occlusion_percent": level,
                "detections": metrics["detections"],
                "visible_pixels": metrics["visible_pixels"],
                "reference_box": metrics["reference_box"],
                "predicted_box": metrics["predicted_box"],
                "bbox_iou": round(metrics["iou"], 4),
                "pixel_precision": round(
                    metrics["pixel_precision"], 4
                ),
                "pixel_recall": round(
                    metrics["pixel_recall"], 4
                ),
            }

            results.append(result)

            print(
                f"{level}% occlusion | "
                f"detections={metrics['detections']} | "
                f"IoU={metrics['iou']:.4f} | "
                f"precision={metrics['pixel_precision']:.4f} | "
                f"recall={metrics['pixel_recall']:.4f}"
            )

            print(
                "Reference box:",
                metrics["reference_box"],
            )

            print(
                "Detected box:",
                metrics["predicted_box"],
            )

    csv_path = (
        OUTPUT_DIR
        / "occlusion_accuracy_results.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n===== EVALUATION COMPLETE =====")
    print("Results:", csv_path)


if __name__ == "__main__":
    main()

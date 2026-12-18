from pathlib import Path
from ultralytics import YOLO


MODEL_PATH = (
    "runs/detect/experiments/yolo/training/"
    "baseline_10_epochs/weights/best.pt"
)

DATASET_DIR = Path(
    "experiments/yolo/dataset_generation/dataset_split"
)

IMAGE_DIR = DATASET_DIR / "images" / "test"
LABEL_DIR = DATASET_DIR / "labels" / "test"

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960
IMAGE_SIZE = 416

CONFIDENCE = 0.10
IOU_THRESHOLD = 0.50

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}


def load_labels(path):

    boxes = []

    with open(path) as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            cx = float(values[1]) * IMAGE_WIDTH
            cy = float(values[2]) * IMAGE_HEIGHT
            w = float(values[3]) * IMAGE_WIDTH
            h = float(values[4]) * IMAGE_HEIGHT

            boxes.append({
                "class_id": class_id,
                "box": [
                    cx - w / 2,
                    cy - h / 2,
                    cx + w / 2,
                    cy + h / 2,
                ],
            })

    return boxes


def calculate_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1) * max(0, y2 - y1)
    )

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union else 0.0


def find_false_positives(ground_truth, predictions):

    candidates = []

    for gt_index, gt in enumerate(ground_truth):

        for pred_index, pred in enumerate(predictions):

            if gt["class_id"] != pred["class_id"]:
                continue

            iou = calculate_iou(gt["box"], pred["box"])

            if iou >= IOU_THRESHOLD:
                candidates.append((iou, gt_index, pred_index))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()

    for iou, gt_index, pred_index in candidates:

        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)

    false_positives = [
        pred
        for index, pred in enumerate(predictions)
        if index not in matched_predictions
    ]

    return false_positives


def main():

    model = YOLO(MODEL_PATH)

    images = sorted(IMAGE_DIR.glob("*.png"))

    total_false_positives = 0

    print("\n========== FALSE POSITIVE ANALYSIS ==========")
    print(f"Confidence threshold: {CONFIDENCE}")
    print(f"IoU threshold: {IOU_THRESHOLD}")

    for image_path in images:

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        ground_truth = load_labels(label_path)

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False,
        )[0]

        predictions = []

        for detection in result.boxes:

            class_id = int(detection.cls[0])

            predictions.append({
                "class_id": class_id,
                "confidence": float(detection.conf[0]),
                "box": detection.xyxy[0].tolist(),
            })

        false_positives = find_false_positives(
            ground_truth,
            predictions,
        )

        if not false_positives:
            continue

        print(f"\nImage: {image_path.name}")

        for fp in false_positives:

            class_name = CLASS_NAMES.get(
                fp["class_id"],
                "unknown",
            )

            box = [round(v, 1) for v in fp["box"]]

            x1, y1, x2, y2 = fp["box"]

            centre_x = (x1 + x2) / 2
            centre_y = (y1 + y2) / 2

            print(f"  Class: {class_name}")
            print(f"  Confidence: {fp['confidence']:.4f}")
            print(f"  Bounding box: {box}")
            print(
                f"  Centre: "
                f"({centre_x:.1f}, {centre_y:.1f})"
            )

            total_false_positives += 1

    print("\n========== FINAL SUMMARY ==========")
    print(f"False positives: {total_false_positives}")
    print("===================================")


if __name__ == "__main__":
    main()

import math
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

# Detect low-confidence candidates for diagnosis.
CONFIDENCE = 0.01

RED_CUBE_CLASS_ID = 0
IOU_THRESHOLD = 0.50


def load_red_labels(label_path):

    boxes = []

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            if class_id != RED_CUBE_CLASS_ID:
                continue

            cx = float(values[1]) * IMAGE_WIDTH
            cy = float(values[2]) * IMAGE_HEIGHT

            width = float(values[3]) * IMAGE_WIDTH
            height = float(values[4]) * IMAGE_HEIGHT

            boxes.append([
                cx - width / 2,
                cy - height / 2,
                cx + width / 2,
                cy + height / 2,
            ])

    return boxes


def calculate_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1) * max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0])
        * max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def main():

    model = YOLO(MODEL_PATH)

    images = sorted(IMAGE_DIR.glob("*.png"))

    total_ground_truth = 0
    missed = 0
    detected = 0

    print("\n========== RED CUBE FAILURE ANALYSIS ==========")
    print(f"Test images: {len(images)}")
    print(f"Diagnostic confidence: {CONFIDENCE}")
    print(f"IoU threshold: {IOU_THRESHOLD}")

    for image_path in images:

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        ground_truth = load_red_labels(label_path)

        if not ground_truth:
            continue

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

            if class_id != RED_CUBE_CLASS_ID:
                continue

            predictions.append({
                "confidence": float(detection.conf[0]),
                "box": detection.xyxy[0].tolist(),
            })

        for index, gt_box in enumerate(ground_truth, start=1):

            total_ground_truth += 1

            candidates = []

            for prediction in predictions:

                iou = calculate_iou(
                    gt_box,
                    prediction["box"],
                )

                candidates.append({
                    "confidence": prediction["confidence"],
                    "iou": iou,
                })

            best = max(
                candidates,
                key=lambda item: item["iou"],
                default=None,
            )

            print(f"\nImage: {image_path.name}")
            print(f"Red cube instance: {index}")
            print(f"Ground truth box: {[round(v, 1) for v in gt_box]}")

            if best is None:

                print("Diagnosis: NO RED CUBE PREDICTION")
                missed += 1
                continue

            print(f"Best candidate confidence: {best['confidence']:.4f}")
            print(f"Best candidate IoU: {best['iou']:.4f}")

            if best["iou"] >= IOU_THRESHOLD:

                print("Diagnosis: SUCCESSFUL MATCH")
                detected += 1

            else:

                print("Diagnosis: LOCALISATION FAILURE")
                missed += 1

    print("\n========== FINAL SUMMARY ==========")
    print(f"Ground-truth red cubes: {total_ground_truth}")
    print(f"Successful matches:    {detected}")
    print(f"Unmatched cubes:        {missed}")

    if total_ground_truth:
        print(
            f"Diagnostic recall:     "
            f"{detected / total_ground_truth * 100:.2f}%"
        )

    print("===================================")


if __name__ == "__main__":
    main()

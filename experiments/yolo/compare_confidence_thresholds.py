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

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}

CONFIDENCE_THRESHOLDS = [0.01, 0.05, 0.10, 0.15, 0.25]
IOU_THRESHOLD = 0.50

# Run inference once at a low confidence threshold.
# Higher thresholds are applied to these same predictions.
INFERENCE_CONFIDENCE = 0.001


def load_labels(label_path):

    ground_truth = []

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            cx = float(values[1]) * IMAGE_WIDTH
            cy = float(values[2]) * IMAGE_HEIGHT

            width = float(values[3]) * IMAGE_WIDTH
            height = float(values[4]) * IMAGE_HEIGHT

            ground_truth.append({
                "class_id": class_id,
                "box": [
                    cx - width / 2,
                    cy - height / 2,
                    cx + width / 2,
                    cy + height / 2,
                ],
            })

    return ground_truth


def calculate_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0]) *
        max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0]) *
        max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def match_detections(ground_truth, predictions):

    candidates = []

    for gt_index, gt in enumerate(ground_truth):

        for pred_index, pred in enumerate(predictions):

            if gt["class_id"] != pred["class_id"]:
                continue

            iou = calculate_iou(
                gt["box"],
                pred["box"],
            )

            if iou >= IOU_THRESHOLD:

                candidates.append((
                    iou,
                    gt_index,
                    pred_index,
                ))

    # Match highest-IoU pairs first.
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

    return matched_gt, matched_predictions


def evaluate_threshold(image_data, threshold):

    results = {
        class_id: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for class_id in CLASS_NAMES
    }

    for item in image_data:

        ground_truth = item["ground_truth"]

        predictions = [
            pred for pred in item["predictions"]
            if pred["confidence"] >= threshold
        ]

        matched_gt, matched_predictions = match_detections(
            ground_truth,
            predictions,
        )

        for index, gt in enumerate(ground_truth):

            class_id = gt["class_id"]

            if index in matched_gt:
                results[class_id]["tp"] += 1
            else:
                results[class_id]["fn"] += 1

        for index, pred in enumerate(predictions):

            class_id = pred["class_id"]

            if index not in matched_predictions:
                results[class_id]["fp"] += 1

    return results


def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return precision, recall, f1


def main():

    print("Loading trained YOLO model...")

    model = YOLO(MODEL_PATH)

    images = sorted(IMAGE_DIR.glob("*.png"))

    image_data = []

    print(f"Test images: {len(images)}")
    print("Running inference once per image...")

    for image_path in images:

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            print(f"WARNING: Missing labels: {label_path.name}")
            continue

        ground_truth = load_labels(label_path)

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=INFERENCE_CONFIDENCE,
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

        image_data.append({
            "name": image_path.name,
            "ground_truth": ground_truth,
            "predictions": predictions,
        })

    print(f"Images evaluated: {len(image_data)}")

    print("\n========== CONFIDENCE COMPARISON ==========")
    print(f"IoU threshold: {IOU_THRESHOLD:.2f}")

    for threshold in CONFIDENCE_THRESHOLDS:

        results = evaluate_threshold(image_data, threshold)

        total_tp = sum(v["tp"] for v in results.values())
        total_fp = sum(v["fp"] for v in results.values())
        total_fn = sum(v["fn"] for v in results.values())

        precision, recall, f1 = calculate_metrics(
            total_tp,
            total_fp,
            total_fn,
        )

        print(f"\nConfidence threshold: {threshold:.2f}")

        print(
            f"Overall: TP={total_tp} "
            f"FP={total_fp} "
            f"FN={total_fn}"
        )

        print(
            f"Precision={precision:.4f} "
            f"Recall={recall:.4f} "
            f"F1={f1:.4f}"
        )

        for class_id, name in CLASS_NAMES.items():

            values = results[class_id]

            p, r, class_f1 = calculate_metrics(
                values["tp"],
                values["fp"],
                values["fn"],
            )

            print(
                f"  {name:16} "
                f"TP={values['tp']:2} "
                f"FP={values['fp']:2} "
                f"FN={values['fn']:2} "
                f"P={p:.3f} "
                f"R={r:.3f} "
                f"F1={class_f1:.3f}"
            )

    print("\n========== EXPERIMENT COMPLETE ==========")


if __name__ == "__main__":
    main()

import argparse
import math
import statistics
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

DEFAULT_MODEL_PATH = (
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

FX = 539.9363
FY = 539.9364
CX = 640.0
CY = 480.0

DEFAULT_IMAGE_SIZE = 416
CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}


# ==========================================
# LOAD GROUND-TRUTH LABELS
# ==========================================

def load_labels(label_path):

    ground_truth = []

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            center_x = float(values[1]) * IMAGE_WIDTH
            center_y = float(values[2]) * IMAGE_HEIGHT

            width = float(values[3]) * IMAGE_WIDTH
            height = float(values[4]) * IMAGE_HEIGHT

            ground_truth.append({
                "class_id": class_id,
                "box": [
                    center_x - width / 2,
                    center_y - height / 2,
                    center_x + width / 2,
                    center_y + height / 2,
                ],
            })

    return ground_truth


# ==========================================
# IOU
# ==========================================

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)

    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(
        0.0,
        intersection_x2 - intersection_x1,
    )

    intersection_height = max(
        0.0,
        intersection_y2 - intersection_y1,
    )

    intersection_area = (
        intersection_width * intersection_height
    )

    area_a = (
        max(0.0, ax2 - ax1)
        * max(0.0, ay2 - ay1)
    )

    area_b = (
        max(0.0, bx2 - bx1)
        * max(0.0, by2 - by1)
    )

    union = area_a + area_b - intersection_area

    if union <= 0:
        return 0.0

    return intersection_area / union


# ==========================================
# BEARING
# ==========================================

def calculate_bearing(center_x, center_y):

    horizontal = math.degrees(
        math.atan2(center_x - CX, FX)
    )

    vertical = math.degrees(
        math.atan2(CY - center_y, FY)
    )

    return horizontal, vertical


# ==========================================
# BOX MATCHING
# ==========================================

def match_boxes(ground_truth, predictions):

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
                    pred["confidence"],
                    gt_index,
                    pred_index,
                ))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()
    matches = []

    for iou, confidence, gt_index, pred_index in candidates:

        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)

        matches.append((
            ground_truth[gt_index],
            predictions[pred_index],
            iou,
        ))

    false_negatives = len(ground_truth) - len(matched_gt)

    false_positives = (
        len(predictions) - len(matched_predictions)
    )

    return matches, false_positives, false_negatives


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="YOLO obstacle localisation evaluation"
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        help="Path to YOLO model checkpoint",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        choices=[256, 320, 416],
        help="YOLO inference image size",
    )

    args = parser.parse_args()

    model_path = Path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Test image directory not found: {IMAGE_DIR}"
        )

    model = YOLO(str(model_path))

    images = sorted(IMAGE_DIR.glob("*.png"))

    if not images:
        raise RuntimeError("No test images found.")

    class_results = defaultdict(
        lambda: {
            "ious": [],
            "pixel_errors": [],
            "horizontal_errors": [],
            "vertical_errors": [],
            "width_errors": [],
            "height_errors": [],
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    print("\n========== IoU LOCALISATION VALIDATION ==========")
    print(f"Model: {model_path}")
    print(f"Images: {len(images)}")
    print(f"Inference image size: {args.imgsz}")
    print(f"Confidence threshold: {CONFIDENCE}")
    print(f"IoU threshold: {IOU_THRESHOLD}")

    # ======================================
    # PROCESS TEST IMAGES
    # ======================================

    for image_path in images:

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            print(f"Missing label: {label_path}")
            continue

        ground_truth = load_labels(label_path)

        result = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False,
        )[0]

        predictions = []

        for detection in result.boxes:

            predictions.append({
                "class_id": int(detection.cls[0]),
                "confidence": float(detection.conf[0]),
                "box": detection.xyxy[0].tolist(),
            })

        matches, fp, fn = match_boxes(
            ground_truth,
            predictions,
        )

        total_tp += len(matches)
        total_fp += fp
        total_fn += fn

        # ==================================
        # LOCALISATION ERRORS
        # ==================================

        for gt, pred, iou in matches:

            class_id = gt["class_id"]
            name = CLASS_NAMES[class_id]

            gx1, gy1, gx2, gy2 = gt["box"]
            px1, py1, px2, py2 = pred["box"]

            gt_cx = (gx1 + gx2) / 2
            gt_cy = (gy1 + gy2) / 2

            pred_cx = (px1 + px2) / 2
            pred_cy = (py1 + py2) / 2

            pixel_error = math.hypot(
                pred_cx - gt_cx,
                pred_cy - gt_cy,
            )

            gt_h, gt_v = calculate_bearing(gt_cx, gt_cy)

            pred_h, pred_v = calculate_bearing(
                pred_cx,
                pred_cy,
            )

            values = class_results[name]

            values["ious"].append(iou)
            values["pixel_errors"].append(pixel_error)

            values["horizontal_errors"].append(
                abs(pred_h - gt_h)
            )

            values["vertical_errors"].append(
                abs(pred_v - gt_v)
            )

            gt_width = gx2 - gx1
            gt_height = gy2 - gy1

            pred_width = px2 - px1
            pred_height = py2 - py1

            values["width_errors"].append(
                abs(pred_width - gt_width)
            )

            values["height_errors"].append(
                abs(pred_height - gt_height)
            )

            values["tp"] += 1

        # ==================================
        # PER-CLASS FP AND FN
        # ==================================

        for class_id, name in CLASS_NAMES.items():

            class_fp = sum(
                1 for pred in predictions
                if pred["class_id"] == class_id
            )

            class_fn = sum(
                1 for gt in ground_truth
                if gt["class_id"] == class_id
            )

            matched_class = sum(
                1 for gt, pred, _ in matches
                if gt["class_id"] == class_id
            )

            class_results[name]["fp"] += (
                class_fp - matched_class
            )

            class_results[name]["fn"] += (
                class_fn - matched_class
            )

    # ======================================
    # OVERALL RESULTS
    # ======================================

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    print("\n========== OVERALL RESULTS ==========")

    print(f"True positives:  {total_tp}")
    print(f"False positives: {total_fp}")
    print(f"False negatives: {total_fn}")

    print(f"Precision:       {precision:.4f}")
    print(f"Recall:          {recall:.4f}")

    # ======================================
    # CLASS RESULTS
    # ======================================

    for name, values in class_results.items():

        print(f"\n{name}")

        print(
            f"  TP={values['tp']} "
            f"FP={values['fp']} "
            f"FN={values['fn']}"
        )

        metrics = [
            ("ious", "Mean IoU", ""),
            ("pixel_errors", "Mean centre error", " px"),
            ("horizontal_errors", "Mean horizontal error", "°"),
            ("vertical_errors", "Mean vertical error", "°"),
            ("width_errors", "Mean width error", " px"),
            ("height_errors", "Mean height error", " px"),
        ]

        for key, label, unit in metrics:

            data = values[key]

            if data:
                print(
                    f"  {label}: "
                    f"{statistics.mean(data):.4f}{unit}"
                )

    print("\n==============================================")


if __name__ == "__main__":
    main()

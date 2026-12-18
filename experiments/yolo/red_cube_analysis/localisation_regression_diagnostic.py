import csv
import math
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("experiments/yolo/dataset_generation/dataset_split")
IMAGE_DIR = ROOT / "images/test"
LABEL_DIR = ROOT / "labels/test"

OUTPUT_DIR = Path("experiments/yolo/red_cube_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline": (
        "runs/detect/experiments/yolo/training/"
        "baseline_10_epochs/weights/best.pt"
    ),
    "first_expansion": (
        "runs/detect/experiments/yolo/training/"
        "red_cube_expansion_10_epochs/weights/best.pt"
    ),
    "targeted_expansion": (
        "runs/detect/experiments/yolo/training/"
        "red_cube_targeted_expansion_10_epochs/weights/best.pt"
    ),
}

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960

FX = 539.9363
FY = 539.9364
CX = 640.0
CY = 480.0

IMAGE_SIZE = 416
EVALUATION_CONFIDENCE = 0.25
DIAGNOSTIC_CONFIDENCE = 0.001
IOU_THRESHOLD = 0.50

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}


# ============================================================
# GEOMETRY
# ============================================================

def calculate_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def box_metrics(box):
    x1, y1, x2, y2 = box

    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    return {
        "cx": (x1 + x2) / 2,
        "cy": (y1 + y2) / 2,
        "width": width,
        "height": height,
        "aspect": width / height if height else 0,
        "left": x1,
        "top": y1,
        "right": x2,
        "bottom": y2,
    }


def bearing(cx, cy):
    horizontal = math.degrees(math.atan2(cx - CX, FX))
    vertical = math.degrees(math.atan2(CY - cy, FY))
    return horizontal, vertical


def edge_category(box):
    m = box_metrics(box)

    edges = []

    if m["left"] <= 1:
        edges.append("left")
    if m["right"] >= IMAGE_WIDTH - 1:
        edges.append("right")
    if m["top"] <= 1:
        edges.append("top")
    if m["bottom"] >= IMAGE_HEIGHT - 1:
        edges.append("bottom")

    if not edges:
        return "interior"

    return "+".join(edges)


def shape_category(box):
    m = box_metrics(box)

    if m["aspect"] < 0.75:
        return "tall_narrow"

    if m["aspect"] > 1.30:
        return "wide"

    return "regular"


# ============================================================
# DATA LOADING
# ============================================================

def load_ground_truth(path):
    objects = []

    for line in path.read_text().splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])

        cx = float(parts[1]) * IMAGE_WIDTH
        cy = float(parts[2]) * IMAGE_HEIGHT
        width = float(parts[3]) * IMAGE_WIDTH
        height = float(parts[4]) * IMAGE_HEIGHT

        box = [
            cx - width / 2,
            cy - height / 2,
            cx + width / 2,
            cy + height / 2,
        ]

        objects.append({
            "class_id": class_id,
            "box": box,
        })

    return objects


# ============================================================
# DETECTION
# ============================================================

def predict_image(model, image_path):
    result = model.predict(
        source=str(image_path),
        imgsz=IMAGE_SIZE,
        conf=DIAGNOSTIC_CONFIDENCE,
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

    return predictions


def best_candidate(ground_truth_box, predictions, class_id=None):
    candidates = []

    for prediction in predictions:
        if class_id is not None:
            if prediction["class_id"] != class_id:
                continue

        iou = calculate_iou(
            ground_truth_box,
            prediction["box"],
        )

        candidates.append((iou, prediction))

    if not candidates:
        return None, 0.0

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1]["confidence"],
        ),
        reverse=True,
    )

    return candidates[0][1], candidates[0][0]


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model_name, model_path, images):

    print(f"\nLoading model: {model_name}")
    model = YOLO(model_path)

    rows = []

    for image_path in images:
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        ground_truth = load_ground_truth(label_path)
        predictions = predict_image(model, image_path)

        red_objects = [
            obj for obj in ground_truth
            if obj["class_id"] == 0
        ]

        for index, gt in enumerate(red_objects):

            gt_box = gt["box"]
            gt_metrics = box_metrics(gt_box)

            red_prediction, red_iou = best_candidate(
                gt_box,
                predictions,
                class_id=0,
            )

            any_prediction, any_iou = best_candidate(
                gt_box,
                predictions,
            )

            row = {
                "model": model_name,
                "image": image_path.name,
                "gt_index": index,
                "gt_width": gt_metrics["width"],
                "gt_height": gt_metrics["height"],
                "gt_aspect": gt_metrics["aspect"],
                "gt_edge": edge_category(gt_box),
                "gt_shape": shape_category(gt_box),
                "red_candidate_exists": red_prediction is not None,
                "red_candidate_iou": red_iou,
                "any_candidate_iou": any_iou,
            }

            if red_prediction is not None:

                pred_box = red_prediction["box"]
                pred_metrics = box_metrics(pred_box)

                gt_h, gt_v = bearing(
                    gt_metrics["cx"],
                    gt_metrics["cy"],
                )

                pred_h, pred_v = bearing(
                    pred_metrics["cx"],
                    pred_metrics["cy"],
                )

                row.update({
                    "red_confidence": red_prediction["confidence"],
                    "red_iou": red_iou,
                    "red_tp_at_025": (
                        red_prediction["confidence"]
                        >= EVALUATION_CONFIDENCE
                        and red_iou >= IOU_THRESHOLD
                    ),
                    "pred_width": pred_metrics["width"],
                    "pred_height": pred_metrics["height"],
                    "pred_aspect": pred_metrics["aspect"],
                    "width_error": (
                        pred_metrics["width"] - gt_metrics["width"]
                    ),
                    "height_error": (
                        pred_metrics["height"] - gt_metrics["height"]
                    ),
                    "centre_error": math.hypot(
                        pred_metrics["cx"] - gt_metrics["cx"],
                        pred_metrics["cy"] - gt_metrics["cy"],
                    ),
                    "horizontal_error": abs(pred_h - gt_h),
                    "vertical_error": abs(pred_v - gt_v),
                    "pred_edge": edge_category(pred_box),
                })

            else:
                row.update({
                    "red_confidence": 0,
                    "red_iou": 0,
                    "red_tp_at_025": False,
                    "pred_width": 0,
                    "pred_height": 0,
                    "pred_aspect": 0,
                    "width_error": 0,
                    "height_error": 0,
                    "centre_error": 0,
                    "horizontal_error": 0,
                    "vertical_error": 0,
                    "pred_edge": "none",
                })

            if any_prediction is not None:
                row["best_any_class"] = CLASS_NAMES.get(
                    any_prediction["class_id"],
                    str(any_prediction["class_id"]),
                )
                row["best_any_confidence"] = any_prediction["confidence"]
            else:
                row["best_any_class"] = "none"
                row["best_any_confidence"] = 0

            rows.append(row)

    return rows


# ============================================================
# SUMMARY
# ============================================================

def average(rows, key):
    values = [
        row[key] for row in rows
        if row.get(key) is not None
    ]

    return sum(values) / len(values) if values else 0.0


def print_summary(model_name, rows):

    detected = [r for r in rows if r["red_tp_at_025"]]

    print("\n" + "=" * 72)
    print(f"MODEL: {model_name}")
    print("=" * 72)

    print("Red-cube ground truths:", len(rows))
    print("Red detections at confidence 0.25:", len(detected))
    print(
        "Detection recall:",
        f"{len(detected) / len(rows):.4f}" if rows else "N/A",
    )

    print(
        "Mean red candidate IoU:",
        f"{average(rows, 'red_iou'):.4f}",
    )

    print(
        "Mean centre error:",
        f"{average(rows, 'centre_error'):.2f} px",
    )

    print(
        "Mean horizontal error:",
        f"{average(rows, 'horizontal_error'):.4f}°",
    )

    print(
        "Mean vertical error:",
        f"{average(rows, 'vertical_error'):.4f}°",
    )

    print(
        "Mean signed width error:",
        f"{average(rows, 'width_error'):+.2f} px",
    )

    print(
        "Mean signed height error:",
        f"{average(rows, 'height_error'):+.2f} px",
    )

    print("\nPer-image results:")
    print(
        f"{'IMAGE':38} {'CONF':>7} {'IOU':>7} "
        f"{'DX':>8} {'DY':>8} {'DW':>8} {'DH':>8}"
    )

    for row in rows:
        print(
            f"{row['image']:38} "
            f"{row['red_confidence']:7.3f} "
            f"{row['red_iou']:7.3f} "
            f"{row['centre_error']:8.1f} "
            f"{row['vertical_error']:8.3f} "
            f"{row['width_error']:8.1f} "
            f"{row['height_error']:8.1f}"
        )

    print("\nErrors grouped by ground-truth geometry:")

    groups = defaultdict(list)

    for row in rows:
        groups[row["gt_edge"]].append(row)

    for category, group in sorted(groups.items()):
        print(
            f"{category:20} "
            f"n={len(group):2d} "
            f"IoU={average(group, 'red_iou'):.3f} "
            f"centre={average(group, 'centre_error'):.1f}px "
            f"vertical={average(group, 'vertical_error'):.3f}° "
            f"height={average(group, 'height_error'):+.1f}px"
        )

    shape_groups = defaultdict(list)

    for row in rows:
        shape_groups[row["gt_shape"]].append(row)

    print("\nErrors grouped by ground-truth shape:")

    for category, group in sorted(shape_groups.items()):
        print(
            f"{category:20} "
            f"n={len(group):2d} "
            f"IoU={average(group, 'red_iou'):.3f} "
            f"centre={average(group, 'centre_error'):.1f}px "
            f"vertical={average(group, 'vertical_error'):.3f}°"
        )

    print("\nClassification of best overlapping predictions:")

    confusion = defaultdict(int)

    for row in rows:
        confusion[row["best_any_class"]] += 1

    for class_name, count in sorted(confusion.items()):
        print(f"{class_name:20} {count}")


# ============================================================
# MAIN
# ============================================================

def main():

    images = sorted(IMAGE_DIR.glob("*.png"))

    if not images:
        raise RuntimeError("No test images found.")

    print("=" * 72)
    print("M6.4 RED-CUBE LOCALISATION REGRESSION DIAGNOSTIC")
    print("=" * 72)

    print("Test images:", len(images))
    print("Evaluation confidence:", EVALUATION_CONFIDENCE)
    print("Diagnostic confidence:", DIAGNOSTIC_CONFIDENCE)
    print("IoU threshold:", IOU_THRESHOLD)

    all_rows = []

    for model_name, model_path in MODELS.items():

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Missing model checkpoint: {model_path}"
            )

        rows = evaluate_model(
            model_name,
            model_path,
            images,
        )

        all_rows.extend(rows)
        print_summary(model_name, rows)

    csv_path = OUTPUT_DIR / "localisation_regression_diagnostic.csv"

    if all_rows:
        fieldnames = list(all_rows[0].keys())

        with open(csv_path, "w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(all_rows)

    print("\n" + "=" * 72)
    print("THREE-MODEL COMPARISON")
    print("=" * 72)

    for model_name in MODELS:
        rows = [
            row for row in all_rows
            if row["model"] == model_name
        ]

        print(
            f"{model_name:22} "
            f"Recall={sum(r['red_tp_at_025'] for r in rows)}/{len(rows)} "
            f"IoU={average(rows, 'red_iou'):.4f} "
            f"Centre={average(rows, 'centre_error'):.2f}px "
            f"Vertical={average(rows, 'vertical_error'):.3f}° "
            f"Height={average(rows, 'height_error'):+.2f}px"
        )

    print("\nCSV saved:", csv_path)
    print("\nDIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main()

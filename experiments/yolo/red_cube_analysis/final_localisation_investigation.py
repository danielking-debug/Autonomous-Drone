import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = Path("experiments/yolo/dataset_generation/dataset_split")
IMAGE_DIR = DATASET / "images/test"
LABEL_DIR = DATASET / "labels/test"

OUTPUT = Path("experiments/yolo/red_cube_analysis/final_investigation")
OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline": "runs/detect/experiments/yolo/training/baseline_10_epochs/weights/best.pt",
    "first_expansion": "runs/detect/experiments/yolo/training/red_cube_expansion_10_epochs/weights/best.pt",
    "targeted_expansion": "runs/detect/experiments/yolo/training/red_cube_targeted_expansion_10_epochs/weights/best.pt",
}

W, H = 1280, 960
FX, FY = 539.9363, 539.9364
CX, CY = 640.0, 480.0

IMGSZ = 416
CONF = 0.25
DIAGNOSTIC_CONF = 0.001
IOU_THRESHOLD = 0.50

NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}

# ============================================================
# GEOMETRY
# ============================================================

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def metrics(box):
    x1, y1, x2, y2 = box

    width = max(0.0, x2-x1)
    height = max(0.0, y2-y1)

    return {
        "cx": (x1+x2)/2,
        "cy": (y1+y2)/2,
        "width": width,
        "height": height,
        "aspect": width/height if height else 0,
        "left": x1,
        "top": y1,
        "right": x2,
        "bottom": y2,
    }


def bearing(cx, cy):
    return (
        math.degrees(math.atan2(cx-CX, FX)),
        math.degrees(math.atan2(CY-cy, FY)),
    )


def edges(box):
    m = metrics(box)
    result = []

    if m["left"] <= 1:
        result.append("left")
    if m["right"] >= W-1:
        result.append("right")
    if m["top"] <= 1:
        result.append("top")
    if m["bottom"] >= H-1:
        result.append("bottom")

    return "+".join(result) if result else "interior"


def shape(box):
    ratio = metrics(box)["aspect"]

    if ratio < 0.75:
        return "tall_narrow"
    if ratio > 1.30:
        return "wide"
    return "regular"


# ============================================================
# DATA
# ============================================================

def load_gt(path):
    result = []

    for line in path.read_text().splitlines():
        values = line.split()

        if len(values) != 5:
            continue

        cls = int(values[0])
        cx = float(values[1])*W
        cy = float(values[2])*H
        width = float(values[3])*W
        height = float(values[4])*H

        result.append({
            "class_id": cls,
            "box": [
                cx-width/2,
                cy-height/2,
                cx+width/2,
                cy+height/2,
            ],
        })

    return result


def predict(model, image_path, confidence):
    result = model.predict(
        source=str(image_path),
        imgsz=IMGSZ,
        conf=confidence,
        device="cpu",
        verbose=False,
    )[0]

    detections = []

    for box in result.boxes:
        detections.append({
            "class_id": int(box.cls[0]),
            "confidence": float(box.conf[0]),
            "box": box.xyxy[0].tolist(),
        })

    return detections


# ============================================================
# EXACT ONE-TO-ONE MATCHING
# Same logic as validate_localisation.py
# ============================================================

def match_boxes(ground_truth, predictions):

    candidates = []

    for gi, gt in enumerate(ground_truth):
        for pi, pred in enumerate(predictions):

            if gt["class_id"] != pred["class_id"]:
                continue

            overlap = iou(gt["box"], pred["box"])

            if overlap >= IOU_THRESHOLD:
                candidates.append((
                    overlap,
                    pred["confidence"],
                    gi,
                    pi,
                ))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()
    matches = []

    for overlap, confidence, gi, pi in candidates:

        if gi in matched_gt or pi in matched_predictions:
            continue

        matched_gt.add(gi)
        matched_predictions.add(pi)

        matches.append({
            "gt_index": gi,
            "pred_index": pi,
            "iou": overlap,
        })

    return (
        matches,
        set(range(len(ground_truth))) - matched_gt,
        set(range(len(predictions))) - matched_predictions,
    )


def best_candidate(gt_box, predictions, class_id=None):

    candidates = []

    for pred in predictions:

        if class_id is not None and pred["class_id"] != class_id:
            continue

        overlap = iou(gt_box, pred["box"])
        candidates.append((overlap, pred))

    if not candidates:
        return None, 0.0

    candidates.sort(
        key=lambda item: (item[0], item[1]["confidence"]),
        reverse=True,
    )

    return candidates[0][1], candidates[0][0]


# ============================================================
# METRIC EXTRACTION
# ============================================================

def box_errors(gt_box, pred_box):

    gt = metrics(gt_box)
    pred = metrics(pred_box)

    gt_h, gt_v = bearing(gt["cx"], gt["cy"])
    pred_h, pred_v = bearing(pred["cx"], pred["cy"])

    return {
        "centre_error_px": math.hypot(
            pred["cx"]-gt["cx"],
            pred["cy"]-gt["cy"],
        ),
        "horizontal_error_deg": abs(pred_h-gt_h),
        "vertical_error_deg": abs(pred_v-gt_v),
        "signed_width_error_px": pred["width"]-gt["width"],
        "signed_height_error_px": pred["height"]-gt["height"],
        "pred_width": pred["width"],
        "pred_height": pred["height"],
        "pred_aspect": pred["aspect"],
        "pred_edge": edges(pred_box),
    }


def make_red_rows(model_name, image_path, gt, official, diagnostic):

    official_matches, official_fn, _, official_predictions = official
    diag_matches, diag_fn, _, diagnostic_predictions = diagnostic

    official_by_gt = {
        match["gt_index"]: match
        for match in official_matches
    }

    rows = []

    for gi, obj in enumerate(gt):

        if obj["class_id"] != 0:
            continue

        gt_box = obj["box"]
        gt_m = metrics(gt_box)

        official_match = official_by_gt.get(gi)

        red_candidate, red_iou = best_candidate(
            gt_box, diagnostic[3], class_id=0
        )

        any_candidate, any_iou = best_candidate(
            gt_box, diagnostic[3]
        )

        row = {
            "model": model_name,
            "image": image_path.name,
            "gt_index": gi,
            "gt_width": gt_m["width"],
            "gt_height": gt_m["height"],
            "gt_aspect": gt_m["aspect"],
            "gt_edge": edges(gt_box),
            "gt_shape": shape(gt_box),
            "official_tp": official_match is not None,
            "official_fn": gi in official_fn,
            "official_iou": (
                official_match["iou"] if official_match else 0
            ),
            "low_conf_red_candidate_iou": red_iou,
            "low_conf_any_candidate_iou": any_iou,
            "best_any_class": (
                NAMES[any_candidate["class_id"]]
                if any_candidate else "none"
            ),
            "best_any_confidence": (
                any_candidate["confidence"] if any_candidate else 0
            ),
        }

        if official_match is not None:

            pred = official[3][official_match["pred_index"]]

            row["confidence"] = pred["confidence"]
            row.update(box_errors(gt_box, pred["box"]))

        else:
            row.update({
                "confidence": 0,
                "centre_error_px": None,
                "horizontal_error_deg": None,
                "vertical_error_deg": None,
                "signed_width_error_px": None,
                "signed_height_error_px": None,
                "pred_width": None,
                "pred_height": None,
                "pred_aspect": None,
                "pred_edge": "unmatched",
            })

        rows.append(row)

    return rows


# ============================================================
# ANNOTATED COMPARISON
# ============================================================

def draw_box(image, box, color, label, thickness=3):

    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(W-1, x1))
    x2 = max(0, min(W-1, x2))
    y1 = max(0, min(H-1, y1))
    y2 = max(0, min(H-1, y2))

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        thickness,
    )

    cv2.putText(
        image,
        label,
        (max(5, x1), max(25, y1-8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def annotate_comparison(image_path, gt, model_results):

    panels = []

    for model_name in MODELS:

        original = cv2.imread(str(image_path))

        if original is None:
            raise RuntimeError(f"Could not read {image_path}")

        panel = original.copy()

        red_gt = [
            obj for obj in gt
            if obj["class_id"] == 0
        ]

        for obj in red_gt:
            draw_box(
                panel,
                obj["box"],
                (0, 255, 0),
                "GROUND TRUTH",
            )

        result = model_results[model_name]

        predictions = result["official_predictions"]

        for pred in predictions:

            if pred["class_id"] != 0:
                continue

            draw_box(
                panel,
                pred["box"],
                (0, 0, 255),
                f"RED {pred['confidence']:.2f}",
            )

        cv2.putText(
            panel,
            model_name.upper(),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

        panels.append(panel)

    comparison = cv2.hconcat(panels)

    destination = OUTPUT / f"{image_path.stem}_comparison.jpg"
    cv2.imwrite(str(destination), comparison)


# ============================================================
# AGGREGATION
# ============================================================

def mean(rows, key):

    values = [
        row[key] for row in rows
        if isinstance(row.get(key), (int, float))
    ]

    return sum(values)/len(values) if values else 0.0


def summarize(model_name, rows, totals):

    matched = [r for r in rows if r["official_tp"]]

    print("\n" + "="*76)
    print("MODEL:", model_name)
    print("="*76)

    print("Red-cube TP:", totals["red_tp"])
    print("Red-cube FN:", totals["red_fn"])
    print("Red-cube FP:", totals["red_fp"])
    print(
        "Red-cube recall:",
        f"{totals['red_tp']/(totals['red_tp']+totals['red_fn']):.4f}"
        if totals["red_tp"]+totals["red_fn"] else "N/A",
    )

    print("Mean matched IoU:", f"{mean(matched, 'official_iou'):.4f}")
    print("Mean centre error:", f"{mean(matched, 'centre_error_px'):.2f}px")
    print("Mean horizontal error:", f"{mean(matched, 'horizontal_error_deg'):.4f}°")
    print("Mean vertical error:", f"{mean(matched, 'vertical_error_deg'):.4f}°")
    print("Mean signed width error:", f"{mean(matched, 'signed_width_error_px'):+.2f}px")
    print("Mean signed height error:", f"{mean(matched, 'signed_height_error_px'):+.2f}px")

    print("\nGeometry groups:")

    groups = defaultdict(list)

    for row in matched:
        groups[row["gt_edge"]].append(row)

    for category, group in sorted(groups.items()):
        print(
            f"{category:16} n={len(group):2d} "
            f"IoU={mean(group,'official_iou'):.3f} "
            f"centre={mean(group,'centre_error_px'):.1f}px "
            f"vertical={mean(group,'vertical_error_deg'):.3f}° "
            f"height={mean(group,'signed_height_error_px'):+.1f}px"
        )

    print("\nShape groups:")

    groups = defaultdict(list)

    for row in matched:
        groups[row["gt_shape"]].append(row)

    for category, group in sorted(groups.items()):
        print(
            f"{category:16} n={len(group):2d} "
            f"IoU={mean(group,'official_iou'):.3f} "
            f"centre={mean(group,'centre_error_px'):.1f}px "
            f"vertical={mean(group,'vertical_error_deg'):.3f}°"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    images = sorted(IMAGE_DIR.glob("*.png"))

    if not images:
        raise RuntimeError("No test images found.")

    all_rows = []
    summary_json = {}
    cached_predictions = {}

    print("="*76)
    print("M6.4.11 FINAL LOCALISATION INVESTIGATION")
    print("="*76)
    print("Images:", len(images))
    print("Official confidence:", CONF)
    print("Diagnostic confidence:", DIAGNOSTIC_CONF)
    print("IoU threshold:", IOU_THRESHOLD)
    print("Matching: class-aware greedy one-to-one")

    for model_name, model_path in MODELS.items():

        if not Path(model_path).exists():
            raise FileNotFoundError(model_path)

        print(f"\nLoading {model_name}: {model_path}")

        model = YOLO(model_path)

        model_rows = []
        totals = {
            "red_tp": 0,
            "red_fp": 0,
            "red_fn": 0,
            "all_tp": 0,
            "all_fp": 0,
            "all_fn": 0,
        }

        for image_path in images:

            label_path = LABEL_DIR / f"{image_path.stem}.txt"
            gt = load_gt(label_path)

            official_predictions = predict(model, image_path, CONF)
            diagnostic_predictions = predict(
                model, image_path, DIAGNOSTIC_CONF
            )

            official = match_boxes(gt, official_predictions)
            diagnostic_match = match_boxes(
                gt, diagnostic_predictions
            )

            # Attach prediction lists for diagnostic candidate search.
            diagnostic = (
                diagnostic_match[0],
                diagnostic_match[1],
                diagnostic_match[2],
                diagnostic_predictions,
            )

            official_extended = (
                official[0],
                official[1],
                official[2],
                official_predictions,
            )

            rows = make_red_rows(
                model_name,
                image_path,
                gt,
                official_extended,
                diagnostic,
            )

            model_rows.extend(rows)

            red_matches = [
                m for m in official[0]
                if gt[m["gt_index"]]["class_id"] == 0
            ]

            red_gt_count = sum(
                obj["class_id"] == 0 for obj in gt
            )

            red_pred_count = sum(
                pred["class_id"] == 0
                for pred in official_predictions
            )

            totals["red_tp"] += len(red_matches)
            totals["red_fn"] += red_gt_count-len(red_matches)

            # Red-class FP includes unmatched red predictions.
            matched_red_predictions = {
                m["pred_index"] for m in red_matches
            }

            totals["red_fp"] += sum(
                1 for pi, pred in enumerate(official_predictions)
                if pred["class_id"] == 0
                and pi not in matched_red_predictions
            )

            totals["all_tp"] += len(official[0])
            totals["all_fp"] += len(official[2])
            totals["all_fn"] += len(official[1])

            cached_predictions.setdefault(
                image_path.name, {}
            )[model_name] = {
                "official_predictions": official_predictions,
            }

        all_rows.extend(model_rows)

        summarize(model_name, model_rows, totals)
        summary_json[model_name] = totals

        del model

    # --------------------------------------------------------
    # SAVE RED-CUBE CSV
    # --------------------------------------------------------

    csv_path = OUTPUT / "red_cube_per_image.csv"

    if all_rows:
        with open(csv_path, "w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(all_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(all_rows)

    # --------------------------------------------------------
    # SAVE ALL-CLASS SUMMARY
    # --------------------------------------------------------

    summary_path = OUTPUT / "model_summary.json"

    summary_path.write_text(
        json.dumps(summary_json, indent=4) + "\n"
    )

    # --------------------------------------------------------
    # GENERATE VISUAL COMPARISONS
    # --------------------------------------------------------

    print("\nGenerating three-model visual comparisons...")

    for image_path in images:

        gt = load_gt(LABEL_DIR / f"{image_path.stem}.txt")

        if not any(obj["class_id"] == 0 for obj in gt):
            continue

        annotate_comparison(
            image_path,
            gt,
            cached_predictions[image_path.name],
        )

    # --------------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------------

    print("\n" + "="*76)
    print("FINAL THREE-MODEL COMPARISON")
    print("="*76)

    for model_name, totals in summary_json.items():

        rows = [
            row for row in all_rows
            if row["model"] == model_name
        ]

        matched = [r for r in rows if r["official_tp"]]

        print(
            f"{model_name:22} "
            f"TP={totals['red_tp']:2d} "
            f"FP={totals['red_fp']:2d} "
            f"FN={totals['red_fn']:2d} "
            f"IoU={mean(matched,'official_iou'):.4f} "
            f"Centre={mean(matched,'centre_error_px'):.2f}px "
            f"Vertical={mean(matched,'vertical_error_deg'):.3f}° "
            f"Height={mean(matched,'signed_height_error_px'):+.2f}px"
        )

    print("\nOUTPUT FILES")
    print("Per-image CSV:", csv_path)
    print("Model summary:", summary_path)
    print("Visual comparisons:", OUTPUT)

    print("\nFINAL INVESTIGATION: COMPLETE")


if __name__ == "__main__":
    main()

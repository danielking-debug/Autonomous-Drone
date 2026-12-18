import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


MODEL_PATH = (
    "runs/detect/experiments/yolo/training/"
    "red_cube_expansion_10_epochs/weights/best.pt"
)

IMAGE_DIR = Path(
    "experiments/yolo/dataset_generation/dataset_split/images/test"
)

LABEL_DIR = Path(
    "experiments/yolo/dataset_generation/dataset_split/labels/test"
)

OUTPUT_DIR = Path("experiments/yolo/red_cube_analysis")
CROP_DIR = OUTPUT_DIR / "crops"

IMAGE_SIZE = 416
CONFIDENCE = 0.001
IOU_THRESHOLD = 0.50

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}


def yolo_to_xyxy(label, image_width, image_height):
    class_id, cx, cy, width, height = map(float, label)

    x1 = (cx - width / 2) * image_width
    y1 = (cy - height / 2) * image_height
    x2 = (cx + width / 2) * image_width
    y2 = (cy + height / 2) * image_height

    return int(class_id), np.array([x1, y1, x2, y2])


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, box_a[2] - box_a[0]) * max(
        0, box_a[3] - box_a[1]
    )
    area_b = max(0, box_b[2] - box_b[0]) * max(
        0, box_b[3] - box_b[1]
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def colour_analysis(image, box):
    height, width = image.shape[:2]

    x1, y1, x2, y2 = box

    # Use the central 60% of the ground-truth box.
    # This reduces contamination from the surrounding background.
    margin_x = int((x2 - x1) * 0.20)
    margin_y = int((y2 - y1) * 0.20)

    x1 = max(0, int(x1 + margin_x))
    y1 = max(0, int(y1 + margin_y))
    x2 = min(width, int(x2 - margin_x))
    y2 = min(height, int(y2 - margin_y))

    roi = image[y1:y2, x1:x2]

    if roi.size == 0:
        return 0.0, 0.0, 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    hue = hsv[:, :, 0]

    valid = (saturation > 60) & (value > 40)

    red = ((hue <= 10) | (hue >= 170)) & valid
    green = (hue >= 35) & (hue <= 85) & valid
    blue = (hue >= 90) & (hue <= 130) & valid

    total = roi.shape[0] * roi.shape[1]

    return (
        float(np.count_nonzero(red) / total),
        float(np.count_nonzero(green) / total),
        float(np.count_nonzero(blue) / total),
    )


def create_annotated_crop(image, gt_box, pred_box, title, output_path):
    height, width = image.shape[:2]

    x1, y1, x2, y2 = gt_box

    box_width = x2 - x1
    box_height = y2 - y1

    padding_x = int(box_width * 0.30)
    padding_y = int(box_height * 0.30)

    left = max(0, int(x1 - padding_x))
    top = max(0, int(y1 - padding_y))
    right = min(width, int(x2 + padding_x))
    bottom = min(height, int(y2 + padding_y))

    crop = image[top:bottom, left:right].copy()

    # Ground truth: green.
    gt_local = (
        int(x1 - left),
        int(y1 - top),
        int(x2 - left),
        int(y2 - top),
    )

    cv2.rectangle(
        crop,
        gt_local[:2],
        gt_local[2:],
        (0, 255, 0),
        3,
    )

    # Prediction: red.
    if pred_box is not None:
        px1, py1, px2, py2 = pred_box

        pred_local = (
            int(px1 - left),
            int(py1 - top),
            int(px2 - left),
            int(py2 - top),
        )

        cv2.rectangle(
            crop,
            pred_local[:2],
            pred_local[2:],
            (0, 0, 255),
            2,
        )

    cv2.putText(
        crop,
        title,
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )

    cv2.imwrite(str(output_path), crop)

    return crop


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CROP_DIR.mkdir(parents=True, exist_ok=True)

    print("========== RED-CUBE FEATURE ANALYSIS ==========")
    print(f"Model: {MODEL_PATH}")
    print(f"Confidence: {CONFIDENCE}")
    print(f"IoU threshold: {IOU_THRESHOLD}")

    model = YOLO(MODEL_PATH)

    image_paths = sorted(
        list(IMAGE_DIR.glob("*.png"))
        + list(IMAGE_DIR.glob("*.jpg"))
        + list(IMAGE_DIR.glob("*.jpeg"))
    )

    rows = []
    thumbnails = []

    for image_path in image_paths:
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            print(f"WARNING: Missing label: {label_path}")
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"WARNING: Could not read {image_path}")
            continue

        height, width = image.shape[:2]

        ground_truth = []

        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue

            class_id, box = yolo_to_xyxy(
                line.split(),
                width,
                height,
            )

            if class_id == 0:
                ground_truth.append(box)

        if not ground_truth:
            continue

        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=0.7,
            device="cpu",
            max_det=100,
            verbose=False,
        )[0]

        if result.boxes is not None and len(result.boxes) > 0:
            pred_boxes = result.boxes.xyxy.cpu().numpy()
            pred_classes = result.boxes.cls.cpu().numpy().astype(int)
            pred_confidences = result.boxes.conf.cpu().numpy()
        else:
            pred_boxes = np.empty((0, 4))
            pred_classes = np.array([])
            pred_confidences = np.array([])

        for instance, gt_box in enumerate(ground_truth, start=1):
            best_iou = 0.0
            best_index = None

            # Match geometrically, regardless of predicted class.
            for index, pred_box in enumerate(pred_boxes):
                iou = calculate_iou(gt_box, pred_box)

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if best_index is None:
                predicted_class = "none"
                confidence = 0.0
                pred_box = None
                status = "NO CANDIDATE"
            else:
                predicted_id = int(pred_classes[best_index])
                predicted_class = CLASS_NAMES.get(
                    predicted_id,
                    str(predicted_id),
                )
                confidence = float(pred_confidences[best_index])
                pred_box = pred_boxes[best_index]

                if best_iou < IOU_THRESHOLD:
                    status = "POOR LOCALISATION"
                elif predicted_id == 0:
                    status = "CORRECT CLASS"
                else:
                    status = "MISCLASSIFIED"

            red_fraction, green_fraction, blue_fraction = (
                colour_analysis(image, gt_box)
            )

            gt_width = gt_box[2] - gt_box[0]
            gt_height = gt_box[3] - gt_box[1]
            gt_area = gt_width * gt_height

            centre_x = (gt_box[0] + gt_box[2]) / 2
            centre_y = (gt_box[1] + gt_box[3]) / 2

            row = {
                "image": image_path.name,
                "instance": instance,
                "status": status,
                "predicted_class": predicted_class,
                "confidence": round(confidence, 4),
                "IoU": round(best_iou, 4),
                "gt_width_px": round(gt_width, 2),
                "gt_height_px": round(gt_height, 2),
                "gt_area_px": round(gt_area, 2),
                "centre_x": round(centre_x, 2),
                "centre_y": round(centre_y, 2),
                "red_fraction": round(red_fraction, 4),
                "green_fraction": round(green_fraction, 4),
                "blue_fraction": round(blue_fraction, 4),
            }

            rows.append(row)

            print(
                f"\n{image_path.name} | Red cube {instance}"
            )
            print(f"  Status:          {status}")
            print(f"  Predicted class: {predicted_class}")
            print(f"  Confidence:      {confidence:.4f}")
            print(f"  IoU:             {best_iou:.4f}")
            print(
                f"  GT dimensions:   "
                f"{gt_width:.1f} x {gt_height:.1f}px"
            )
            print(
                f"  GT centre:       "
                f"({centre_x:.1f}, {centre_y:.1f})"
            )
            print(
                f"  Colour fractions:"
                f" red={red_fraction:.3f},"
                f" green={green_fraction:.3f},"
                f" blue={blue_fraction:.3f}"
            )

            crop_path = CROP_DIR / (
                f"{image_path.stem}_red_{instance}.jpg"
            )

            title = (
                f"{status} | {predicted_class} "
                f"| conf={confidence:.3f} | IoU={best_iou:.3f}"
            )

            crop = create_annotated_crop(
                image,
                gt_box,
                pred_box,
                title,
                crop_path,
            )

            thumbnails.append((image_path.name, crop))

    if not rows:
        print("\nERROR: No red-cube labels were found.")
        return

    csv_path = OUTPUT_DIR / "red_cube_feature_analysis.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    # Create a contact sheet of all red-cube crops.
    columns = 3
    thumb_width = 420
    thumb_height = 320
    cell_height = thumb_height + 30

    sheet_rows = (len(thumbnails) + columns - 1) // columns

    sheet = np.zeros(
        (sheet_rows * cell_height, columns * thumb_width, 3),
        dtype=np.uint8,
    )

    for index, (name, crop) in enumerate(thumbnails):
        row_index = index // columns
        column_index = index % columns

        resized = cv2.resize(
            crop,
            (thumb_width, thumb_height),
        )

        x = column_index * thumb_width
        y = row_index * cell_height

        sheet[y:y + thumb_height, x:x + thumb_width] = resized

        cv2.putText(
            sheet,
            name[:48],
            (x + 5, y + thumb_height + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )

    sheet_path = OUTPUT_DIR / "red_cube_contact_sheet.jpg"
    cv2.imwrite(str(sheet_path), sheet)

    correct = sum(r["status"] == "CORRECT CLASS" for r in rows)
    misclassified = sum(r["status"] == "MISCLASSIFIED" for r in rows)
    poor = sum(r["status"] == "POOR LOCALISATION" for r in rows)
    missing = sum(r["status"] == "NO CANDIDATE" for r in rows)

    print("\n========== FINAL SUMMARY ==========")
    print(f"Red-cube instances: {len(rows)}")
    print(f"Correct class:      {correct}")
    print(f"Misclassified:      {misclassified}")
    print(f"Poor localisation:  {poor}")
    print(f"No candidate:       {missing}")

    print("\nOUTPUT FILES")
    print(f"CSV:          {csv_path}")
    print(f"Contact sheet:{sheet_path}")
    print(f"Individual crops: {CROP_DIR}")

    print("\n========== ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    main()

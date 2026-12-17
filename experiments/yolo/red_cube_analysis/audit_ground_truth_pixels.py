import csv
import math
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = Path("experiments/yolo/dataset_generation/dataset_split")
IMAGE_DIR = DATASET / "images/test"
LABEL_DIR = DATASET / "labels/test"

OUTPUT = Path(
    "experiments/yolo/red_cube_analysis/ground_truth_audit"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

W, H = 1280, 960

# Red hue wraps around the HSV colour wheel.
LOWER_RED_1 = np.array([0, 70, 35])
UPPER_RED_1 = np.array([12, 255, 255])

LOWER_RED_2 = np.array([168, 70, 35])
UPPER_RED_2 = np.array([180, 255, 255])

MIN_COMPONENT_AREA = 12


# ============================================================
# GROUND-TRUTH LABELS
# ============================================================

def load_red_boxes(label_path):

    boxes = []

    for line in label_path.read_text().splitlines():

        values = line.split()

        if len(values) != 5:
            continue

        class_id = int(values[0])

        if class_id != 0:
            continue

        cx, cy, width, height = map(float, values[1:])

        boxes.append([
            (cx - width / 2) * W,
            (cy - height / 2) * H,
            (cx + width / 2) * W,
            (cy + height / 2) * H,
        ])

    return boxes


# ============================================================
# PIXEL-BASED RED OBJECT EXTRACTION
# ============================================================

def extract_red_mask(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(
        hsv, LOWER_RED_1, UPPER_RED_1
    )

    mask2 = cv2.inRange(
        hsv, LOWER_RED_2, UPPER_RED_2
    )

    mask = cv2.bitwise_or(mask1, mask2)

    # Remove isolated pixels and very small regions.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    clean = np.zeros_like(mask)
    components = []

    for index in range(1, count):

        x, y, width, height, area = stats[index]

        if area < MIN_COMPONENT_AREA:
            continue

        clean[labels == index] = 255

        components.append({
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "area": int(area),
        })

    if not components:
        return clean, None, components

    ys, xs = np.where(clean > 0)

    pixel_box = [
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    ]

    return clean, pixel_box, components


# ============================================================
# GEOMETRY
# ============================================================

def box_metrics(box):

    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    return {
        "cx": (x1 + x2) / 2,
        "cy": (y1 + y2) / 2,
        "width": width,
        "height": height,
        "aspect": width / height if height else 0,
    }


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

    return intersection / union if union else 0


def compare_boxes(gt, visible):

    g = box_metrics(gt)
    v = box_metrics(visible)

    return {
        "pixel_iou": calculate_iou(gt, visible),
        "centre_error_px": math.hypot(
            v["cx"] - g["cx"],
            v["cy"] - g["cy"],
        ),
        "horizontal_centre_error_px": v["cx"] - g["cx"],
        "vertical_centre_error_px": v["cy"] - g["cy"],
        "width_error_px": v["width"] - g["width"],
        "height_error_px": v["height"] - g["height"],
        "gt_width": g["width"],
        "gt_height": g["height"],
        "visible_width": v["width"],
        "visible_height": v["height"],
    }


# ============================================================
# VISUAL OUTPUT
# ============================================================

def draw_box(image, box, colour, label, thickness=3):

    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(W - 1, x1))
    x2 = max(0, min(W - 1, x2))
    y1 = max(0, min(H - 1, y1))
    y2 = max(0, min(H - 1, y2))

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        colour,
        thickness,
    )

    cv2.putText(
        image,
        label,
        (max(5, x1), max(25, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        colour,
        2,
        cv2.LINE_AA,
    )


def save_overlay(image, mask, gt, visible, name, result):

    output = image.copy()

    # Highlight pixels classified as red.
    tint = np.zeros_like(output)
    tint[:, :, 0] = 255

    selected = mask > 0

    output[selected] = (
        0.55 * output[selected] +
        0.45 * tint[selected]
    ).astype(np.uint8)

    draw_box(
        output,
        gt,
        (0, 255, 0),
        "GROUND TRUTH",
    )

    if visible is not None:

        draw_box(
            output,
            visible,
            (255, 0, 255),
            "VISIBLE RED PIXELS",
        )

    text = (
        f"IoU: {result['pixel_iou']:.3f}"
        if result else "NO RED PIXELS FOUND"
    )

    cv2.putText(
        output,
        text,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
    )

    destination = OUTPUT / f"{name}_pixel_audit.jpg"
    cv2.imwrite(str(destination), output)


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    images = sorted(IMAGE_DIR.glob("*.png"))

    if not images:
        raise RuntimeError(f"No test images found in {IMAGE_DIR}")

    rows = []

    print("=" * 76)
    print("M6.4.12: GROUND-TRUTH PIXEL ACCURACY AUDIT")
    print("=" * 76)

    print("Test images:", len(images))
    print("Colour method: HSV red segmentation")
    print("Minimum connected component:", MIN_COMPONENT_AREA, "pixels")

    for image_path in images:

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            print("MISSING LABEL:", label_path.name)
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print("IMAGE READ ERROR:", image_path.name)
            continue

        gt_boxes = load_red_boxes(label_path)

        if not gt_boxes:
            continue

        mask, visible_box, components = extract_red_mask(image)

        if visible_box is None:

            print(
                f"{image_path.name:42} "
                "NO RED PIXELS DETECTED"
            )

            rows.append({
                "image": image_path.name,
                "gt_count": len(gt_boxes),
                "components": 0,
                "red_pixels": 0,
                "pixel_iou": None,
                "centre_error_px": None,
                "width_error_px": None,
                "height_error_px": None,
                "status": "NO_RED_PIXELS",
            })

            continue

        # Current test images contain one red-cube annotation.
        # If there are multiple, compare each GT with the visible
        # mask box that has the highest overlap.
        comparisons = [
            (calculate_iou(gt, visible_box), gt)
            for gt in gt_boxes
        ]

        _, best_gt = max(comparisons, key=lambda item: item[0])

        result = compare_boxes(best_gt, visible_box)

        pixel_count = int(np.count_nonzero(mask))

        # A simple screening category, not a pass/fail
        # assertion about geometric label correctness.
        if result["pixel_iou"] >= 0.85:
            status = "CLOSE"
        elif result["pixel_iou"] >= 0.65:
            status = "REVIEW"
        else:
            status = "LARGE_DIFFERENCE"

        rows.append({
            "image": image_path.name,
            "gt_count": len(gt_boxes),
            "components": len(components),
            "red_pixels": pixel_count,
            **result,
            "status": status,
        })

        print(
            f"{image_path.name:42} "
            f"IoU={result['pixel_iou']:.3f} "
            f"centre={result['centre_error_px']:6.1f}px "
            f"width={result['width_error_px']:+7.1f}px "
            f"height={result['height_error_px']:+7.1f}px "
            f"pixels={pixel_count:6d} "
            f"{status}"
        )

        save_overlay(
            image,
            mask,
            best_gt,
            visible_box,
            image_path.stem,
            result,
        )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    csv_path = OUTPUT / "ground_truth_pixel_audit.csv"

    if rows:

        with open(csv_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys()),
            )

            writer.writeheader()
            writer.writerows(rows)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    valid = [
        row for row in rows
        if row["pixel_iou"] is not None
    ]

    print("\n" + "=" * 76)
    print("AUDIT SUMMARY")
    print("=" * 76)

    print("Images containing red-cube labels:", len(rows))
    print("Images with detected red pixels:", len(valid))
    print(
        "Images with no detected red pixels:",
        len(rows) - len(valid),
    )

    if valid:

        for key, description in [
            ("pixel_iou", "Mean pixel-bbox IoU"),
            ("centre_error_px", "Mean centre difference"),
            ("width_error_px", "Mean width difference"),
            ("height_error_px", "Mean height difference"),
        ]:

            values = [row[key] for row in valid]

            print(
                f"{description}: "
                f"{sum(values)/len(values):.3f}"
            )

        print("\nScreening categories:")

        for category in [
            "CLOSE",
            "REVIEW",
            "LARGE_DIFFERENCE",
        ]:

            count = sum(
                row["status"] == category
                for row in valid
            )

            print(f"{category:20} {count}")

    print("\nOUTPUT")
    print("CSV:", csv_path)
    print("Visual overlays:", OUTPUT)

    print("\nPIXEL AUDIT COMPLETE")
    print("Review the overlays before changing any labels.")


if __name__ == "__main__":
    main()

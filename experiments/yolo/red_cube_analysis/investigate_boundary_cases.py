import csv
from pathlib import Path

import cv2
import numpy as np


DATASET = Path("experiments/yolo/dataset_generation/dataset_split")
IMAGE_DIR = DATASET / "images/test"
LABEL_DIR = DATASET / "labels/test"

OUTPUT = Path(
    "experiments/yolo/red_cube_analysis/boundary_investigation"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "expanded_x01_y00_yaw_p15",
    "expanded_x03_y00_yaw_zero",
    "expanded_x04_y00_yaw_m15",
]

W, H = 1280, 960

# Three increasingly permissive red-colour masks.
THRESHOLDS = {
    "strict": (
        np.array([0, 100, 60]),
        np.array([10, 255, 255]),
        np.array([170, 100, 60]),
        np.array([180, 255, 255]),
    ),
    "standard": (
        np.array([0, 70, 35]),
        np.array([12, 255, 255]),
        np.array([168, 70, 35]),
        np.array([180, 255, 255]),
    ),
    "permissive": (
        np.array([0, 35, 20]),
        np.array([18, 255, 255]),
        np.array([160, 35, 20]),
        np.array([180, 255, 255]),
    ),
}


def load_gt(path):
    boxes = []

    for line in path.read_text().splitlines():
        values = line.split()

        if len(values) != 5 or int(values[0]) != 0:
            continue

        cx, cy, bw, bh = map(float, values[1:])

        boxes.append([
            (cx - bw / 2) * W,
            (cy - bh / 2) * H,
            (cx + bw / 2) * W,
            (cy + bh / 2) * H,
        ])

    return boxes


def make_mask(hsv, threshold):
    l1, u1, l2, u2 = threshold

    return cv2.bitwise_or(
        cv2.inRange(hsv, l1, u1),
        cv2.inRange(hsv, l2, u2),
    )


def components(mask):
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(mask, 8)
    )

    result = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        result.append({
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area": int(area),
            "cx": float(centroids[i][0]),
            "cy": float(centroids[i][1]),
        })

    return sorted(result, key=lambda item: item["area"], reverse=True)


def intersection_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    return max(0, x2-x1) * max(0, y2-y1)


def iou(a, b):
    inter = intersection_area(a, b)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - inter

    return inter / union if union else 0


def mask_bbox(mask):
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return None

    return [
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    ]


def draw_box(image, box, color, label, thickness=3):
    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    cv2.putText(
        image,
        label,
        (max(5, x1), max(22, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def fit_panel(image, title, width=640, height=480):
    panel = cv2.resize(image, (width, height))

    cv2.rectangle(panel, (0, 0), (width, 35), (30, 30, 30), -1)

    cv2.putText(
        panel,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    return panel


def main():
    csv_rows = []

    print("=" * 76)
    print("M6.4.13: FOCUSED RED-CUBE BOUNDARY INVESTIGATION")
    print("=" * 76)

    for name in TARGETS:
        image_path = IMAGE_DIR / f"{name}.png"
        label_path = LABEL_DIR / f"{name}.txt"

        if not image_path.exists() or not label_path.exists():
            print("MISSING:", name)
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print("READ ERROR:", image_path)
            continue

        gt_boxes = load_gt(label_path)

        if len(gt_boxes) != 1:
            print(f"{name}: expected one red GT box, found {len(gt_boxes)}")
            continue

        gt = gt_boxes[0]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Crop around GT, with a generous margin.
        x1, y1, x2, y2 = gt

        margin_x = max(100, int((x2-x1) * 0.6))
        margin_y = max(100, int((y2-y1) * 0.6))

        left = max(0, int(x1-margin_x))
        top = max(0, int(y1-margin_y))
        right = min(W, int(x2+margin_x))
        bottom = min(H, int(y2+margin_y))

        original_crop = image[top:bottom, left:right].copy()

        print("\n" + "-" * 76)
        print(name)
        print(
            f"GT bbox: ({x1:.1f}, {y1:.1f}, "
            f"{x2:.1f}, {y2:.1f})"
        )

        panels = []

        for threshold_name, threshold in THRESHOLDS.items():

            mask = make_mask(hsv, threshold)

            crop_mask = mask[top:bottom, left:right]

            found = mask_bbox(mask)
            comps = components(mask)

            relevant = []

            for comp in comps:
                box = [
                    comp["x"],
                    comp["y"],
                    comp["x"] + comp["width"],
                    comp["y"] + comp["height"],
                ]

                overlap = intersection_area(box, gt)

                if overlap > 0:
                    relevant.append((comp, box, overlap))

            if found is not None:
                overlap = iou(gt, found)
                gt_intersection = intersection_area(gt, found)
                gt_area = max(0, x2-x1) * max(0, y2-y1)
                coverage = gt_intersection / gt_area if gt_area else 0
            else:
                overlap = 0
                coverage = 0

            print(
                f"{threshold_name:12} "
                f"components={len(comps):3d} "
                f"overlapping={len(relevant):2d} "
                f"IoU={overlap:.3f} "
                f"GT coverage={coverage:.3f}"
            )

            csv_rows.append({
                "image": name,
                "threshold": threshold_name,
                "component_count": len(comps),
                "overlapping_components": len(relevant),
                "mask_bbox_iou": overlap,
                "gt_pixel_coverage": coverage,
                "mask_bbox": found,
            })

            # Draw GT on the original crop.
            original_panel = original_crop.copy()

            local_gt = [
                x1-left, y1-top,
                x2-left, y2-top,
            ]

            draw_box(
                original_panel,
                local_gt,
                (0, 255, 0),
                "GEOMETRIC GT",
            )

            # Draw each component touching the GT.
            for index, (comp, box, _) in enumerate(relevant):
                local_box = [
                    box[0]-left,
                    box[1]-top,
                    box[2]-left,
                    box[3]-top,
                ]

                draw_box(
                    original_panel,
                    local_box,
                    (255, 0, 255),
                    f"COMP {index+1}",
                    2,
                )

            mask_bgr = cv2.cvtColor(
                crop_mask,
                cv2.COLOR_GRAY2BGR,
            )

            if found is not None:
                local_mask_box = [
                    found[0]-left,
                    found[1]-top,
                    found[2]-left,
                    found[3]-top,
                ]

                draw_box(
                    mask_bgr,
                    local_mask_box,
                    (255, 0, 255),
                    f"MASK IoU {overlap:.3f}",
                )

            panels.append(
                fit_panel(
                    original_panel,
                    f"{threshold_name}: original + components",
                )
            )

            panels.append(
                fit_panel(
                    mask_bgr,
                    f"{threshold_name}: HSV mask",
                )
            )

            # Print largest components for inspection.
            for comp, box, overlap_area in relevant[:8]:
                print(
                    f"  component area={comp['area']:6d} "
                    f"bbox=({comp['x']},{comp['y']},"
                    f"{comp['width']},{comp['height']})"
                )

        # Save one large contact sheet per image.
        rows = []

        for i in range(0, len(panels), 2):
            rows.append(cv2.hconcat(panels[i:i+2]))

        sheet = cv2.vconcat(rows)

        output_path = OUTPUT / f"{name}_investigation.jpg"
        cv2.imwrite(str(output_path), sheet)

        print("Visual report:", output_path)

    csv_path = OUTPUT / "threshold_comparison.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(csv_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n" + "=" * 76)
    print("INVESTIGATION COMPLETE")
    print("CSV:", csv_path)
    print("Visual reports:", OUTPUT)
    print("No dataset or model files modified.")


if __name__ == "__main__":
    main()

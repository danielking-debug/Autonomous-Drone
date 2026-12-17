import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("experiments/yolo/dataset_generation/staging_full")
IMAGES = ROOT / "images"
LABELS = ROOT / "labels"

OUTPUT = Path(
    "experiments/yolo/red_cube_analysis/rendered_pixel_investigation"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "expanded_x01_y00_yaw_p15",
    "expanded_x03_y00_yaw_zero",
    "expanded_x04_y00_yaw_m15",
]

WIDTH = 1280
HEIGHT = 960
BANDS = 12


def load_gt(path):
    for line in path.read_text().splitlines():
        values = line.split()

        if len(values) != 5 or int(values[0]) != 0:
            continue

        cx, cy, w, h = map(float, values[1:])

        return [
            (cx - w / 2) * WIDTH,
            (cy - h / 2) * HEIGHT,
            (cx + w / 2) * WIDTH,
            (cy + h / 2) * HEIGHT,
        ]

    return None


def red_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    first = cv2.inRange(
        hsv,
        np.array([0, 70, 35]),
        np.array([12, 255, 255]),
    )

    second = cv2.inRange(
        hsv,
        np.array([168, 70, 35]),
        np.array([180, 255, 255]),
    )

    return cv2.bitwise_or(first, second), hsv


def main():
    rows = []

    print("=" * 85)
    print("M6.4.15: RENDERED RED-CUBE PIXEL INVESTIGATION")
    print("=" * 85)

    for name in TARGETS:
        image = cv2.imread(str(IMAGES / f"{name}.png"))
        gt = load_gt(LABELS / f"{name}.txt")

        if image is None or gt is None:
            print(f"ERROR: Could not load {name}")
            continue

        mask, hsv = red_mask(image)

        x1, y1, x2, y2 = gt

        left = max(0, int(np.floor(x1)))
        top = max(0, int(np.floor(y1)))
        right = min(WIDTH, int(np.ceil(x2)))
        bottom = min(HEIGHT, int(np.ceil(y2)))

        roi_mask = mask[top:bottom, left:right]
        roi_hsv = hsv[top:bottom, left:right]

        roi_height, roi_width = roi_mask.shape

        print("\n" + "=" * 85)
        print(name)
        print(f"GT: x={x1:.1f}..{x2:.1f}, y={y1:.1f}..{y2:.1f}")
        print(f"ROI dimensions: {roi_width} x {roi_height}")
        print("-" * 85)
        print(
            f"{'Band':>5} {'Y range':>15} {'Red px':>10} "
            f"{'Red %':>9} {'Median H':>10} "
            f"{'Median S':>10} {'Median V':>10} "
            f"{'Red X range':>18}"
        )

        band_height = roi_height / BANDS

        for i in range(BANDS):
            by1 = int(round(i * band_height))
            by2 = int(round((i + 1) * band_height))

            band_mask = roi_mask[by1:by2]
            band_hsv = roi_hsv[by1:by2]

            red_y, red_x = np.where(band_mask > 0)

            red_count = len(red_x)
            total = band_mask.size
            red_percent = 100 * red_count / total if total else 0

            if red_count:
                pixels = band_hsv[band_mask > 0]
                med_h, med_s, med_v = np.median(
                    pixels, axis=0
                )

                x_min = left + int(red_x.min())
                x_max = left + int(red_x.max())

                x_range = f"{x_min}..{x_max}"
            else:
                med_h = med_s = med_v = 0
                x_range = "NONE"

            absolute_y1 = top + by1
            absolute_y2 = top + by2

            print(
                f"{i+1:5d} "
                f"{absolute_y1:6d}..{absolute_y2:<6d} "
                f"{red_count:10d} "
                f"{red_percent:8.2f}% "
                f"{med_h:10.1f} "
                f"{med_s:10.1f} "
                f"{med_v:10.1f} "
                f"{x_range:>18}"
            )

            rows.append({
                "image": name,
                "band": i + 1,
                "y_start": absolute_y1,
                "y_end": absolute_y2,
                "red_pixels": red_count,
                "red_percent": red_percent,
                "median_hue": med_h,
                "median_saturation": med_s,
                "median_value": med_v,
                "red_x_range": x_range,
            })

        # Connected components within the GT region.
        count, component_labels, stats, centroids = (
            cv2.connectedComponentsWithStats(roi_mask, 8)
        )

        print("\nLargest red components inside GT:")

        components = []

        for i in range(1, count):
            x, y, w, h, area = stats[i]
            components.append((area, x, y, w, h))

        components.sort(reverse=True)

        for area, x, y, w, h in components[:5]:
            print(
                f"  area={area:7d} "
                f"bbox=({left+x},{top+y},{w},{h})"
            )

        # Create visual report.
        crop = image[top:bottom, left:right].copy()

        # Draw the red-mask pixels in magenta.
        crop[roi_mask > 0] = (
            0.5 * crop[roi_mask > 0]
            + 0.5 * np.array([255, 0, 255])
        ).astype(np.uint8)

        # Draw horizontal band boundaries.
        for i in range(1, BANDS):
            y = int(round(i * band_height))
            cv2.line(
                crop,
                (0, y),
                (roi_width - 1, y),
                (0, 255, 255),
                1,
            )

        cv2.rectangle(
            crop,
            (0, 0),
            (roi_width - 1, roi_height - 1),
            (0, 255, 0),
            2,
        )

        # Resize for easier viewing.
        scale = min(1200 / roi_width, 1000 / roi_height)
        display = cv2.resize(
            crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_NEAREST,
        )

        cv2.imwrite(
            str(OUTPUT / f"{name}_rendered_pixels.jpg"),
            display,
        )

        print(
            "\nVisual report:",
            OUTPUT / f"{name}_rendered_pixels.jpg",
        )

    csv_path = OUTPUT / "vertical_pixel_profile.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 85)
    print("INVESTIGATION COMPLETE")
    print("CSV:", csv_path)
    print("Reports:", OUTPUT)
    print("Original dataset and models unchanged.")
    print("=" * 85)


if __name__ == "__main__":
    main()

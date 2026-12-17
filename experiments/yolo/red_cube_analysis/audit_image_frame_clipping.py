import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "experiments/yolo/dataset_generation")
import generate_labels as gl

ROOT = Path("experiments/yolo/dataset_generation")
META = ROOT / "staging_full/metadata"
IMAGES = ROOT / "staging_full/images"
LABELS = ROOT / "staging_full/labels"

OUTPUT = Path(
    "experiments/yolo/red_cube_analysis/image_frame_clipping"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "expanded_x01_y00_yaw_p15",
    "expanded_x03_y00_yaw_zero",
    "expanded_x04_y00_yaw_m15",
]

IMAGE_RECT = np.array([
    [0, 0],
    [gl.WIDTH - 1, 0],
    [gl.WIDTH - 1, gl.HEIGHT - 1],
    [0, gl.HEIGHT - 1],
], dtype=np.float32)


def bbox(points):
    if points is None or len(points) == 0:
        return None

    return np.array([
        np.min(points[:, 0]),
        np.min(points[:, 1]),
        np.max(points[:, 0]),
        np.max(points[:, 1]),
    ], dtype=np.float64)


def read_label(path):
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) == 5 and int(values[0]) == 0:
            cx, cy, w, h = map(float, values[1:])
            return np.array([
                (cx - w / 2) * gl.WIDTH,
                (cy - h / 2) * gl.HEIGHT,
                (cx + w / 2) * gl.WIDTH,
                (cy + h / 2) * gl.HEIGHT,
            ])
    return None


def iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - inter
    return inter / union if union else 0


def red_pixel_bbox(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 70, 35]),
                    np.array([12, 255, 255])),
        cv2.inRange(hsv, np.array([168, 70, 35]),
                    np.array([180, 255, 255])),
    )

    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return None

    return np.array([
        xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    ], dtype=np.float64)


def main():
    print("=" * 78)
    print("M6.4.16: PROJECTED SILHOUETTE IMAGE-FRAME CLIPPING AUDIT")
    print("=" * 78)

    for name in TARGETS:
        metadata = json.loads(
            (META / f"{name}.json").read_text()
        )

        pose = metadata["actual_pose"]

        camera_position, camera_rotation = gl.calculate_camera_pose(
            np.array(pose["position"], dtype=np.float64),
            np.array(pose["quaternion"], dtype=np.float64),
        )

        projected = gl.project_obstacle_to_image(
            "red_cube",
            gl.OBSTACLES["red_cube"],
            camera_position,
            camera_rotation,
        )

        if projected is None or len(projected) < 3:
            print(f"\n{name}: insufficient projected points")
            continue

        projected = np.asarray(projected, dtype=np.float32)

        # Convex hull of the projected cuboid silhouette.
        hull = cv2.convexHull(projected).reshape(-1, 2)

        # Clip the actual polygon against the image rectangle.
        area, intersection = cv2.intersectConvexConvex(
            hull.astype(np.float32),
            IMAGE_RECT,
        )

        if intersection is None or len(intersection) < 3:
            print(f"\n{name}: no visible polygon intersection")
            continue

        clipped_bbox = bbox(intersection.reshape(-1, 2))
        old_bbox = gl.generate_bbox(projected)
        old_bbox = np.asarray(old_bbox, dtype=np.float64)

        stored_bbox = read_label(
            LABELS / f"{name}.txt"
        )

        image = cv2.imread(str(IMAGES / f"{name}.png"))
        pixel_bbox = red_pixel_bbox(image)

        print("\n" + "-" * 78)
        print(name)
        print(f"Projected hull vertices: {len(hull)}")
        print(f"Visible intersection area: {area:.2f} px")

        print("Old independently clamped bbox:")
        print(np.round(old_bbox, 2))

        print("Correct polygon-clipped bbox:")
        print(np.round(clipped_bbox, 2))

        print("Stored label bbox:")
        print(np.round(stored_bbox, 2))

        print("HSV red-pixel bbox:")
        print(np.round(pixel_bbox, 2) if pixel_bbox is not None else None)

        print(
            "Old vs clipped IoU:",
            f"{iou(old_bbox, clipped_bbox):.4f}"
        )

        if pixel_bbox is not None:
            print(
                "Clipped vs red-pixel IoU:",
                f"{iou(clipped_bbox, pixel_bbox):.4f}"
            )

        print(
            "Vertical reduction:",
            f"{old_bbox[3]-old_bbox[1]:.2f} -> "
            f"{clipped_bbox[3]-clipped_bbox[1]:.2f} px"
        )

        # Save a comparison overlay.
        overlay = image.copy()

        for box, color, label in [
            (old_bbox, (0, 255, 0), "OLD LABEL"),
            (clipped_bbox, (255, 255, 0), "CLIPPED POLYGON"),
        ]:
            x1, y1, x2, y2 = np.round(box).astype(int)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                overlay, label,
                (max(5, x1), max(25, y1 + 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2,
            )

        if pixel_bbox is not None:
            x1, y1, x2, y2 = np.round(pixel_bbox).astype(int)
            cv2.rectangle(
                overlay, (x1, y1), (x2, y2), (255, 0, 255), 2
            )

        cv2.imwrite(
            str(OUTPUT / f"{name}_clipping_comparison.jpg"),
            overlay,
        )

    print("\n" + "=" * 78)
    print("AUDIT COMPLETE")
    print("Reports:", OUTPUT)
    print("No labels, images, or models modified.")
    print("=" * 78)


if __name__ == "__main__":
    main()

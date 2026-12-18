import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    "experiments/yolo/dataset_generation"
)

import generate_labels as gl


ROOT = Path("experiments/yolo/dataset_generation")

METADATA = ROOT / "staging_full/metadata"
LABELS = ROOT / "staging_full/labels"

TARGETS = [
    "expanded_x01_y00_yaw_p15",
    "expanded_x03_y00_yaw_zero",
    "expanded_x04_y00_yaw_m15",
]

W = gl.WIDTH
H = gl.HEIGHT

obstacle = gl.OBSTACLES["red_cube"]


def read_label(path):
    for line in path.read_text().splitlines():
        values = line.split()

        if len(values) != 5 or int(values[0]) != 0:
            continue

        cx, cy, width, height = map(float, values[1:])

        return np.array([
            (cx - width / 2) * W,
            (cy - height / 2) * H,
            (cx + width / 2) * W,
            (cy + height / 2) * H,
        ])

    return None


def bbox_metrics(a, b):
    intersection_width = max(
        0.0,
        min(a[2], b[2]) - max(a[0], b[0])
    )

    intersection_height = max(
        0.0,
        min(a[3], b[3]) - max(a[1], b[1])
    )

    intersection = intersection_width * intersection_height

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    iou = intersection / union if union else 0

    return iou


def main():
    print("=" * 78)
    print("M6.4.14: RED-CUBE GEOMETRIC PROJECTION AUDIT")
    print("=" * 78)

    for name in TARGETS:
        print("\n" + "-" * 78)
        print(name)

        metadata = json.loads(
            (METADATA / f"{name}.json").read_text()
        )

        actual_pose = metadata["actual_pose"]

        drone_position = np.array(
            actual_pose["position"],
            dtype=np.float64
        )

        drone_quaternion = np.array(
            actual_pose["quaternion"],
            dtype=np.float64
        )

        recorded_camera = np.array(
            metadata["camera_world_position"],
            dtype=np.float64
        )

        camera_position, camera_rotation = (
            gl.calculate_camera_pose(
                drone_position,
                drone_quaternion
            )
        )

        camera_position_error = np.linalg.norm(
            camera_position - recorded_camera
        )

        projected_points = gl.project_obstacle_to_image(
            "red_cube",
            obstacle,
            camera_position,
            camera_rotation
        )

        geometric_bbox = gl.generate_bbox(
            projected_points
        )

        stored_bbox = read_label(
            LABELS / f"{name}.txt"
        )

        if geometric_bbox is None or stored_bbox is None:
            print("ERROR: Missing projected or stored bounding box")
            continue

        geometric_bbox = np.array(geometric_bbox)

        difference = geometric_bbox - stored_bbox

        print(f"Camera position error: {camera_position_error:.9f} m")

        print(
            "Recomputed geometric bbox: "
            f"{np.round(geometric_bbox, 3)}"
        )

        print(
            "Stored label bbox:         "
            f"{np.round(stored_bbox, 3)}"
        )

        print(
            "Coordinate differences:    "
            f"{np.round(difference, 3)} px"
        )

        print(
            f"Geometric/stored IoU:       "
            f"{bbox_metrics(geometric_bbox, stored_bbox):.6f}"
        )

        print(
            f"Maximum coordinate error:  "
            f"{np.max(np.abs(difference)):.4f} px"
        )

    print("\n" + "=" * 78)
    print("PROJECTION AUDIT COMPLETE")
    print("No dataset or model files modified.")
    print("=" * 78)


if __name__ == "__main__":
    main()

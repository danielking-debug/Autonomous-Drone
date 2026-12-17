import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "experiments/yolo/dataset_generation")
import generate_labels as gl

ROOT = Path("experiments/yolo/dataset_generation")
DATASET = ROOT / "dataset_split"

STAGING_DIRS = [
    ROOT / "staging_full",
    ROOT / "staging_red_cube",
    ROOT / "staging_red_cube_targeted",
    ROOT / "staging",
    ROOT / "staging_expanded",
    ROOT / "staging_expanded_pilot_backup",
]

OUTPUT = Path(
    "experiments/yolo/red_cube_analysis/full_dataset_clipping"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}


def polygon_clipped_bbox(points):
    if points is None or len(points) < 3:
        return None

    points = np.asarray(points, dtype=np.float32)

    hull = cv2.convexHull(points).reshape(-1, 2)

    image_rect = np.array([
        [0, 0],
        [gl.WIDTH - 1, 0],
        [gl.WIDTH - 1, gl.HEIGHT - 1],
        [0, gl.HEIGHT - 1],
    ], dtype=np.float32)

    _, intersection = cv2.intersectConvexConvex(
        hull,
        image_rect,
    )

    if intersection is None or len(intersection) < 3:
        return None

    visible = intersection.reshape(-1, 2)

    return np.array([
        visible[:, 0].min(),
        visible[:, 1].min(),
        visible[:, 0].max(),
        visible[:, 1].max(),
    ], dtype=np.float64)


def stored_boxes(path):
    result = []

    for line_number, line in enumerate(
        path.read_text().splitlines(), 1
    ):
        values = line.split()

        if len(values) != 5:
            raise ValueError(
                f"Invalid label at {path}:{line_number}"
            )

        class_id = int(values[0])
        cx, cy, width, height = map(float, values[1:])

        result.append((
            class_id,
            np.array([
                (cx - width / 2) * gl.WIDTH,
                (cy - height / 2) * gl.HEIGHT,
                (cx + width / 2) * gl.WIDTH,
                (cy + height / 2) * gl.HEIGHT,
            ]),
        ))

    return result


def build_metadata_index():
    index = {}

    for staging in STAGING_DIRS:
        metadata_dir = staging / "metadata"

        if not metadata_dir.exists():
            continue

        for path in metadata_dir.glob("*.json"):
            index.setdefault(path.stem, path)

    return index


def main():
    metadata_index = build_metadata_index()

    rows = []
    missing_metadata = []
    missing_images = []
    errors = []

    print("=" * 78)
    print("M6.4.17: FULL DATASET POLYGON-CLIPPING AUDIT")
    print("=" * 78)
    print("Metadata records indexed:", len(metadata_index))

    for split in ("train", "val", "test"):
        image_dir = DATASET / "images" / split
        label_dir = DATASET / "labels" / split

        images = sorted(image_dir.glob("*.png"))

        split_rows = []

        for image_path in images:
            name = image_path.stem
            metadata_path = metadata_index.get(name)
            label_path = label_dir / f"{name}.txt"

            if metadata_path is None:
                missing_metadata.append(name)
                continue

            if not label_path.exists():
                errors.append(f"Missing label: {name}")
                continue

            try:
                metadata = json.loads(metadata_path.read_text())
                pose = metadata["actual_pose"]

                camera_position, camera_rotation = (
                    gl.calculate_camera_pose(
                        np.asarray(pose["position"], dtype=np.float64),
                        np.asarray(pose["quaternion"], dtype=np.float64),
                    )
                )

                for class_id, old_box in stored_boxes(label_path):
                    obstacle_name = CLASS_NAMES[class_id]
                    obstacle = gl.OBSTACLES[obstacle_name]

                    points = gl.project_obstacle_to_image(
                        obstacle_name,
                        obstacle,
                        camera_position,
                        camera_rotation,
                    )

                    new_box = polygon_clipped_bbox(points)

                    if new_box is None:
                        errors.append(
                            f"No projected box: {name}, {obstacle_name}"
                        )
                        continue

                    difference = new_box - old_box
                    max_error = float(
                        np.max(np.abs(difference))
                    )

                    row = {
                        "split": split,
                        "image": name,
                        "class": obstacle_name,
                        "old_x1": old_box[0],
                        "old_y1": old_box[1],
                        "old_x2": old_box[2],
                        "old_y2": old_box[3],
                        "new_x1": new_box[0],
                        "new_y1": new_box[1],
                        "new_x2": new_box[2],
                        "new_y2": new_box[3],
                        "max_coordinate_change_px": max_error,
                        "needs_repair": max_error > 1.0,
                    }

                    rows.append(row)
                    split_rows.append(row)

            except Exception as exc:
                errors.append(f"{name}: {exc}")

        print(f"\n{split.upper()}:")
        print("Images:", len(images))
        print("Annotations audited:", len(split_rows))

        for class_name in CLASS_NAMES.values():
            selected = [
                row for row in split_rows
                if row["class"] == class_name
            ]

            changed = [
                row for row in selected
                if row["needs_repair"]
            ]

            print(
                f"  {class_name:16} "
                f"annotations={len(selected):3d} "
                f"requiring repair={len(changed):3d}"
            )

    csv_path = OUTPUT / "full_dataset_clipping_audit.csv"

    if rows:
        with open(csv_path, "w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

    print("\n" + "=" * 78)
    print("FINAL AUDIT SUMMARY")
    print("=" * 78)

    print("Total annotations:", len(rows))
    print(
        "Annotations requiring repair:",
        sum(row["needs_repair"] for row in rows)
    )
    print("Missing metadata:", len(missing_metadata))
    print("Errors:", len(errors))

    if missing_metadata:
        print("\nMissing metadata examples:", missing_metadata[:10])

    if errors:
        print("\nErrors:")
        for error in errors[:20]:
            print(" ", error)

    print("\nCSV:", csv_path)

    if not missing_metadata and not errors:
        print("FULL DATASET AUDIT: COMPLETED")
    else:
        print("FULL DATASET AUDIT: INCOMPLETE")


if __name__ == "__main__":
    main()

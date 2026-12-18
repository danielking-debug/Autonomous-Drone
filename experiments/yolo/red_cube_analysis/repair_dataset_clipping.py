import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, "experiments/yolo/dataset_generation")
import generate_labels as gl


ROOT = Path("experiments/yolo/dataset_generation")
DATASET = ROOT / "dataset_split"

AUDIT = Path(
    "experiments/yolo/red_cube_analysis/full_dataset_clipping/"
    "full_dataset_clipping_audit.csv"
)

WIDTH = gl.WIDTH
HEIGHT = gl.HEIGHT


def load_audit():
    records = {}

    with open(AUDIT, newline="") as file:
        for row in csv.DictReader(file):
            key = (row["split"], row["image"], row["class"])
            records[key] = row

    return records


def parse_label(line):
    values = line.split()

    class_id = int(values[0])
    cx, cy, width, height = map(float, values[1:])

    box = np.array([
        (cx - width / 2) * WIDTH,
        (cy - height / 2) * HEIGHT,
        (cx + width / 2) * WIDTH,
        (cy + height / 2) * HEIGHT,
    ])

    return class_id, box


def serialize_box(class_id, box):
    values = gl.to_yolo(tuple(box))

    if values is None or len(values) != 4:
        raise ValueError("YOLO conversion failed")

    values = tuple(float(value) for value in values)

    if not all(np.isfinite(values)):
        raise ValueError("Non-finite YOLO coordinates")

    cx, cy, width, height = values

    reconstructed = np.array([
        (cx - width / 2) * WIDTH,
        (cy - height / 2) * HEIGHT,
        (cx + width / 2) * WIDTH,
        (cy + height / 2) * HEIGHT,
    ])

    error = float(np.max(np.abs(reconstructed - box)))

    if error > 0.02:
        raise ValueError(
            f"YOLO serialization error too large: {error:.4f}px"
        )

    if not (
        0 <= cx <= 1
        and 0 < cy <= 1
        and 0 < width <= 1
        and 0 < height <= 1
        and 0 <= reconstructed[0] <= reconstructed[2] <= WIDTH
        and 0 <= reconstructed[1] <= reconstructed[3] <= HEIGHT
    ):
        raise ValueError("Invalid repaired bounding box")

    decimals = getattr(gl, "YOLO_DECIMALS", 6)

    return (
        f"{class_id} "
        f"{cx:.{decimals}f} "
        f"{cy:.{decimals}f} "
        f"{width:.{decimals}f} "
        f"{height:.{decimals}f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply repairs after validation",
    )
    args = parser.parse_args()

    records = load_audit()

    prepared = []
    changed_files = set()
    class_changes = {}

    print("=" * 78)
    print("M6.4.18: CONTROLLED DATASET CLIPPING REPAIR")
    print("=" * 78)

    for split in ("train", "val", "test"):
        label_dir = DATASET / "labels" / split

        for path in sorted(label_dir.glob("*.txt")):
            name = path.stem
            lines = path.read_text().splitlines()

            output_lines = []
            changed = False

            for line in lines:
                class_id, old_box = parse_label(line)

                class_name = {
                    0: "red_cube",
                    1: "blue_cylinder",
                    2: "green_wall",
                }[class_id]

                key = (split, name, class_name)

                if key not in records:
                    raise ValueError(
                        f"Missing audit record: {key}"
                    )

                row = records[key]

                audit_old = np.array([
                    float(row["old_x1"]),
                    float(row["old_y1"]),
                    float(row["old_x2"]),
                    float(row["old_y2"]),
                ])

                audit_new = np.array([
                    float(row["new_x1"]),
                    float(row["new_y1"]),
                    float(row["new_x2"]),
                    float(row["new_y2"]),
                ])

                if np.max(np.abs(old_box - audit_old)) > 0.02:
                    raise ValueError(
                        f"Original label mismatch: {key}"
                    )

                if row["needs_repair"] == "True":
                    output_lines.append(
                        serialize_box(class_id, audit_new)
                    )

                    changed = True

                    class_changes[class_name] = (
                        class_changes.get(class_name, 0) + 1
                    )
                else:
                    output_lines.append(line)

            if changed:
                prepared.append((
                    split,
                    path,
                    "\n".join(output_lines) + "\n",
                ))
                changed_files.add((split, name))

    print("Files requiring repair:", len(prepared))
    print("Annotations requiring repair:", sum(class_changes.values()))

    for class_name, count in sorted(class_changes.items()):
        print(f"  {class_name:16} {count}")

    if not args.apply:
        print("\nDRY RUN: PASSED")
        print("No files modified.")
        print("Run with --apply to create backups and repair labels.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    backup_root = (
        Path("experiments/yolo/red_cube_analysis")
        / f"labels_polygon_backup_{timestamp}"
    )

    # Back up every affected label file first.
    for split, path, _ in prepared:
        destination = backup_root / split / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)

    # Only write after all backups have succeeded.
    for split, path, content in prepared:
        temporary = path.with_suffix(".txt.tmp")
        temporary.write_text(content)
        temporary.replace(path)

    print("\nREPAIR APPLIED")
    print("Backup directory:", backup_root)
    print("Repaired files:", len(prepared))
    print("Original images and metadata untouched.")
    print("Model checkpoints untouched.")


if __name__ == "__main__":
    main()

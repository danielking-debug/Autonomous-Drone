from pathlib import Path
from collections import Counter
import math

import cv2

ROOT = Path("experiments/yolo/dataset_generation/dataset_split")

SPLITS = ("train", "val", "test")

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}

EXPECTED = {
    "train": {"images": 177, "annotations": 306},
    "val": {"images": 30, "annotations": 54},
    "test": {"images": 15, "annotations": 29},
}

TOLERANCE = 0.000002


def main():
    print("=" * 78)
    print("M6.4.20: POST-REPAIR DATASET INTEGRITY AUDIT")
    print("=" * 78)

    total_images = 0
    total_annotations = 0
    total_errors = 0

    global_counts = Counter()

    for split in SPLITS:
        image_dir = ROOT / "images" / split
        label_dir = ROOT / "labels" / split

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )

        labels = sorted(label_dir.glob("*.txt"))

        image_stems = [p.stem for p in images]
        label_stems = [p.stem for p in labels]

        errors = []
        counts = Counter()
        annotations = 0

        if len(image_stems) != len(set(image_stems)):
            errors.append("Duplicate image filenames")

        if len(label_stems) != len(set(label_stems)):
            errors.append("Duplicate label filenames")

        image_set = set(image_stems)
        label_set = set(label_stems)

        for name in sorted(image_set - label_set):
            errors.append(f"Missing label: {name}")

        for name in sorted(label_set - image_set):
            errors.append(f"Missing image: {name}")

        for image_path in images:
            image = cv2.imread(str(image_path))

            if image is None:
                errors.append(f"Unreadable image: {image_path.name}")
            elif image.shape[:2] != (960, 1280):
                errors.append(
                    f"Unexpected image dimensions: "
                    f"{image_path.name} {image.shape[:2]}"
                )

        for label_path in labels:
            lines = label_path.read_text().splitlines()

            if not lines:
                errors.append(f"Empty label: {label_path.name}")
                continue

            for line_number, line in enumerate(lines, 1):
                values = line.split()

                if len(values) != 5:
                    errors.append(
                        f"Invalid field count: {label_path.name}:{line_number}"
                    )
                    continue

                try:
                    class_id = int(values[0])
                    cx, cy, width, height = map(float, values[1:])
                except ValueError:
                    errors.append(
                        f"Invalid numeric value: {label_path.name}:{line_number}"
                    )
                    continue

                if class_id not in CLASS_NAMES:
                    errors.append(
                        f"Invalid class ID: {label_path.name}:{line_number}"
                    )
                    continue

                coordinates = (cx, cy, width, height)

                if not all(math.isfinite(v) for v in coordinates):
                    errors.append(
                        f"Non-finite coordinate: {label_path.name}:{line_number}"
                    )
                    continue

                if not (
                    -TOLERANCE <= cx <= 1 + TOLERANCE
                    and -TOLERANCE <= cy <= 1 + TOLERANCE
                    and 0 < width <= 1 + TOLERANCE
                    and 0 < height <= 1 + TOLERANCE
                ):
                    errors.append(
                        f"Out-of-range coordinate: "
                        f"{label_path.name}:{line_number}"
                    )
                    continue

                x1 = cx - width / 2
                y1 = cy - height / 2
                x2 = cx + width / 2
                y2 = cy + height / 2

                if not (
                    -TOLERANCE <= x1 <= x2 <= 1 + TOLERANCE
                    and -TOLERANCE <= y1 <= y2 <= 1 + TOLERANCE
                ):
                    errors.append(
                        f"Bounding box outside image: "
                        f"{label_path.name}:{line_number}"
                    )
                    continue

                counts[class_id] += 1
                annotations += 1

        total_images += len(images)
        total_annotations += annotations
        total_errors += len(errors)
        global_counts.update(counts)

        print(f"\n{split.upper()}")
        print("-" * 50)
        print("Images:", len(images))
        print("Labels:", len(labels))
        print("Annotations:", annotations)

        for class_id, name in CLASS_NAMES.items():
            print(f"{name:16} {counts[class_id]:4d}")

        expected = EXPECTED[split]

        if len(images) != expected["images"]:
            errors.append("Unexpected image count")

        if annotations != expected["annotations"]:
            errors.append("Unexpected annotation count")

        if errors:
            print("ERRORS:", len(errors))
            for error in errors[:20]:
                print(" ", error)
        else:
            print("Split integrity: PASSED")

    print("\n" + "=" * 78)
    print("FINAL SUMMARY")
    print("=" * 78)

    print("Total images:", total_images)
    print("Total annotations:", total_annotations)

    for class_id, name in CLASS_NAMES.items():
        print(f"{name:16} {global_counts[class_id]:4d}")

    print("Total errors:", total_errors)

    if total_errors == 0 and total_images == 222 and total_annotations == 389:
        print("\nDATASET INTEGRITY: PASSED")
    else:
        print("\nDATASET INTEGRITY: FAILED")


if __name__ == "__main__":
    main()

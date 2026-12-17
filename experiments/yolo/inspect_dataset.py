from pathlib import Path
import cv2
import random

ROOT = Path(
    "experiments/yolo/dataset_generation/dataset_split"
)

OUTPUT = Path(
    "experiments/yolo/dataset_generation/dataset_inspection"
)

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}

SPLITS = {
    "train": 6,
    "val": 6,
    "test": 6,
}

random.seed(42)

OUTPUT.mkdir(parents=True, exist_ok=True)


def annotate_image(image_path, label_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Cannot read {image_path}")

    height, width = image.shape[:2]

    if label_path.exists():

        for line in label_path.read_text().splitlines():

            values = line.split()

            if len(values) != 5:
                continue

            class_id, cx, cy, bw, bh = map(float, values)

            x1 = int((cx - bw / 2) * width)
            y1 = int((cy - bh / 2) * height)
            x2 = int((cx + bw / 2) * width)
            y2 = int((cy + bh / 2) * height)

            name = CLASS_NAMES[int(class_id)]

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                image,
                name,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    return image


for split, sample_count in SPLITS.items():

    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    images = sorted(image_dir.glob("*.png"))

    if not images:
        print(f"No images found for {split}")
        continue

    selected = random.sample(
        images,
        min(sample_count, len(images)),
    )

    print(f"\n{split.upper()}")

    for image_path in selected:

        label_path = (
            label_dir / f"{image_path.stem}.txt"
        )

        annotated = annotate_image(
            image_path,
            label_path,
        )

        output_path = (
            OUTPUT /
            f"{split}_{image_path.stem}.jpg"
        )

        cv2.imwrite(
            str(output_path),
            annotated,
        )

        print(f"Saved: {output_path}")


print("\nDATASET VISUAL INSPECTION: COMPLETED")

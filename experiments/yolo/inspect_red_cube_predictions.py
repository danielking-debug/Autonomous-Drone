from pathlib import Path
from ultralytics import YOLO

MODEL = Path(
    "runs/detect/experiments/yolo/training/"
    "baseline_10_epochs/weights/best.pt"
)

IMAGE_DIR = Path(
    "experiments/yolo/dataset_generation/"
    "dataset_split/images/test"
)

LABEL_DIR = Path(
    "experiments/yolo/dataset_generation/"
    "dataset_split/labels/test"
)

CLASSES = ["red_cube", "blue_cylinder", "green_wall"]

CONFIDENCE = 0.001
IOU_THRESHOLD = 0.50


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def load_red_cubes(path):
    objects = []

    for line in path.read_text().splitlines():
        values = line.split()

        if len(values) != 5:
            continue

        cls, cx, cy, w, h = values

        if int(cls) != 0:
            continue

        cx, cy, w, h = map(float, (cx, cy, w, h))

        objects.append((
            (cx - w / 2) * 1280,
            (cy - h / 2) * 960,
            (cx + w / 2) * 1280,
            (cy + h / 2) * 960,
        ))

    return objects


def main():
    model = YOLO(str(MODEL))

    total = 0
    correct = 0
    confused = 0
    missed = 0

    for image_path in sorted(IMAGE_DIR.glob("*.png")):

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        ground_truth = load_red_cubes(label_path)

        if not ground_truth:
            continue

        result = model.predict(
            source=str(image_path),
            imgsz=416,
            device="cpu",
            conf=CONFIDENCE,
            verbose=False
        )[0]

        predictions = []

        if result.boxes is not None:
            for box in result.boxes:
                predictions.append({
                    "class": int(box.cls.item()),
                    "confidence": float(box.conf.item()),
                    "box": tuple(float(v) for v in box.xyxy[0].tolist())
                })

        print(f"\n========== {image_path.stem} ==========")

        for index, gt_box in enumerate(ground_truth, start=1):
            total += 1

            candidates = []

            for prediction in predictions:
                overlap = iou(gt_box, prediction["box"])

                if overlap >= IOU_THRESHOLD:
                    candidates.append((overlap, prediction))

            if not candidates:
                missed += 1
                print(f"RED CUBE {index}: MISSED")
                continue

            overlap, best = max(
                candidates,
                key=lambda item: item[0]
            )

            predicted_name = CLASSES[best["class"]]

            if best["class"] == 0:
                correct += 1
                status = "CORRECT"
            else:
                confused += 1
                status = "MISCLASSIFIED"

            print(
                f"RED CUBE {index}: {status}\n"
                f"  Predicted class: {predicted_name}\n"
                f"  Confidence:      {best['confidence']:.4f}\n"
                f"  IoU:             {overlap:.4f}\n"
                f"  Bounding box:    {best['box']}"
            )

    print("\n========== RED CUBE SUMMARY ==========")
    print(f"Total:          {total}")
    print(f"Correct:        {correct}")
    print(f"Misclassified:  {confused}")
    print(f"Missed:         {missed}")

    if total:
        print(f"Correct rate:   {correct / total:.2%}")


if __name__ == "__main__":
    main()

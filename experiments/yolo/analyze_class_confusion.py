from pathlib import Path
from collections import defaultdict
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
CONFIDENCE = 0.10
IOU_THRESHOLD = 0.50

def load_ground_truth(path):
    objects = []

    for line in path.read_text().splitlines():
        values = line.split()

        if len(values) != 5:
            continue

        cls, cx, cy, w, h = values
        cx, cy, w, h = map(float, (cx, cy, w, h))

        objects.append({
            "class": int(cls),
            "box": (
                (cx - w / 2) * 1280,
                (cy - h / 2) * 960,
                (cx + w / 2) * 1280,
                (cy + h / 2) * 960,
            )
        })

    return objects


def calculate_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def match_without_class(gt, predictions):
    candidates = []

    for gi, ground in enumerate(gt):
        for pi, prediction in enumerate(predictions):
            iou = calculate_iou(
                ground["box"],
                prediction["box"]
            )

            if iou >= IOU_THRESHOLD:
                candidates.append((iou, gi, pi))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()
    matches = []

    for iou, gi, pi in candidates:
        if gi in matched_gt or pi in matched_predictions:
            continue

        matched_gt.add(gi)
        matched_predictions.add(pi)

        matches.append((gi, pi, iou))

    return matches, matched_gt, matched_predictions


def main():
    model = YOLO(str(MODEL))

    confusion = [
        [0 for _ in range(len(CLASSES) + 1)]
        for _ in range(len(CLASSES))
    ]

    viewpoint_results = defaultdict(
        lambda: {"correct": 0, "wrong": 0, "missed": 0}
    )

    total_correct = 0
    total_wrong = 0
    total_missed = 0
    total_unmatched_predictions = 0

    images = sorted(IMAGE_DIR.glob("*.png"))

    print(f"Test images: {len(images)}")
    print(f"Confidence threshold: {CONFIDENCE}")
    print(f"IoU threshold: {IOU_THRESHOLD}")

    for image_path in images:
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            print(f"Missing label: {label_path}")
            continue

        gt = load_ground_truth(label_path)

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
                    "box": tuple(
                        float(v) for v in box.xyxy[0].tolist()
                    )
                })

        matches, matched_gt, matched_predictions = (
            match_without_class(gt, predictions)
        )

        parts = image_path.stem.split("_")
        viewpoint = f"{parts[1]}_{parts[2]}"

        for gi, pi, iou in matches:
            actual = gt[gi]["class"]
            predicted = predictions[pi]["class"]

            if actual == predicted:
                confusion[actual][predicted] += 1
                total_correct += 1
                viewpoint_results[viewpoint]["correct"] += 1
            else:
                confusion[actual][predicted] += 1
                total_wrong += 1
                viewpoint_results[viewpoint]["wrong"] += 1

                print(
                    f"CLASS ERROR: {image_path.stem} | "
                    f"Actual={CLASSES[actual]} | "
                    f"Predicted={CLASSES[predicted]} | "
                    f"Confidence={predictions[pi]['confidence']:.3f} | "
                    f"IoU={iou:.3f}"
                )

        for gi, ground in enumerate(gt):
            if gi not in matched_gt:
                confusion[ground["class"]][3] += 1
                total_missed += 1
                viewpoint_results[viewpoint]["missed"] += 1

        total_unmatched_predictions += (
            len(predictions) - len(matched_predictions)
        )

    print("\n========== CLASS CONFUSION MATRIX ==========")
    print("Rows = actual class; columns = predicted class")
    print("Last column = missed detection\n")

    headers = CLASSES + ["MISSED"]
    print(f"{'ACTUAL':<18}" + "".join(f"{h:>16}" for h in headers))

    for i, name in enumerate(CLASSES):
        print(
            f"{name:<18}"
            + "".join(f"{value:>16}" for value in confusion[i])
        )

    matched_total = total_correct + total_wrong

    print("\n========== SUMMARY ==========")
    print(f"Correct classifications: {total_correct}")
    print(f"Wrong classifications:   {total_wrong}")
    print(f"Missed objects:          {total_missed}")
    print(f"Unmatched predictions:   {total_unmatched_predictions}")

    if matched_total:
        print(
            "Classification accuracy among matched objects: "
            f"{total_correct / matched_total:.4f}"
        )

    print("\n========== VIEWPOINT ANALYSIS ==========")

    for viewpoint in sorted(viewpoint_results):
        stats = viewpoint_results[viewpoint]

        print(
            f"{viewpoint}: "
            f"correct={stats['correct']}, "
            f"wrong={stats['wrong']}, "
            f"missed={stats['missed']}"
        )

    print("\nCLASS CONFUSION ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()

from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO


DATASET = Path(
    "experiments/yolo/dataset_generation/dataset_split"
)

MODEL = Path(
    "runs/detect/experiments/yolo/training/"
    "smoke_test-2/weights/best.pt"
)

OUTPUT = Path(
    "experiments/yolo/evaluation/comparison"
)

CLASS_NAMES = {
    0: "red_cube",
    1: "blue_cylinder",
    2: "green_wall",
}


def draw_ground_truth(image, label_path):
    height, width = image.shape[:2]

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        class_id, xc, yc, bw, bh = map(
            float,
            line.split(),
        )

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)

        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3,
        )

        cv2.putText(
            image,
            CLASS_NAMES[int(class_id)],
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    return image


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = YOLO(str(MODEL))

    test_images = sorted(
        (DATASET / "images" / "test").glob("*.png")
    )

    for image_path in test_images:

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Cannot read {image_path}"
            )

        label_path = (
            DATASET / "labels" / "test" /
            f"{image_path.stem}.txt"
        )

        ground_truth = draw_ground_truth(
            image.copy(),
            label_path,
        )

        results = model.predict(
            source=image,
            imgsz=416,
            device="cpu",
            conf=0.25,
            iou=0.45,
            agnostic_nms=False,
            verbose=False,
        )

        prediction = results[0].plot()

        ground_truth = cv2.resize(
            ground_truth,
            (640, 480),
        )

        prediction = cv2.resize(
            prediction,
            (640, 480),
        )

        comparison = np.hstack(
            (ground_truth, prediction)
        )

        cv2.putText(
            comparison,
            "GROUND TRUTH",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            comparison,
            "YOLO PREDICTIONS",
            (655, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        output_path = (
            OUTPUT / f"{image_path.stem}_comparison.jpg"
        )

        cv2.imwrite(
            str(output_path),
            comparison,
        )

        print("Saved:", output_path)

    print("\nCOMPARISON GENERATION: COMPLETED")


if __name__ == "__main__":
    main()

import sys
import cv2
from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as seg


BASE_DIR = CAMERA_DIR / "results" / "robustness"
OUTPUT_DIR = BASE_DIR / "false_positive_evaluation"

TEST_IMAGES = [
    "baseline",
    "gaussian_noise",
    "motion_blur",
    "shadow",
    "occlusion",
]

KERNEL_SIZE = 3


def load_image(name):
    image_path = BASE_DIR / f"{name}.png"
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    return image


def create_red_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    red_low = seg.create_mask(
        hsv,
        seg.RED_LOW_LOWER,
        seg.RED_LOW_UPPER
    )

    red_high = seg.create_mask(
        hsv,
        seg.RED_HIGH_LOWER,
        seg.RED_HIGH_UPPER
    )

    return cv2.bitwise_or(red_low, red_high)


def evaluate_detection(raw_mask):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (KERNEL_SIZE, KERNEL_SIZE)
    )

    opened = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    cleaned = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detections = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < seg.MIN_CONTOUR_AREA:
            continue

        x, y, width, height = cv2.boundingRect(contour)

        detections.append({
            "area": round(area, 2),
            "box": (x, y, width, height),
            "center": (
                round(x + width / 2, 2),
                round(y + height / 2, 2)
            )
        })

    return cleaned, detections


def save_visualization(image, detections, name):
    output = image.copy()

    for index, detection in enumerate(detections, start=1):
        x, y, width, height = detection["box"]

        cv2.rectangle(
            output,
            (x, y),
            (x + width, y + height),
            (0, 0, 255),
            3
        )

        cv2.putText(
            output,
            f"RED {index}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    output_path = OUTPUT_DIR / f"{name}_detections.png"

    if not cv2.imwrite(str(output_path), output):
        raise RuntimeError(f"Could not save {output_path}")


def main():
    print("===== AUTOMOU M5.4 FALSE-POSITIVE EVALUATION =====")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for name in TEST_IMAGES:
        print(f"\n===== {name.upper()} =====")

        image = load_image(name)
        raw_mask = create_red_mask(image)

        cleaned, detections = evaluate_detection(raw_mask)

        all_results[name] = detections

        print("Raw red pixels:", cv2.countNonZero(raw_mask))
        print("Cleaned red pixels:", cv2.countNonZero(cleaned))
        print("Valid detections:", len(detections))

        for index, detection in enumerate(detections, start=1):
            print(f"\nDetection {index}")
            print("Bounding box:", detection["box"])
            print("Center:", detection["center"])
            print("Contour area:", detection["area"])

        save_visualization(image, detections, name)

    print("\n===== FALSE-POSITIVE SUMMARY =====")

    for name, detections in all_results.items():
        if len(detections) == 0:
            status = "NO DETECTION"
        elif len(detections) == 1:
            status = "SINGLE REGION"
        else:
            status = "MULTIPLE REGIONS: INVESTIGATE"

        print(f"{name.upper()}: {len(detections)} | {status}")

    print("\n===== EVALUATION COMPLETE =====")
    print("Results directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

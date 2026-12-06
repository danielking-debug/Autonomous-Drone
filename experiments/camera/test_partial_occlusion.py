import sys
import cv2
import numpy as np
from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as seg


BASE_DIR = CAMERA_DIR / "results" / "robustness"
OUTPUT_DIR = BASE_DIR / "partial_occlusion"

INPUT_IMAGE = BASE_DIR / "baseline.png"

OCCLUSION_LEVELS = (0, 25, 50, 75)

KERNEL_SIZE = 3
OCCLUSION_COLOR = (0, 0, 0)


def load_image():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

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


def apply_occlusion(image, percentage):
    result = image.copy()

    if percentage == 0:
        return result

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    raw_mask = create_red_mask(image)

    contours, _ = cv2.findContours(
        raw_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid = [
        contour for contour in contours
        if cv2.contourArea(contour) >= seg.MIN_CONTOUR_AREA
    ]

    if not valid:
        raise RuntimeError("Could not locate red obstacle.")

    obstacle = max(valid, key=cv2.contourArea)

    x, y, width, height = cv2.boundingRect(obstacle)

    occlusion_width = int(width * percentage / 100)

    # Cover the left side of the obstacle.
    x2 = min(x + occlusion_width, image.shape[1])

    cv2.rectangle(
        result,
        (x, y),
        (x2, y + height),
        OCCLUSION_COLOR,
        thickness=-1
    )

    return result


def detect_red(image):
    raw_mask = create_red_mask(image)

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

    detections = [
        contour for contour in contours
        if cv2.contourArea(contour) >= seg.MIN_CONTOUR_AREA
    ]

    return cleaned, detections


def main():
    print("===== AUTOMOU M5.4 PARTIAL OCCLUSION TEST =====")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline = load_image()

    for percentage in OCCLUSION_LEVELS:
        print(f"\n===== OCCLUSION: {percentage}% =====")

        test_image = apply_occlusion(
            baseline,
            percentage
        )

        cleaned, detections = detect_red(test_image)

        output = test_image.copy()

        for index, contour in enumerate(detections, start=1):
            x, y, width, height = cv2.boundingRect(contour)

            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                3
            )

            cv2.putText(
                output,
                f"RED {index}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        output_path = OUTPUT_DIR / f"occlusion_{percentage}.png"

        cv2.imwrite(str(output_path), output)

        print("Remaining red pixels:", cv2.countNonZero(cleaned))
        print("Valid detections:", len(detections))

        for index, contour in enumerate(detections, start=1):
            x, y, width, height = cv2.boundingRect(contour)

            print(
                f"Detection {index}:",
                (x, y, width, height)
            )

        print("Saved:", output_path)

    print("\n===== OCCLUSION TEST COMPLETE =====")


if __name__ == "__main__":
    main()

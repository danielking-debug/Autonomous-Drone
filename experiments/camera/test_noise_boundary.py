import sys
import cv2
import numpy as np
from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as seg


BASE_DIR = CAMERA_DIR / "results" / "robustness"
OUTPUT_DIR = BASE_DIR / "noise_boundary"

INPUT_IMAGE = BASE_DIR / "baseline.png"

NOISE_LEVELS = range(21, 30)
RANDOM_SEED = 42

KERNEL_SIZE = 3


def load_image():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    return image


def apply_gaussian_noise(image, noise_std):
    rng = np.random.default_rng(RANDOM_SEED)

    noise = rng.normal(
        0,
        noise_std,
        image.shape
    )

    noisy = image.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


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
        contour
        for contour in contours
        if cv2.contourArea(contour) >= seg.MIN_CONTOUR_AREA
    ]

    return raw_mask, cleaned, detections


def main():
    print("===== AUTOMOU M5.4 NOISE BOUNDARY TEST =====")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_image()
    results = []

    for noise_std in NOISE_LEVELS:
        print(f"\n===== NOISE STD: {noise_std} =====")

        noisy_image = apply_gaussian_noise(
            baseline,
            noise_std
        )

        raw_mask, cleaned, detections = detect_red(
            noisy_image
        )

        output = noisy_image.copy()
        boxes = []

        for index, contour in enumerate(detections, start=1):
            x, y, width, height = cv2.boundingRect(contour)

            boxes.append((x, y, width, height))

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

        status = "PASS" if len(detections) == 1 else "FAIL"

        output_path = (
            OUTPUT_DIR / f"noise_std_{noise_std}.png"
        )

        if not cv2.imwrite(str(output_path), output):
            raise RuntimeError(f"Could not save {output_path}")

        raw_pixels = cv2.countNonZero(raw_mask)
        cleaned_pixels = cv2.countNonZero(cleaned)

        results.append((noise_std, len(detections), status))

        print("Raw red pixels:", raw_pixels)
        print("Cleaned red pixels:", cleaned_pixels)
        print("Valid detections:", len(detections))
        print("Bounding boxes:", boxes)
        print("Status:", status)
        print("Saved:", output_path)

    print("\n===== NOISE BOUNDARY SUMMARY =====")

    for noise_std, count, status in results:
        print(
            f"STD={noise_std:2d} | "
            f"Detections={count} | "
            f"Status={status}"
        )

    print("\n===== EXPERIMENT COMPLETE =====")


if __name__ == "__main__":
    main()

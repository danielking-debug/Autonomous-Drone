import sys
import cv2
import numpy as np
from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as seg


BASE_DIR = CAMERA_DIR / "results" / "robustness"
OUTPUT_DIR = BASE_DIR / "gaussian_blur"

INPUT_IMAGE = BASE_DIR / "baseline.png"

NOISE_LEVELS = (20, 24, 25, 26, 30)
BLUR_KERNELS = (0, 3, 5, 7)

RANDOM_SEED = 42
MORPH_KERNEL_SIZE = 3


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
        (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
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

    boxes = [
        cv2.boundingRect(contour)
        for contour in detections
    ]

    return raw_mask, cleaned, detections, boxes


def main():
    print("===== AUTOMOU M5.4 GAUSSIAN BLUR TEST =====")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_image()
    results = []

    for noise_std in NOISE_LEVELS:
        noisy_image = apply_gaussian_noise(
            baseline,
            noise_std
        )

        print(f"\n===== NOISE STD: {noise_std} =====")

        for blur_kernel in BLUR_KERNELS:

            if blur_kernel == 0:
                processed_image = noisy_image.copy()
                blur_name = "none"
            else:
                processed_image = cv2.GaussianBlur(
                    noisy_image,
                    (blur_kernel, blur_kernel),
                    0
                )
                blur_name = str(blur_kernel)

            raw_mask, cleaned, detections, boxes = detect_red(
                processed_image
            )

            output = processed_image.copy()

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

            count = len(detections)
            status = "PASS" if count == 1 else "FAIL"

            output_path = (
                OUTPUT_DIR /
                f"noise_{noise_std}_blur_{blur_name}.png"
            )

            if not cv2.imwrite(str(output_path), output):
                raise RuntimeError(f"Could not save {output_path}")

            result = {
                "noise": noise_std,
                "blur": blur_name,
                "raw": cv2.countNonZero(raw_mask),
                "cleaned": cv2.countNonZero(cleaned),
                "detections": count,
                "boxes": boxes,
                "status": status
            }

            results.append(result)

            print(f"\nGaussian blur: {blur_name}")
            print("Raw red pixels:", result["raw"])
            print("Cleaned red pixels:", result["cleaned"])
            print("Detections:", count)
            print("Bounding boxes:", boxes)
            print("Status:", status)
            print("Saved:", output_path)

    print("\n===== GAUSSIAN BLUR SUMMARY =====")

    print(
        f"{'NOISE':<10}"
        f"{'BLUR':<12}"
        f"{'DETECTIONS':<15}"
        f"{'STATUS'}"
    )

    for result in results:
        print(
            f"{result['noise']:<10}"
            f"{result['blur']:<12}"
            f"{result['detections']:<15}"
            f"{result['status']}"
        )

    print("\n===== EXPERIMENT COMPLETE =====")


if __name__ == "__main__":
    main()

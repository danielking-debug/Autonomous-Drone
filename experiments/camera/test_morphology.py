import sys
import cv2
from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as seg


BASE_DIR = CAMERA_DIR / "results" / "robustness"
OUTPUT_DIR = BASE_DIR / "morphology_comparison"

TEST_IMAGES = [
    "baseline",
    "gaussian_noise",
    "motion_blur",
    "shadow",
    "occlusion",
]

KERNEL_SIZES = (3, 5)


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


def evaluate_kernel(raw_mask, kernel_size):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_size, kernel_size)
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

    valid_contours = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= seg.MIN_CONTOUR_AREA
    ]

    boxes = []

    output = cv2.cvtColor(
        cleaned,
        cv2.COLOR_GRAY2BGR
    )

    for index, contour in enumerate(valid_contours, start=1):
        x, y, width, height = cv2.boundingRect(contour)

        boxes.append((x, y, width, height))

        cv2.rectangle(
            output,
            (x, y),
            (x + width, y + height),
            (0, 0, 255),
            2
        )

        cv2.putText(
            output,
            f"RED {index}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    return cleaned, valid_contours, boxes, output


def main():
    print("===== AUTOMOU M5.4 FULL MORPHOLOGY COMPARISON =====")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {}

    for name in TEST_IMAGES:
        print(f"\n===== SCENARIO: {name.upper()} =====")

        image = load_image(name)
        raw_mask = create_red_mask(image)

        print(
            "Raw red pixels:",
            cv2.countNonZero(raw_mask)
        )

        results[name] = {}

        for kernel_size in KERNEL_SIZES:
            cleaned, contours, boxes, output = evaluate_kernel(
                raw_mask,
                kernel_size
            )

            output_path = (
                OUTPUT_DIR /
                f"{name}_kernel_{kernel_size}.png"
            )

            if not cv2.imwrite(str(output_path), output):
                raise RuntimeError(
                    f"Could not save {output_path}"
                )

            results[name][kernel_size] = {
                "detections": len(contours),
                "boxes": boxes,
                "pixels": cv2.countNonZero(cleaned),
            }

            print(f"\nKernel: {kernel_size}x{kernel_size}")
            print("Remaining red pixels:", cv2.countNonZero(cleaned))
            print("Valid detections:", len(contours))
            print("Bounding boxes:", boxes)
            print("Saved:", output_path)

    print("\n===== FINAL COMPARISON =====")

    for name in TEST_IMAGES:
        print(f"\n{name.upper()}")

        for kernel_size in KERNEL_SIZES:
            result = results[name][kernel_size]

            print(
                f"{kernel_size}x{kernel_size}: "
                f"{result['detections']} detections"
            )

    print("\n===== EXPERIMENT COMPLETE =====")
    print("Results directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

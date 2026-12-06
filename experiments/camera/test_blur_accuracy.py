import sys
import cv2
import numpy as np
from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as seg


BASE_DIR = CAMERA_DIR / "results" / "robustness"
OUTPUT_DIR = BASE_DIR / "blur_accuracy"

INPUT_IMAGE = BASE_DIR / "baseline.png"

NOISE_LEVELS = (0, 20, 25, 30)
BLUR_KERNELS = (0, 3, 5, 7)

RANDOM_SEED = 42
MORPH_KERNEL_SIZE = 3


def load_image():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    return image


def apply_noise(image, noise_std):
    if noise_std == 0:
        return image.copy()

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

    return cleaned, detections


def calculate_iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)

    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = intersection_width * intersection_height

    area_a = aw * ah
    area_b = bw * bh

    union = area_a + area_b - intersection

    if union == 0:
        return 0.0

    return intersection / union


def calculate_centre_error(reference, detected):
    rx, ry, rw, rh = reference
    dx, dy, dw, dh = detected

    reference_centre = (
        rx + rw / 2,
        ry + rh / 2
    )

    detected_centre = (
        dx + dw / 2,
        dy + dh / 2
    )

    return float(np.hypot(
        reference_centre[0] - detected_centre[0],
        reference_centre[1] - detected_centre[1]
    ))


def main():
    print("===== AUTOMOU M5.4 BLUR ACCURACY TEST =====")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_image()

    _, reference_detections = detect_red(baseline)

    if len(reference_detections) != 1:
        raise RuntimeError(
            "Expected exactly one red obstacle in baseline image."
        )

    reference_box = cv2.boundingRect(
        reference_detections[0]
    )

    print("\nREFERENCE BOUNDING BOX:", reference_box)

    results = []

    for noise_std in NOISE_LEVELS:

        noisy_image = apply_noise(
            baseline,
            noise_std
        )

        print(f"\n===== NOISE STD: {noise_std} =====")

        for blur_kernel in BLUR_KERNELS:

            if blur_kernel == 0:
                processed = noisy_image.copy()
                blur_name = "none"
            else:
                processed = cv2.GaussianBlur(
                    noisy_image,
                    (blur_kernel, blur_kernel),
                    0
                )
                blur_name = str(blur_kernel)

            cleaned, detections = detect_red(processed)

            boxes = [
                cv2.boundingRect(contour)
                for contour in detections
            ]

            if len(boxes) == 1:
                detected_box = boxes[0]

                iou = calculate_iou(
                    reference_box,
                    detected_box
                )

                centre_error = calculate_centre_error(
                    reference_box,
                    detected_box
                )

                width_error = abs(
                    reference_box[2] - detected_box[2]
                )

                height_error = abs(
                    reference_box[3] - detected_box[3]
                )

            else:
                detected_box = None
                iou = None
                centre_error = None
                width_error = None
                height_error = None

            output = processed.copy()

            rx, ry, rw, rh = reference_box

            cv2.rectangle(
                output,
                (rx, ry),
                (rx + rw, ry + rh),
                (255, 0, 0),
                2
            )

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

            output_path = (
                OUTPUT_DIR /
                f"noise_{noise_std}_blur_{blur_name}.png"
            )

            if not cv2.imwrite(str(output_path), output):
                raise RuntimeError(
                    f"Could not save {output_path}"
                )

            result = {
                "noise": noise_std,
                "blur": blur_name,
                "count": len(boxes),
                "box": detected_box,
                "iou": iou,
                "centre_error": centre_error,
                "width_error": width_error,
                "height_error": height_error
            }

            results.append(result)

            print(f"\nBlur: {blur_name}")
            print("Detections:", len(boxes))
            print("Bounding box:", detected_box)
            print("IoU:", iou)
            print("Centre error (pixels):", centre_error)
            print("Width error (pixels):", width_error)
            print("Height error (pixels):", height_error)
            print("Saved:", output_path)

    print("\n===== BLUR ACCURACY SUMMARY =====")

    print(
        f"{'NOISE':<9}"
        f"{'BLUR':<9}"
        f"{'COUNT':<9}"
        f"{'IoU':<10}"
        f"{'CENTRE ERR':<13}"
        f"{'BOX'}"
    )

    for result in results:
        iou_text = (
            f"{result['iou']:.4f}"
            if result["iou"] is not None
            else "N/A"
        )

        centre_text = (
            f"{result['centre_error']:.2f}"
            if result["centre_error"] is not None
            else "N/A"
        )

        print(
            f"{result['noise']:<9}"
            f"{result['blur']:<9}"
            f"{result['count']:<9}"
            f"{iou_text:<10}"
            f"{centre_text:<13}"
            f"{result['box']}"
        )

    print("\n===== EXPERIMENT COMPLETE =====")


if __name__ == "__main__":
    main()

import sys
import cv2
import numpy as np

from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as segmentation


# ============================================================
# AUTOMOU M5.4: MULTI-COLOUR BLUR ACCURACY VALIDATION
# ============================================================

INPUT_IMAGE = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "baseline.png"
)

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "multicolour_blur_accuracy"
)

NOISE_LEVELS = (0, 20, 30)

BLUR_KERNELS = {
    "none": 0,
    "3x3": 3
}

RANDOM_SEED = 42

COLOURS = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0)
}


def add_gaussian_noise(image, std):
    """Add deterministic Gaussian noise to a BGR image."""

    if std == 0:
        return image.copy()

    rng = np.random.default_rng(RANDOM_SEED)

    noise = rng.normal(
        0,
        std,
        image.shape
    )

    noisy = image.astype(np.float32) + noise

    return np.clip(
        noisy,
        0,
        255
    ).astype(np.uint8)


def build_colour_masks(image):
    """Apply the existing production HSV thresholds."""

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    red_low = segmentation.create_mask(
        hsv,
        segmentation.RED_LOW_LOWER,
        segmentation.RED_LOW_UPPER
    )

    red_high = segmentation.create_mask(
        hsv,
        segmentation.RED_HIGH_LOWER,
        segmentation.RED_HIGH_UPPER
    )

    red_mask = cv2.bitwise_or(
        red_low,
        red_high
    )

    green_mask = segmentation.create_mask(
        hsv,
        segmentation.GREEN_LOWER,
        segmentation.GREEN_UPPER
    )

    blue_mask = segmentation.create_mask(
        hsv,
        segmentation.BLUE_LOWER,
        segmentation.BLUE_UPPER
    )

    return {
        "red": red_mask,
        "green": green_mask,
        "blue": blue_mask
    }


def detect_boxes(mask):
    """Apply production morphology and return grouped boxes."""

    cleaned = segmentation.clean_mask(mask)

    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        if cv2.contourArea(contour) >= (
            segmentation.MIN_CONTOUR_AREA
        ):
            boxes.append(
                cv2.boundingRect(contour)
            )

    return segmentation.group_boxes(boxes)


def calculate_iou(box_a, box_b):
    """Calculate Intersection over Union for two boxes."""

    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)

    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
        intersection_width * intersection_height
    )

    area_a = aw * ah
    area_b = bw * bh

    union = area_a + area_b - intersection

    if union == 0:
        return 0.0

    return intersection / union


def calculate_centre_error(reference, detected):
    """Calculate Euclidean displacement between box centres."""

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

    return float(
        np.linalg.norm(
            np.array(reference_centre)
            - np.array(detected_centre)
        )
    )


def evaluate_image(image, noise_std, kernel_size):
    """Evaluate red, green and blue detections."""

    image = add_gaussian_noise(
        image,
        noise_std
    )

    if kernel_size > 0:
        image = cv2.GaussianBlur(
            image,
            (kernel_size, kernel_size),
            0
        )

    raw_masks = build_colour_masks(image)

    results = {}

    for colour, mask in raw_masks.items():
        boxes = detect_boxes(mask)

        results[colour] = boxes

    return image, results


def save_visualization(image, detections, references, name):
    """Save reference and detected bounding boxes."""

    output = image.copy()

    for colour in COLOURS:

        reference = references[colour]

        if reference is not None:
            x, y, width, height = reference

            # Reference box: white.
            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                (255, 255, 255),
                2
            )

        for index, box in enumerate(
            detections[colour],
            start=1
        ):
            x, y, width, height = box

            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                COLOURS[colour],
                3
            )

            cv2.putText(
                output,
                f"{colour.upper()} {index}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                COLOURS[colour],
                2
            )

    output_path = OUTPUT_DIR / f"{name}.png"

    if not cv2.imwrite(str(output_path), output):
        raise RuntimeError(
            f"Could not save {output_path}"
        )


def main():
    print(
        "===== AUTOMOU M5.4 MULTI-COLOUR BLUR ACCURACY ====="
    )

    if not INPUT_IMAGE.exists():
        raise FileNotFoundError(INPUT_IMAGE)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    base_image = cv2.imread(
        str(INPUT_IMAGE)
    )

    if base_image is None:
        raise RuntimeError(
            "Could not load baseline image."
        )

    # Establish reference bounding boxes using the original image.
    _, reference_detections = evaluate_image(
        base_image,
        noise_std=0,
        kernel_size=0
    )

    references = {}

    print("\n===== REFERENCE BOUNDING BOXES =====")

    for colour, boxes in reference_detections.items():

        if len(boxes) == 1:
            references[colour] = boxes[0]
        else:
            references[colour] = None

        print(
            f"{colour.upper()}: {references[colour]}"
        )

    all_results = {}

    for noise_std in NOISE_LEVELS:

        for blur_name, kernel_size in BLUR_KERNELS.items():

            condition = (
                f"noise_{noise_std}_blur_{blur_name}"
            )

            print(f"\n===== {condition.upper()} =====")

            image, detections = evaluate_image(
                base_image,
                noise_std,
                kernel_size
            )

            all_results[condition] = detections

            for colour, boxes in detections.items():

                print(
                    f"{colour.upper()}: "
                    f"count={len(boxes)}, "
                    f"boxes={boxes}"
                )

                reference = references[colour]

                if reference is None:
                    continue

                if len(boxes) == 1:

                    detected = boxes[0]

                    iou = calculate_iou(
                        reference,
                        detected
                    )

                    centre_error = calculate_centre_error(
                        reference,
                        detected
                    )

                    rx, ry, rw, rh = reference
                    dx, dy, dw, dh = detected

                    print(
                        f"  IoU={iou:.4f}, "
                        f"centre_error={centre_error:.2f}px, "
                        f"width_error={dw - rw:+d}px, "
                        f"height_error={dh - rh:+d}px"
                    )

                elif len(boxes) == 0:
                    print("  NO DETECTION")

                else:
                    print(
                        "  MULTIPLE DETECTIONS: "
                        "single-box accuracy unavailable"
                    )

            save_visualization(
                image,
                detections,
                references,
                condition
            )

    # Final accuracy summary.
    print("\n===== MULTI-COLOUR ACCURACY SUMMARY =====")

    print(
        "NOISE    BLUR     COLOUR    COUNT    "
        "IoU       CENTRE ERR   BOX"
    )

    for noise_std in NOISE_LEVELS:

        for blur_name in BLUR_KERNELS:

            condition = (
                f"noise_{noise_std}_blur_{blur_name}"
            )

            detections = all_results[condition]

            for colour in ("red", "green", "blue"):

                boxes = detections[colour]
                reference = references[colour]

                if reference is not None and len(boxes) == 1:

                    detected = boxes[0]

                    iou = calculate_iou(
                        reference,
                        detected
                    )

                    centre_error = calculate_centre_error(
                        reference,
                        detected
                    )

                    iou_text = f"{iou:.4f}"
                    centre_text = f"{centre_error:.2f}"

                    box_text = str(detected)

                else:
                    iou_text = "N/A"
                    centre_text = "N/A"
                    box_text = str(boxes) if boxes else "None"

                print(
                    f"{noise_std:<8} "
                    f"{blur_name:<8} "
                    f"{colour.upper():<9} "
                    f"{len(boxes):<8} "
                    f"{iou_text:<9} "
                    f"{centre_text:<12} "
                    f"{box_text}"
                )

    print("\n===== EXPERIMENT COMPLETE =====")
    print("Evidence directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

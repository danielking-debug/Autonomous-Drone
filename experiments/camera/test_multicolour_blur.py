import sys
import cv2
import numpy as np

from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

import color_segmentation as segmentation


# ============================================================
# AUTOMOU M5.4: MULTI-COLOUR GAUSSIAN BLUR VALIDATION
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
    / "multicolour_blur"
)

NOISE_LEVELS = (0, 20, 30)
BLUR_KERNELS = {
    "none": 0,
    "3x3": 3
}

RANDOM_SEED = 42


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


def count_regions(mask):
    """Count valid contours and grouped obstacle regions."""

    contours, _ = cv2.findContours(
        mask,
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

    grouped = segmentation.group_boxes(boxes)

    return len(boxes), len(grouped), grouped


def evaluate_condition(base_image, noise_std, blur_name, kernel_size):
    """Evaluate all obstacle colours under one condition."""

    image = add_gaussian_noise(
        base_image,
        noise_std
    )

    if kernel_size > 0:
        image = cv2.GaussianBlur(
            image,
            (kernel_size, kernel_size),
            0
        )

    raw_masks = build_colour_masks(image)

    cleaned_masks = {
        colour: segmentation.clean_mask(mask)
        for colour, mask in raw_masks.items()
    }

    results = {}

    for colour, mask in cleaned_masks.items():
        contours, regions, boxes = count_regions(mask)

        results[colour] = {
            "contours": contours,
            "regions": regions,
            "boxes": boxes
        }

    return image, cleaned_masks, results


def save_visualization(image, masks, name):
    """Save detected obstacle regions."""

    output = image.copy()

    colours = {
        "red": (0, 0, 255),
        "green": (0, 255, 0),
        "blue": (255, 0, 0)
    }

    for colour, mask in masks.items():
        _, _, boxes = count_regions(mask)

        for index, box in enumerate(boxes, start=1):
            x, y, width, height = box

            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                colours[colour],
                3
            )

            cv2.putText(
                output,
                f"{colour.upper()} {index}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colours[colour],
                2
            )

    output_path = OUTPUT_DIR / f"{name}.png"

    if not cv2.imwrite(str(output_path), output):
        raise RuntimeError(
            f"Could not save {output_path}"
        )


def main():
    print(
        "===== AUTOMOU M5.4 MULTI-COLOUR BLUR VALIDATION ====="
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

    all_results = {}

    for noise_std in NOISE_LEVELS:

        for blur_name, kernel_size in BLUR_KERNELS.items():

            condition = f"noise_{noise_std}_blur_{blur_name}"

            print(f"\n===== {condition.upper()} =====")

            image, masks, results = evaluate_condition(
                base_image,
                noise_std,
                blur_name,
                kernel_size
            )

            all_results[condition] = results

            for colour, values in results.items():
                print(
                    f"{colour.upper()}: "
                    f"contours={values['contours']}, "
                    f"regions={values['regions']}, "
                    f"boxes={values['boxes']}"
                )

            save_visualization(
                image,
                masks,
                condition
            )

    print("\n===== BLUR COMPARISON =====")

    for noise_std in NOISE_LEVELS:

        no_blur = all_results[
            f"noise_{noise_std}_blur_none"
        ]

        blurred = all_results[
            f"noise_{noise_std}_blur_3x3"
        ]

        print(f"\nNOISE STD {noise_std}")

        for colour in ("red", "green", "blue"):

            original_count = no_blur[colour]["regions"]
            blurred_count = blurred[colour]["regions"]

            if original_count == blurred_count:
                status = "SAME REGION COUNT"
            elif blurred_count > original_count:
                status = "MORE REGIONS AFTER BLUR"
            else:
                status = "FEWER REGIONS AFTER BLUR"

            print(
                f"{colour.upper()}: "
                f"no_blur={original_count}, "
                f"blur={blurred_count}, "
                f"status={status}"
            )

    print("\n===== EXPERIMENT COMPLETE =====")
    print("Evidence directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

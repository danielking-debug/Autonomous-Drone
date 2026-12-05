import csv
import cv2
import numpy as np

from pathlib import Path


CAMERA_DIR = Path(__file__).resolve().parent

BASE_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "wavelet_gazebo_validation"
)

INPUT_IMAGE = BASE_DIR / "gazebo_baseline.png"
OUTPUT_CSV = BASE_DIR / "roi_contamination_corrected.csv"

BACKGROUND_ROI = (0, 650, 300, 250)
CYLINDER_ROI = (22, 368, 151, 160)

CONTAMINATION_LEVELS = [0, 5, 10, 20]
NOISE_LEVELS = [0, 10, 20]
SEEDS = range(10)


def extract_region(image, region):
    x, y, width, height = region
    return image[y:y + height, x:x + width]


def calculate_diagonal(gray):

    height = gray.shape[0] - gray.shape[0] % 2
    width = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:height, :width].astype(np.float32)

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    return (a - b - c + d) / 2.0


def estimate_noise(coefficients):

    coefficients = coefficients.astype(np.float64)

    median = np.median(coefficients)
    mad = np.median(np.abs(coefficients - median))

    q25, q75 = np.percentile(coefficients, [25, 75])

    return {
        "mad_sigma": mad / 0.67448975,
        "std": np.std(coefficients),
        "rms": np.sqrt(np.mean(coefficients ** 2)),
        "iqr_sigma": (q75 - q25) / 1.349,
    }


def create_contaminated_background(background, cylinder, mask, target_percent):

    result = background.copy()

    if target_percent == 0:
        return result, 0.0

    target_pixels = int(
        result.size * target_percent / 100
    )

    original_pixels = np.count_nonzero(mask)

    scale = np.sqrt(target_pixels / original_pixels)

    target_width = max(1, round(cylinder.shape[1] * scale))
    target_height = max(1, round(cylinder.shape[0] * scale))

    resized_cylinder = cv2.resize(
        cylinder,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA
    )

    resized_mask = cv2.resize(
        mask,
        (target_width, target_height),
        interpolation=cv2.INTER_NEAREST
    )

    x = (result.shape[1] - target_width) // 2
    y = (result.shape[0] - target_height) // 2

    if x < 0 or y < 0:
        raise ValueError("Scaled object does not fit inside background ROI")

    region = result[
        y:y + target_height,
        x:x + target_width
    ]

    object_pixels = resized_mask > 0
    region[object_pixels] = resized_cylinder[object_pixels]

    actual_fraction = (
        np.count_nonzero(object_pixels) / result.size
    ) * 100

    return result, actual_fraction


def main():

    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    background = cv2.cvtColor(
        extract_region(image, BACKGROUND_ROI),
        cv2.COLOR_BGR2GRAY
    )

    cylinder_bgr = extract_region(image, CYLINDER_ROI)

    hsv = cv2.cvtColor(
        cylinder_bgr,
        cv2.COLOR_BGR2HSV
    )

    cylinder_mask = cv2.inRange(
        hsv,
        np.array([105, 40, 40]),
        np.array([135, 255, 255])
    )

    cylinder_gray = cv2.cvtColor(
        cylinder_bgr,
        cv2.COLOR_BGR2GRAY
    )

    if np.count_nonzero(cylinder_mask) == 0:
        raise RuntimeError("Blue cylinder mask is empty")

    results = []

    for contamination in CONTAMINATION_LEVELS:

        contaminated, actual_fraction = create_contaminated_background(
            background,
            cylinder_gray,
            cylinder_mask,
            contamination
        )

        for noise_level in NOISE_LEVELS:

            for seed in SEEDS:

                rng = np.random.default_rng(seed)

                noise = rng.normal(
                    0,
                    noise_level,
                    contaminated.shape
                )

                noisy = np.clip(
                    contaminated.astype(np.float32) + noise,
                    0,
                    255
                ).astype(np.uint8)

                actual_noise = (
                    noisy.astype(np.float32)
                    - contaminated.astype(np.float32)
                )

                coefficients = calculate_diagonal(noisy)

                estimates = estimate_noise(coefficients)

                results.append({
                    "target_contamination_percent": contamination,
                    "actual_object_occupancy_percent": actual_fraction,
                    "noise_level": noise_level,
                    "seed": seed,
                    "actual_pixel_sigma": float(np.std(actual_noise)),
                    **estimates,
                })

    with open(OUTPUT_CSV, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("=" * 75)
    print("M5.4.7.12 CORRECTED ROI CONTAMINATION")
    print("=" * 75)

    print("Target contamination:", CONTAMINATION_LEVELS)
    print("Noise levels:", NOISE_LEVELS)
    print("Seeds per condition:", len(SEEDS))
    print("Total measurements:", len(results))
    print("Output:", OUTPUT_CSV)
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()

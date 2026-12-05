import csv
import cv2
import numpy as np

from pathlib import Path


CAMERA_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = CAMERA_DIR / "obstacle_scene.png"

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "wavelet_spatial_regions"
)

CSV_PATH = OUTPUT_DIR / "spatial_region_results.csv"

REGIONS = {
    "BLUE_CYLINDER": (22, 368, 151, 160),
    "BACKGROUND_TEXTURED": (0, 650, 300, 250),
    "BACKGROUND_UNIFORM": (0, 0, 300, 300),
    "FULL_FRAME": (0, 0, 1280, 960),
}

SEEDS = range(10)

CONDITIONS = [
    ("BASELINE", 0, None),
    ("NOISE_10", 10, None),
    ("NOISE_20", 20, None),
    ("NOISE_30", 30, None),
    ("BLUR_7", 0, 7),
    ("BLUR_15", 0, 15),
    ("NOISE_20_BLUR_7", 20, 7),
    ("NOISE_30_BLUR_15", 30, 15),
]


def load_image():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    return image


def apply_noise(image, level, seed):
    rng = np.random.default_rng(seed)

    noise = rng.normal(
        0,
        level,
        image.shape
    )

    result = image.astype(np.float32) + noise

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)


def apply_blur(image, kernel_size):
    if kernel_size is None:
        return image.copy()

    kernel = np.zeros(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    kernel[kernel_size // 2, :] = 1.0 / kernel_size

    return cv2.filter2D(
        image,
        -1,
        kernel
    )


def estimate_sigma(coefficients):
    median = np.median(coefficients)

    mad = np.median(
        np.abs(coefficients - median)
    )

    return float(mad / 0.67448975)


def calculate_directional_estimates(image, region):
    x, y, width, height = region

    roi = image[
        y:y + height,
        x:x + width
    ]

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    height = gray.shape[0] - gray.shape[0] % 2
    width = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:height, :width]

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    horizontal = (a - b + c - d) / 2.0
    vertical = (a + b - c - d) / 2.0
    diagonal = (a - b - c + d) / 2.0

    return {
        "horizontal_sigma": estimate_sigma(horizontal),
        "vertical_sigma": estimate_sigma(vertical),
        "diagonal_sigma": estimate_sigma(diagonal),
        "gray_mean": float(np.mean(gray)),
        "gray_std": float(np.std(gray)),
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_image()

    rows = []

    print("=" * 75)
    print("M5.4.7.6 WAVELET SPATIAL-REGION VALIDATION")
    print("=" * 75)

    print("\n===== REGION CONFIGURATION =====")

    for name, region in REGIONS.items():
        print(f"{name}: {region}")

    for condition, noise_level, blur_kernel in CONDITIONS:

        for seed in SEEDS:

            image = baseline.copy()

            if noise_level:
                image = apply_noise(
                    image,
                    noise_level,
                    seed
                )

            if blur_kernel:
                image = apply_blur(
                    image,
                    blur_kernel
                )

            for region_name, region in REGIONS.items():

                metrics = calculate_directional_estimates(
                    image,
                    region
                )

                rows.append({
                    "condition": condition,
                    "seed": seed,
                    "region": region_name,
                    **metrics
                })

    with CSV_PATH.open(
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    metric_names = [
        "horizontal_sigma",
        "vertical_sigma",
        "diagonal_sigma",
    ]

    print("\n===== AGGREGATED RESULTS =====")

    for condition, _, _ in CONDITIONS:

        print(f"\n{condition}")

        for region_name in REGIONS:

            selected = [
                row for row in rows
                if (
                    row["condition"] == condition
                    and row["region"] == region_name
                )
            ]

            print(f"\n  {region_name}")

            for metric in metric_names:

                values = np.array([
                    row[metric]
                    for row in selected
                ])

                print(
                    f"    {metric:<22}"
                    f"mean={np.mean(values):>9.3f}  "
                    f"std={np.std(values):>8.3f}"
                )

    print("\n===== COMPLETE =====")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Regions: {len(REGIONS)}")
    print(f"Seeds per condition: {len(SEEDS)}")
    print(f"Measurements: {len(rows)}")
    print(f"CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()

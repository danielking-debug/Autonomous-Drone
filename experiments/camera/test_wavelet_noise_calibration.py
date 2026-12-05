import csv
import cv2
import numpy as np

from pathlib import Path


CAMERA_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "wavelet_noise_calibration"
)

CSV_PATH = OUTPUT_DIR / "noise_calibration_results.csv"

IMAGE_SIZE = 256

NOISE_LEVELS = [0, 5, 10, 20, 30]

SEEDS = range(10)

MAD_SCALE = 0.67448975


def create_uniform_image():
    return np.full(
        (IMAGE_SIZE, IMAGE_SIZE),
        128,
        dtype=np.uint8
    )


def create_textured_image():
    image = np.full(
        (IMAGE_SIZE, IMAGE_SIZE),
        128,
        dtype=np.float32
    )

    for y in range(IMAGE_SIZE):
        image[y, :] += y * 0.15

    image[50:100, 50:100] = 180
    image[150:220, 120:200] = 70

    image = np.clip(
        image,
        0,
        255
    )

    return image.astype(np.uint8)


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


def calculate_coefficients(gray):
    gray = gray.astype(np.float32)

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    horizontal = (a - b + c - d) / 2.0
    vertical = (a + b - c - d) / 2.0
    diagonal = (a - b - c + d) / 2.0

    return {
        "DIAGONAL": diagonal.ravel(),
        "COMBINED": np.concatenate([
            horizontal.ravel(),
            vertical.ravel(),
            diagonal.ravel(),
        ]),
    }


def calculate_estimators(coefficients):
    median = np.median(coefficients)

    mad = np.median(
        np.abs(coefficients - median)
    )

    q25, q75 = np.percentile(
        coefficients,
        [25, 75]
    )

    return {
        "mad_sigma": float(mad / MAD_SCALE),
        "std": float(np.std(coefficients)),
        "rms": float(np.sqrt(np.mean(coefficients ** 2))),
        "iqr_sigma": float((q75 - q25) / 1.349),
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    image_types = {
        "UNIFORM": create_uniform_image(),
        "TEXTURED": create_textured_image(),
    }

    print("=" * 75)
    print("M5.4.7.8 WAVELET NOISE CALIBRATION")
    print("=" * 75)

    for image_type, base_image in image_types.items():

        for noise_level in NOISE_LEVELS:

            for seed in SEEDS:

                noisy_image = apply_noise(
                    base_image,
                    noise_level,
                    seed
                )

                coefficients = calculate_coefficients(
                    noisy_image
                )

                for configuration, values in coefficients.items():

                    estimators = calculate_estimators(values)

                    rows.append({
                        "image_type": image_type,
                        "noise_level": noise_level,
                        "seed": seed,
                        "configuration": configuration,
                        "actual_noise_sigma": noise_level,
                        "measured_pixel_std": float(
                            np.std(
                                noisy_image.astype(np.float32)
                                - base_image.astype(np.float32)
                            )
                        ),
                        **estimators,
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
        "mad_sigma",
        "std",
        "rms",
        "iqr_sigma",
    ]

    print("\n===== AGGREGATED RESULTS =====")

    for image_type in image_types:

        print(f"\n{image_type}")

        for configuration in ["DIAGONAL", "COMBINED"]:

            print(f"\n  {configuration}")

            for noise_level in NOISE_LEVELS:

                selected = [
                    row for row in rows
                    if (
                        row["image_type"] == image_type
                        and row["configuration"] == configuration
                        and row["noise_level"] == noise_level
                    )
                ]

                print(f"\n    Noise sigma: {noise_level}")

                for metric in metric_names:

                    values = np.array([
                        row[metric]
                        for row in selected
                    ])

                    print(
                        f"      {metric:<18}"
                        f"mean={np.mean(values):>9.3f}  "
                        f"std={np.std(values):>8.3f}"
                    )

    print("\n===== COMPLETE =====")
    print(f"Image types: {len(image_types)}")
    print(f"Noise levels: {len(NOISE_LEVELS)}")
    print(f"Seeds per level: {len(SEEDS)}")
    print(f"Measurements: {len(rows)}")
    print(f"CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()

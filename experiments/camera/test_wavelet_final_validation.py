import csv
import cv2
import numpy as np

from pathlib import Path


CAMERA_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "wavelet_final_validation"
)

CSV_PATH = OUTPUT_DIR / "wavelet_final_results.csv"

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


def create_horizontal_gradient():
    row = np.linspace(
        50,
        200,
        IMAGE_SIZE,
        dtype=np.float32
    )

    image = np.tile(
        row,
        (IMAGE_SIZE, 1)
    )

    return image.astype(np.uint8)


def create_vertical_gradient():
    column = np.linspace(
        50,
        200,
        IMAGE_SIZE,
        dtype=np.float32
    )

    image = np.tile(
        column[:, None],
        (1, IMAGE_SIZE)
    )

    return image.astype(np.uint8)


def create_misaligned_edges():
    image = create_uniform_image()

    image[37:113, 43:119] = 190
    image[145:213, 127:219] = 65

    image[91:176, 181:196] = 220

    return image


def create_diagonal_edges():
    image = create_uniform_image()

    points = np.array([
        [19, 35],
        [180, 19],
        [230, 140],
        [69, 190],
    ], dtype=np.int32)

    cv2.fillPoly(
        image,
        [points],
        190
    )

    cv2.line(
        image,
        (13, 220),
        (235, 75),
        55,
        thickness=7
    )

    return image


def create_checkerboard():
    image = np.full(
        (IMAGE_SIZE, IMAGE_SIZE),
        128,
        dtype=np.uint8
    )

    block_size = 13

    for y in range(0, IMAGE_SIZE, block_size):
        for x in range(0, IMAGE_SIZE, block_size):

            if ((x // block_size) + (y // block_size)) % 2 == 0:

                image[
                    y:min(y + block_size, IMAGE_SIZE),
                    x:min(x + block_size, IMAGE_SIZE)
                ] = 190

            else:

                image[
                    y:min(y + block_size, IMAGE_SIZE),
                    x:min(x + block_size, IMAGE_SIZE)
                ] = 65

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

    image_types = {
        "UNIFORM": create_uniform_image(),
        "HORIZONTAL_GRADIENT": create_horizontal_gradient(),
        "VERTICAL_GRADIENT": create_vertical_gradient(),
        "MISALIGNED_EDGES": create_misaligned_edges(),
        "DIAGONAL_EDGES": create_diagonal_edges(),
        "CHECKERBOARD": create_checkerboard(),
    }

    rows = []

    print("=" * 75)
    print("M5.4.7.9 FINAL WAVELET NOISE VALIDATION")
    print("=" * 75)

    for image_type, base_image in image_types.items():

        print(f"\nProcessing: {image_type}")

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

                measured_noise = float(
                    np.std(
                        noisy_image.astype(np.float32)
                        - base_image.astype(np.float32)
                    )
                )

                for configuration, values in coefficients.items():

                    estimators = calculate_estimators(values)

                    rows.append({
                        "image_type": image_type,
                        "noise_level": noise_level,
                        "seed": seed,
                        "configuration": configuration,
                        "measured_pixel_std": measured_noise,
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

    print("\n===== AGGREGATED RESULTS =====")

    metrics = [
        "mad_sigma",
        "std",
        "rms",
        "iqr_sigma",
    ]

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

                print(
                    f"\n    Noise {noise_level:>2} | "
                    f"Actual pixel sigma: "
                    f"{np.mean([r['measured_pixel_std'] for r in selected]):.3f}"
                )

                for metric in metrics:

                    values = np.array([
                        row[metric]
                        for row in selected
                    ])

                    print(
                        f"      {metric:<15}"
                        f"mean={np.mean(values):>9.3f}  "
                        f"std={np.std(values):>8.3f}"
                    )

    expected = (
        len(image_types)
        * len(NOISE_LEVELS)
        * len(SEEDS)
        * 2
    )

    print("\n===== COMPLETE =====")
    print(f"Image types: {len(image_types)}")
    print(f"Noise levels: {len(NOISE_LEVELS)}")
    print(f"Seeds per level: {len(SEEDS)}")
    print(f"Measurements: {len(rows)}")
    print(f"Expected measurements: {expected}")
    print(f"CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()

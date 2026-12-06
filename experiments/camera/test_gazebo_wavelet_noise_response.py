import csv
import cv2
import numpy as np

from pathlib import Path


CAMERA_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "wavelet_gazebo_validation"
    / "gazebo_baseline.png"
)

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "wavelet_gazebo_noise_response"
)

RAW_CSV = OUTPUT_DIR / "noise_response_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "noise_response_summary.csv"

NOISE_LEVELS = [0, 5, 10, 20, 30]

RANDOM_SEEDS = range(10)

REGIONS = {
    "BLUE_CYLINDER": (22, 368, 151, 160),
    "BACKGROUND_TEXTURED": (0, 650, 300, 250),
    "BACKGROUND_UNIFORM": (0, 0, 300, 300),
    "FULL_FRAME": (0, 0, 1280, 960),
}


def load_image():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {INPUT_IMAGE}"
        )

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


def add_gaussian_noise(image, noise_level, seed):
    if noise_level == 0:
        return image.copy()

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=noise_level,
        size=image.shape
    )

    noisy = image.astype(np.float32) + noise

    noisy = np.clip(
        np.rint(noisy),
        0,
        255
    ).astype(np.uint8)

    return noisy


def calculate_diagonal_coefficients(gray):
    gray = gray.astype(np.float32)

    height = gray.shape[0] - gray.shape[0] % 2
    width = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:height, :width]

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    coefficients = (a - b - c + d) / 2.0

    return coefficients.ravel()


def calculate_metrics(coefficients):
    median = np.median(coefficients)

    absolute_deviations = np.abs(
        coefficients - median
    )

    mad = np.median(absolute_deviations)

    q25, q75 = np.percentile(
        coefficients,
        [25, 75]
    )

    iqr = q75 - q25

    return {
        "coefficient_count": int(coefficients.size),

        "nonzero_percentage": float(
            np.mean(coefficients != 0) * 100
        ),

        "unique_values": int(
            np.unique(coefficients).size
        ),

        "median": float(median),

        "mad": float(mad),

        "mad_sigma": float(
            mad / 0.67448975
        ),

        "q25": float(q25),

        "q75": float(q75),

        "iqr": float(iqr),

        "iqr_sigma": float(
            iqr / 1.349
        ),

        "std": float(
            np.std(coefficients)
        ),

        "rms": float(
            np.sqrt(np.mean(coefficients ** 2))
        ),
    }


def extract_region(image, region):
    x, y, width, height = region

    roi = image[
        y:y + height,
        x:x + width
    ]

    if roi.size == 0:
        raise ValueError(
            f"Invalid region: {region}"
        )

    return roi


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_image()

    print("=" * 80)
    print("M5.4.7.10.4 GAZEBO WAVELET NOISE RESPONSE")
    print("=" * 80)

    print("\nInput:", INPUT_IMAGE)
    print("Image dimensions:", baseline.shape)

    rows = []

    total_experiments = (
        len(NOISE_LEVELS)
        * len(RANDOM_SEEDS)
        * len(REGIONS)
    )

    experiment_number = 0

    for noise_level in NOISE_LEVELS:

        for seed in RANDOM_SEEDS:

            noisy_image = add_gaussian_noise(
                baseline,
                noise_level,
                seed
            )

            for region_name, region in REGIONS.items():

                experiment_number += 1

                original_roi = extract_region(
                    baseline,
                    region
                )

                noisy_roi = extract_region(
                    noisy_image,
                    region
                )

                pixel_difference = (
                    noisy_roi.astype(np.float32)
                    - original_roi.astype(np.float32)
                )

                actual_noise_sigma = float(
                    np.std(pixel_difference)
                )

                coefficients = calculate_diagonal_coefficients(
                    noisy_roi
                )

                metrics = calculate_metrics(
                    coefficients
                )

                row = {
                    "noise_level": noise_level,
                    "seed": seed,
                    "region": region_name,
                    "actual_pixel_noise_sigma": actual_noise_sigma,
                    **metrics,
                }

                rows.append(row)

                print(
                    f"[{experiment_number:03d}/{total_experiments}] "
                    f"Noise={noise_level:2d} "
                    f"Seed={seed:2d} "
                    f"Region={region_name:<20} "
                    f"Nonzero={metrics['nonzero_percentage']:7.3f}% "
                    f"STD={metrics['std']:8.3f} "
                    f"MAD={metrics['mad_sigma']:7.3f} "
                    f"IQR={metrics['iqr_sigma']:7.3f}"
                )

    fieldnames = list(rows[0].keys())

    with RAW_CSV.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []

    group_keys = [
        (noise, region)
        for noise in NOISE_LEVELS
        for region in REGIONS
    ]

    summary_metrics = [
        "actual_pixel_noise_sigma",
        "nonzero_percentage",
        "mad_sigma",
        "iqr_sigma",
        "std",
        "rms",
    ]

    for noise_level, region_name in group_keys:

        matching_rows = [
            row
            for row in rows
            if (
                row["noise_level"] == noise_level
                and row["region"] == region_name
            )
        ]

        summary = {
            "noise_level": noise_level,
            "region": region_name,
            "measurements": len(matching_rows),
        }

        for metric in summary_metrics:

            values = np.array([
                row[metric]
                for row in matching_rows
            ])

            summary[f"{metric}_mean"] = float(
                np.mean(values)
            )

            summary[f"{metric}_std"] = float(
                np.std(values)
            )

        summary_rows.append(summary)

    with SUMMARY_CSV.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)

    print("Total measurements:", len(rows))
    print("Noise levels:", NOISE_LEVELS)
    print("Random seeds:", len(RANDOM_SEEDS))
    print("Regions:", len(REGIONS))

    print("\nRaw results:")
    print(RAW_CSV)

    print("\nAggregated results:")
    print(SUMMARY_CSV)


if __name__ == "__main__":
    main()

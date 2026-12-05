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
    / "wavelet_gazebo_validation"
)

OUTPUT_CSV = OUTPUT_DIR / "noise_separation_results.csv"

NOISE_LEVELS = [0, 5, 10, 20, 30]
SEEDS = range(10)

REGIONS = {
    "BLUE_CYLINDER": (22, 368, 151, 160),
    "BACKGROUND_TEXTURED": (0, 650, 300, 250),
    "BACKGROUND_UNIFORM": (0, 0, 300, 300),
    "FULL_FRAME": (0, 0, 1280, 960),
}


def calculate_haar_bands(gray):

    height = gray.shape[0] - gray.shape[0] % 2
    width = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:height, :width].astype(np.float32)

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    horizontal = (a - b + c - d) / 2.0
    vertical = (a + b - c - d) / 2.0
    diagonal = (a - b - c + d) / 2.0

    return {
        "HORIZONTAL": horizontal,
        "VERTICAL": vertical,
        "DIAGONAL": diagonal,
        "COMBINED": np.concatenate([
            horizontal.ravel(),
            vertical.ravel(),
            diagonal.ravel(),
        ]),
    }


def estimate_noise(coefficients):

    coefficients = coefficients.astype(np.float64)

    median = np.median(coefficients)
    mad = np.median(np.abs(coefficients - median))

    q25, q75 = np.percentile(
        coefficients,
        [25, 75]
    )

    return {
        "mad_sigma": mad / 0.67448975,
        "std": np.std(coefficients),
        "rms": np.sqrt(np.mean(coefficients ** 2)),
        "iqr_sigma": (q75 - q25) / 1.349,
    }


def extract_region(image, region):

    x, y, width, height = region

    return image[
        y:y + height,
        x:x + width
    ]


def main():

    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    baseline = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for region_name, region in REGIONS.items():

        baseline_roi = extract_region(
            baseline,
            region
        )

        for noise_level in NOISE_LEVELS:

            for seed in SEEDS:

                rng = np.random.default_rng(seed)

                noise = rng.normal(
                    0,
                    noise_level,
                    baseline_roi.shape
                )

                noisy_float = (
                    baseline_roi.astype(np.float32)
                    + noise
                )

                noisy_roi = np.clip(
                    noisy_float,
                    0,
                    255
                ).astype(np.uint8)

                actual_noise = (
                    noisy_roi.astype(np.float32)
                    - baseline_roi.astype(np.float32)
                )

                actual_sigma = float(
                    np.std(actual_noise)
                )

                bands = calculate_haar_bands(
                    noisy_roi
                )

                for band_name, coefficients in bands.items():

                    estimates = estimate_noise(
                        coefficients
                    )

                    results.append({
                        "region": region_name,
                        "noise_level": noise_level,
                        "seed": seed,
                        "band": band_name,
                        "actual_pixel_sigma": actual_sigma,
                        **estimates,
                    })

    fieldnames = list(results[0].keys())

    with open(
        OUTPUT_CSV,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("=" * 75)
    print("M5.4.7.11 GAZEBO NOISE SEPARATION")
    print("=" * 75)

    print("Regions:", len(REGIONS))
    print("Noise levels:", NOISE_LEVELS)
    print("Seeds per level:", len(SEEDS))
    print("Wavelet bands:", 4)
    print("Total measurements:", len(results))
    print()
    print("Output:", OUTPUT_CSV)
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()

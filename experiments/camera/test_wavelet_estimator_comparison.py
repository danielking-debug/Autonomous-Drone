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
    / "wavelet_estimator_comparison"
)

CSV_PATH = OUTPUT_DIR / "estimator_comparison.csv"

ROI = (22, 368, 151, 160)

SEEDS = range(10)

MAD_SCALE = 0.67448975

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

    return np.clip(result, 0, 255).astype(np.uint8)


def apply_blur(image, kernel_size):
    if kernel_size is None:
        return image.copy()

    kernel = np.zeros(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    kernel[kernel_size // 2, :] = 1.0 / kernel_size

    return cv2.filter2D(image, -1, kernel)


def calculate_coefficients(gray):
    gray = gray.astype(np.float32)

    height, width = gray.shape

    height -= height % 2
    width -= width % 2

    gray = gray[:height, :width]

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


def calculate_metrics(image):
    x, y, width, height = ROI

    roi = image[
        y:y + height,
        x:x + width
    ]

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    coefficients = calculate_coefficients(gray)

    results = {}

    for configuration, values in coefficients.items():

        estimators = calculate_estimators(values)

        for estimator, value in estimators.items():

            results[
                f"{configuration.lower()}_{estimator}"
            ] = value

    return results


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_image()

    rows = []

    print("=" * 75)
    print("M5.4.7.7 WAVELET ESTIMATOR COMPARISON")
    print("=" * 75)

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

            metrics = calculate_metrics(image)

            rows.append({
                "condition": condition,
                "seed": seed,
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

    metric_names = list(rows[0].keys())[2:]

    print("\n===== AGGREGATED RESULTS =====")

    for condition, _, _ in CONDITIONS:

        selected = [
            row for row in rows
            if row["condition"] == condition
        ]

        print(f"\n{condition}")

        for metric in metric_names:

            values = np.array([
                row[metric]
                for row in selected
            ])

            print(
                f"  {metric:<30}"
                f"mean={np.mean(values):>10.3f}  "
                f"std={np.std(values):>9.3f}"
            )

    print("\n===== COMPLETE =====")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Seeds per condition: {len(SEEDS)}")
    print(f"Measurements: {len(rows)}")
    print(f"Metrics per measurement: {len(metric_names)}")
    print(f"CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()

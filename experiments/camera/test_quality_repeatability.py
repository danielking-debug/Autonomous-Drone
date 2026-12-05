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
    / "quality_repeatability"
)

CSV_PATH = OUTPUT_DIR / "repeatability_results.csv"

ROI = (22, 368, 151, 160)

SEEDS = range(10)

CONDITIONS = [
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


def calculate_metrics(image):
    x, y, width, height = ROI

    roi = image[y:y + height, x:x + width]

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    laplacian_variance = float(
        np.var(laplacian)
    )

    median = cv2.medianBlur(gray, 3)

    residual = (
        gray.astype(np.float32)
        - median.astype(np.float32)
    )

    residual_mad = float(
        np.median(
            np.abs(
                residual - np.median(residual)
            )
        )
    )

    residual_sigma = 1.4826 * residual_mad

    residual_rms = float(
        np.sqrt(np.mean(residual ** 2))
    )

    sobel_x = cv2.Sobel(
        gray,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    sobel_y = cv2.Sobel(
        gray,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    tenengrad = float(
        np.mean(sobel_x ** 2 + sobel_y ** 2)
    )

    return {
        "laplacian_variance": laplacian_variance,
        "residual_sigma": residual_sigma,
        "residual_rms": residual_rms,
        "tenengrad": tenengrad,
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_image()

    rows = []

    print("=" * 75)
    print("M5.4.7.3 QUALITY METRIC REPEATABILITY")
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

    print("\n===== AGGREGATED RESULTS =====")

    metric_names = [
        "laplacian_variance",
        "residual_sigma",
        "residual_rms",
        "tenengrad",
    ]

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
                f"  {metric:<24}"
                f"mean={np.mean(values):>10.3f}  "
                f"std={np.std(values):>9.3f}"
            )

    print("\n===== COMPLETE =====")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Seeds per condition: {len(SEEDS)}")
    print(f"Measurements: {len(rows)}")
    print(f"CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()

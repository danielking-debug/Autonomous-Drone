import cv2
import csv
import numpy as np

from pathlib import Path


# ============================================================
# AUTOMOU M5.4.7.2
# NOISE-AWARE IMAGE QUALITY EXPERIMENT
# ============================================================

CAMERA_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = CAMERA_DIR / "obstacle_scene.png"

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "noise_aware_quality"
)

IMAGE_DIR = OUTPUT_DIR / "images"

CSV_PATH = OUTPUT_DIR / "noise_aware_results.csv"

RANDOM_SEED = 42

# Blue-cylinder ROI.
ROI_X = 22
ROI_Y = 368
ROI_WIDTH = 151
ROI_HEIGHT = 160

NOISE_LEVELS = (10, 20, 30)

BLUR_KERNELS = (3, 7, 15)


def load_baseline():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    return image


def extract_roi(image):
    return image[
        ROI_Y:ROI_Y + ROI_HEIGHT,
        ROI_X:ROI_X + ROI_WIDTH
    ]


def apply_noise(image, standard_deviation):
    rng = np.random.default_rng(
        RANDOM_SEED + standard_deviation
    )

    noise = rng.normal(
        0,
        standard_deviation,
        image.shape
    )

    result = image.astype(np.float32) + noise

    return np.clip(result, 0, 255).astype(np.uint8)


def apply_blur(image, kernel_size):
    kernel = np.zeros(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    kernel[kernel_size // 2, :] = (
        1.0 / kernel_size
    )

    return cv2.filter2D(
        image,
        -1,
        kernel
    )


def calculate_metrics(image):
    roi = extract_roi(image)

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    # 1. Laplacian variance.
    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    laplacian_variance = float(
        np.var(laplacian)
    )

    # 2. Median-filter residual.
    #
    # Median filtering estimates local image structure.
    # The residual measures high-frequency differences.
    median = cv2.medianBlur(
        gray,
        3
    )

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

    residual_sigma = float(
        1.4826 * residual_mad
    )

    residual_rms = float(
        np.sqrt(np.mean(residual ** 2))
    )

    # 3. Tenengrad.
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

    gradient_energy = (
        sobel_x ** 2 + sobel_y ** 2
    )

    tenengrad = float(
        np.mean(gradient_energy)
    )

    mean_sobel = float(
        np.mean(np.sqrt(gradient_energy))
    )

    # 4. Edge density.
    edges = cv2.Canny(
        gray,
        100,
        200
    )

    edge_density = float(
        np.mean(edges > 0) * 100
    )

    return {
        "laplacian_variance": laplacian_variance,
        "residual_mad": residual_mad,
        "residual_sigma": residual_sigma,
        "residual_rms": residual_rms,
        "tenengrad": tenengrad,
        "mean_sobel": mean_sobel,
        "edge_density_percent": edge_density,
    }


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(
            f"Failed to save image: {path}"
        )


def build_experiments(baseline):
    experiments = {
        "BASELINE": baseline
    }

    # Noise-only conditions.
    for level in NOISE_LEVELS:
        experiments[f"NOISE_{level}"] = apply_noise(
            baseline,
            level
        )

    # Blur-only conditions.
    for kernel in BLUR_KERNELS:
        experiments[f"BLUR_{kernel}"] = apply_blur(
            baseline,
            kernel
        )

    # Combined noise and blur.
    experiments["NOISE_20_BLUR_7"] = apply_blur(
        apply_noise(baseline, 20),
        7
    )

    experiments["NOISE_30_BLUR_15"] = apply_blur(
        apply_noise(baseline, 30),
        15
    )

    return experiments


def main():
    print("=" * 75)
    print("AUTOMOU M5.4.7.2 NOISE-AWARE QUALITY")
    print("=" * 75)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_baseline()

    experiments = build_experiments(baseline)

    baseline_roi = extract_roi(baseline)

    rows = []

    print("\n===== ROI =====")
    print(
        f"x={ROI_X}, y={ROI_Y}, "
        f"width={ROI_WIDTH}, height={ROI_HEIGHT}"
    )

    print("\n===== RESULTS =====")

    for condition, image in experiments.items():
        roi = extract_roi(image)

        difference = cv2.absdiff(
            baseline_roi,
            roi
        )

        changed_pixels = int(
            np.count_nonzero(
                np.any(difference > 0, axis=2)
            )
        )

        metrics = calculate_metrics(image)

        image_path = IMAGE_DIR / f"{condition}.png"

        save_image(image_path, image)

        row = {
            "condition": condition,
            "roi_changed_pixels": changed_pixels,
            **metrics
        }

        rows.append(row)

        print(
            f"{condition:<20}"
            f"Laplacian: "
            f"{metrics['laplacian_variance']:>10.2f} | "
            f"Noise sigma: "
            f"{metrics['residual_sigma']:>8.3f} | "
            f"Tenengrad: "
            f"{metrics['tenengrad']:>12.2f} | "
            f"Edges: "
            f"{metrics['edge_density_percent']:>7.3f}%"
        )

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

    print("\n===== VALIDATION =====")

    for row in rows:
        condition = row["condition"]

        if condition == "BASELINE":
            continue

        if row["roi_changed_pixels"] == 0:
            print(f"WARNING: {condition} did not modify ROI")
        else:
            print(f"PASS: {condition}")

    print("\n===== COMPLETE =====")
    print(f"Conditions: {len(rows)}")
    print(f"CSV: {CSV_PATH}")
    print(f"Images: {IMAGE_DIR}")


if __name__ == "__main__":
    main()

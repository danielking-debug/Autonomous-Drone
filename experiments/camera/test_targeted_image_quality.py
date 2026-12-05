import cv2
import csv
import numpy as np

from pathlib import Path


# ============================================================
# AUTOMOU M5.4.7
# TARGETED BLUE-CYLINDER IMAGE QUALITY EXPERIMENT
# ============================================================

CAMERA_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = CAMERA_DIR / "obstacle_scene.png"

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "targeted_image_quality"
)

IMAGE_DIR = OUTPUT_DIR / "images"
ANNOTATED_DIR = OUTPUT_DIR / "annotated"

CSV_PATH = OUTPUT_DIR / "targeted_image_quality.csv"

RANDOM_SEED = 42

# Baseline detector coordinates.
OBJECT_X = 42
OBJECT_Y = 388
OBJECT_WIDTH = 111
OBJECT_HEIGHT = 120

ROI_PADDING = 20

ROI_X = OBJECT_X - ROI_PADDING
ROI_Y = OBJECT_Y - ROI_PADDING

ROI_WIDTH = OBJECT_WIDTH + (2 * ROI_PADDING)
ROI_HEIGHT = OBJECT_HEIGHT + (2 * ROI_PADDING)

SHADOW_DARKNESS = 0.45

OCCLUSION_LEVELS = (25, 50, 75, 100)

LIGHT_REDUCED_FACTOR = 0.60
LIGHT_BRIGHT_FACTOR = 1.30

NOISE_STD = 20

BLUR_KERNELS = (3, 7, 15)


def load_baseline():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    if image.shape[:2] != (960, 1280):
        raise ValueError(
            f"Unexpected image dimensions: {image.shape}"
        )

    return image


def extract_roi(image):
    return image[
        ROI_Y:ROI_Y + ROI_HEIGHT,
        ROI_X:ROI_X + ROI_WIDTH
    ]


def apply_local_shadow(image):
    result = image.copy()

    roi = extract_roi(result)

    result[
        ROI_Y:ROI_Y + ROI_HEIGHT,
        ROI_X:ROI_X + ROI_WIDTH
    ] = (
        roi.astype(np.float32) * SHADOW_DARKNESS
    ).clip(0, 255).astype(np.uint8)

    return result


def apply_occlusion(image, percentage):
    result = image.copy()

    occlusion_width = int(
        OBJECT_WIDTH * percentage / 100
    )

    if occlusion_width == 0:
        return result

    x1 = OBJECT_X
    y1 = OBJECT_Y

    x2 = x1 + occlusion_width
    y2 = OBJECT_Y + OBJECT_HEIGHT

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        (0, 0, 0),
        thickness=-1
    )

    return result


def apply_local_lighting(image, factor):
    result = image.copy()

    roi = extract_roi(result)

    adjusted = (
        roi.astype(np.float32) * factor
    ).clip(0, 255).astype(np.uint8)

    result[
        ROI_Y:ROI_Y + ROI_HEIGHT,
        ROI_X:ROI_X + ROI_WIDTH
    ] = adjusted

    return result


def apply_gaussian_noise(image):
    rng = np.random.default_rng(RANDOM_SEED)

    noise = rng.normal(
        0,
        NOISE_STD,
        image.shape
    )

    result = image.astype(np.float32) + noise

    return result.clip(0, 255).astype(np.uint8)


def apply_motion_blur(image, kernel_size):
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

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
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

    sobel = np.sqrt(
        sobel_x ** 2 + sobel_y ** 2
    )

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    edge_mask = edges > 0

    edge_gradient = (
        float(np.mean(sobel[edge_mask]))
        if np.any(edge_mask)
        else 0.0
    )

    return {
        "laplacian_variance": float(
            np.var(laplacian)
        ),
        "mean_absolute_laplacian": float(
            np.mean(np.abs(laplacian))
        ),
        "mean_sobel": float(
            np.mean(sobel)
        ),
        "sobel_p90": float(
            np.percentile(sobel, 90)
        ),
        "edge_density_percent": float(
            np.mean(edge_mask) * 100
        ),
        "mean_edge_gradient": edge_gradient,
    }


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(
            f"Could not save image: {path}"
        )


def annotate_image(image, condition):
    result = image.copy()

    cv2.rectangle(
        result,
        (ROI_X, ROI_Y),
        (
            ROI_X + ROI_WIDTH,
            ROI_Y + ROI_HEIGHT
        ),
        (0, 255, 255),
        2
    )

    cv2.putText(
        result,
        condition,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    return result


def main():
    print("=" * 75)
    print("AUTOMOU M5.4.7 TARGETED IMAGE QUALITY EXPERIMENT")
    print("=" * 75)

    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ANNOTATED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_baseline()

    experiments = {
        "BASELINE": baseline,
        "SHADOW_30": apply_local_shadow(baseline),
        "LIGHT_REDUCED": apply_local_lighting(
            baseline,
            LIGHT_REDUCED_FACTOR
        ),
        "LIGHT_BRIGHT": apply_local_lighting(
            baseline,
            LIGHT_BRIGHT_FACTOR
        ),
        "GAUSSIAN_NOISE_20": apply_gaussian_noise(
            baseline
        ),
    }

    for percentage in OCCLUSION_LEVELS:
        name = f"OCCLUSION_{percentage}"

        experiments[name] = apply_occlusion(
            baseline,
            percentage
        )

    for kernel_size in BLUR_KERNELS:
        name = f"MOTION_BLUR_{kernel_size}"

        experiments[name] = apply_motion_blur(
            baseline,
            kernel_size
        )

    baseline_roi = extract_roi(baseline)

    rows = []

    print("\nROI")
    print(f"x={ROI_X}, y={ROI_Y}")
    print(
        f"width={ROI_WIDTH}, height={ROI_HEIGHT}"
    )

    print("\n===== CONDITION RESULTS =====")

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

        mean_difference = float(
            np.mean(difference)
        )

        metrics = calculate_metrics(image)

        image_path = IMAGE_DIR / f"{condition}.png"

        annotated_path = (
            ANNOTATED_DIR / f"{condition}.png"
        )

        save_image(image_path, image)

        save_image(
            annotated_path,
            annotate_image(image, condition)
        )

        row = {
            "condition": condition,
            "roi_changed_pixels": changed_pixels,
            "roi_mean_pixel_difference": mean_difference,
            **metrics
        }

        rows.append(row)

        print(
            f"{condition:<22}"
            f"Changed: {changed_pixels:>6} | "
            f"Difference: {mean_difference:>8.3f} | "
            f"Laplacian: "
            f"{metrics['laplacian_variance']:>10.3f} | "
            f"Sobel: {metrics['mean_sobel']:>8.3f}"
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
            print(
                f"WARNING: {condition} did not change ROI"
            )
        else:
            print(
                f"PASS: {condition} modified ROI"
            )

    print("\n===== EXPERIMENT COMPLETE =====")
    print(f"Conditions: {len(rows)}")
    print(f"CSV: {CSV_PATH}")
    print(f"Images: {IMAGE_DIR}")
    print(f"Annotated: {ANNOTATED_DIR}")


if __name__ == "__main__":
    main()

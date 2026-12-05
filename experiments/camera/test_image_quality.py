import csv
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# AUTOMOU M5.4.7: IMAGE QUALITY INVESTIGATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = (
    BASE_DIR
    / "results"
    / "robustness"
    / "motion_blur_severity"
    / "images"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "robustness"
    / "image_quality"
)

CSV_PATH = OUTPUT_DIR / "image_quality_results.csv"
REPORT_PATH = OUTPUT_DIR / "M5.4.7_Image_Quality_Report.md"

# Fixed ROI surrounding the blue cylinder.
# Coordinates are based on the original baseline scene.
ROI_X = 20
ROI_Y = 365
ROI_WIDTH = 155
ROI_HEIGHT = 165

KERNEL_SIZES = [None, 3, 5, 7, 9, 11, 15]

GROUND_TRUTH_RANGE_M = 6.901362184

EXPECTED_RANGE_RESULTS = {
    None: 6.833362219754585,
    3: 6.833362219754585,
    5: 6.712096675734712,
    7: 6.595043600082729,
    9: 6.595043600082729,
    11: 6.481986977653887,
    15: 6.3136269307380735,
}


# ============================================================
# IMAGE LOADING
# ============================================================

def image_path(kernel_size):
    if kernel_size is None:
        filename = "no_blur.png"
    else:
        filename = f"horizontal_blur_{kernel_size}.png"

    return INPUT_DIR / filename


def load_image(kernel_size):
    path = image_path(kernel_size)

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(
            f"Unable to load image: {path}"
        )

    if image.shape[:2] != (960, 1280):
        raise ValueError(
            f"Unexpected image dimensions: {image.shape}"
        )

    return image


def extract_roi(image):
    x1 = ROI_X
    y1 = ROI_Y
    x2 = x1 + ROI_WIDTH
    y2 = y1 + ROI_HEIGHT

    roi = image[y1:y2, x1:x2]

    if roi.shape[:2] != (ROI_HEIGHT, ROI_WIDTH):
        raise ValueError(
            f"Unexpected ROI dimensions: {roi.shape}"
        )

    return roi


# ============================================================
# IMAGE QUALITY METRICS
# ============================================================

def calculate_image_quality(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # --------------------------------------------------------
    # 1. Variance of Laplacian
    # --------------------------------------------------------

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    laplacian_variance = float(
        laplacian.var()
    )

    # --------------------------------------------------------
    # 2. Mean absolute Laplacian
    # --------------------------------------------------------

    mean_absolute_laplacian = float(
        np.mean(np.abs(laplacian))
    )

    # --------------------------------------------------------
    # 3. Sobel gradient magnitude
    # --------------------------------------------------------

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

    gradient_magnitude = cv2.magnitude(
        sobel_x,
        sobel_y
    )

    mean_sobel_magnitude = float(
        np.mean(gradient_magnitude)
    )

    sobel_90th_percentile = float(
        np.percentile(gradient_magnitude, 90)
    )

    # --------------------------------------------------------
    # 4. Canny edge density
    # --------------------------------------------------------

    edges = cv2.Canny(
        gray,
        threshold1=50,
        threshold2=150
    )

    edge_pixels = int(
        np.count_nonzero(edges)
    )

    total_pixels = edges.size

    edge_density_percent = (
        edge_pixels / total_pixels
    ) * 100.0

    # --------------------------------------------------------
    # 5. Mean gradient magnitude at detected edges
    # --------------------------------------------------------

    edge_mask = edges > 0

    if np.any(edge_mask):
        mean_edge_gradient = float(
            np.mean(
                gradient_magnitude[edge_mask]
            )
        )
    else:
        mean_edge_gradient = 0.0

    return {
        "laplacian_variance": laplacian_variance,
        "mean_absolute_laplacian": mean_absolute_laplacian,
        "mean_sobel_magnitude": mean_sobel_magnitude,
        "sobel_90th_percentile": sobel_90th_percentile,
        "edge_pixels": edge_pixels,
        "edge_density_percent": edge_density_percent,
        "mean_edge_gradient": mean_edge_gradient,
    }


# ============================================================
# EXPERIMENT
# ============================================================

def run_experiment():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    print("=" * 76)
    print("AUTOMOU M5.4.7: IMAGE QUALITY INVESTIGATION")
    print("=" * 76)

    print(
        f"\nROI: x={ROI_X}, y={ROI_Y}, "
        f"width={ROI_WIDTH}, height={ROI_HEIGHT}"
    )

    for kernel_size in KERNEL_SIZES:
        condition = (
            "NO_BLUR"
            if kernel_size is None
            else f"BLUR_{kernel_size}"
        )

        image = load_image(kernel_size)
        roi = extract_roi(image)

        metrics = calculate_image_quality(roi)

        estimated_range = EXPECTED_RANGE_RESULTS[
            kernel_size
        ]

        absolute_error = abs(
            estimated_range - GROUND_TRUTH_RANGE_M
        )

        percentage_error = (
            absolute_error / GROUND_TRUTH_RANGE_M
        ) * 100.0

        status = (
            "WITHIN_2_PERCENT"
            if percentage_error <= 2.0
            else "OUT_OF_TOLERANCE"
        )

        row = {
            "kernel_size": (
                "NONE"
                if kernel_size is None
                else kernel_size
            ),
            "condition": condition,
            **metrics,
            "estimated_range_m": estimated_range,
            "ground_truth_range_m": GROUND_TRUTH_RANGE_M,
            "absolute_error_m": absolute_error,
            "percentage_error": percentage_error,
            "range_status": status,
        }

        rows.append(row)

        print("\n" + "-" * 76)
        print(f"Condition: {condition}")
        print(
            f"Laplacian variance: "
            f"{metrics['laplacian_variance']:.4f}"
        )
        print(
            f"Mean absolute Laplacian: "
            f"{metrics['mean_absolute_laplacian']:.4f}"
        )
        print(
            f"Mean Sobel magnitude: "
            f"{metrics['mean_sobel_magnitude']:.4f}"
        )
        print(
            f"Sobel 90th percentile: "
            f"{metrics['sobel_90th_percentile']:.4f}"
        )
        print(
            f"Edge density: "
            f"{metrics['edge_density_percent']:.4f}%"
        )
        print(
            f"Mean edge gradient: "
            f"{metrics['mean_edge_gradient']:.4f}"
        )
        print(
            f"Range error: {percentage_error:.3f}%"
        )
        print(f"Range status: {status}")

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    with open(
        CSV_PATH,
        "w",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    report = [
        "# M5.4.7: Image Quality Investigation",
        "",
        "## Objective",
        "",
        "Evaluate image-quality metrics against measured "
        "motion-blur severity and cylinder range-estimation error.",
        "",
        "## Experimental configuration",
        "",
        f"- ROI: ({ROI_X}, {ROI_Y})",
        f"- ROI dimensions: {ROI_WIDTH} x {ROI_HEIGHT}",
        "- Metrics: Laplacian variance, mean absolute Laplacian,",
        "  Sobel gradient magnitude, Canny edge density,",
        "  and mean gradient at detected edges.",
        f"- Ground-truth range: {GROUND_TRUTH_RANGE_M:.6f} m",
        "- Range tolerance: 2%",
        "- Production perception code: unchanged",
        "",
        "## Results",
        "",
        "| Kernel | Laplacian variance | Sobel mean | "
        "Edge density (%) | Edge gradient | Range error (%) | Status |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in rows:
        report.append(
            f"| {row['kernel_size']} "
            f"| {row['laplacian_variance']:.4f} "
            f"| {row['mean_sobel_magnitude']:.4f} "
            f"| {row['edge_density_percent']:.4f} "
            f"| {row['mean_edge_gradient']:.4f} "
            f"| {row['percentage_error']:.3f} "
            f"| {row['range_status']} |"
        )

    report.extend([
        "",
        "## Interpretation",
        "",
        "These metrics are diagnostic measurements. "
        "No rejection threshold has been selected.",
        "",
        "Results apply to this synthetic horizontal-blur experiment "
        "and fixed camera scene. They do not establish universal "
        "motion-blur thresholds for real flight.",
        "",
        "## Output",
        "",
        f"- CSV: `{CSV_PATH.name}`",
        f"- Report: `{REPORT_PATH.name}`",
    ])

    REPORT_PATH.write_text(
        "\n".join(report) + "\n"
    )

    print("\n" + "=" * 76)
    print("IMAGE QUALITY INVESTIGATION COMPLETE")
    print("=" * 76)

    print(f"CSV: {CSV_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    run_experiment()

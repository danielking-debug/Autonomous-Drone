import csv
import sys
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# AUTOMOU M5.4.7: ENVIRONMENTAL IMAGE QUALITY VALIDATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent

sys.path.insert(0, str(BASE_DIR))

import distance_estimation as estimator


ROBUSTNESS_DIR = (
    BASE_DIR / "results" / "robustness"
)

BLUR_DIR = (
    ROBUSTNESS_DIR / "motion_blur_severity" / "images"
)

OUTPUT_DIR = (
    ROBUSTNESS_DIR / "image_quality_conditions"
)

CSV_PATH = OUTPUT_DIR / "image_quality_conditions.csv"
REPORT_PATH = OUTPUT_DIR / "M5.4.7_Environmental_Quality_Report.md"

ROI_X = 20
ROI_Y = 365
ROI_WIDTH = 155
ROI_HEIGHT = 165

GROUND_TRUTH_RANGE_M = 6.901362184

BLUE_COLOR = (255, 0, 0)


# ============================================================
# DATASET
# ============================================================

def build_dataset():
    return [
        ("BASELINE", ROBUSTNESS_DIR / "baseline.png"),

        ("GAUSSIAN_NOISE_10",
         ROBUSTNESS_DIR / "noise_severity" / "noise_std_10.png"),

        ("GAUSSIAN_NOISE_20",
         ROBUSTNESS_DIR / "noise_severity" / "noise_std_20.png"),

        ("GAUSSIAN_NOISE_30",
         ROBUSTNESS_DIR / "noise_severity" / "noise_std_30.png"),

        ("GAUSSIAN_NOISE_40",
         ROBUSTNESS_DIR / "noise_severity" / "noise_std_40.png"),

        ("SHADOW", ROBUSTNESS_DIR / "shadow.png"),

        ("FULL_OCCLUSION", ROBUSTNESS_DIR / "occlusion.png"),

        ("PARTIAL_OCCLUSION_0",
         ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_0.png"),

        ("PARTIAL_OCCLUSION_25",
         ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_25.png"),

        ("PARTIAL_OCCLUSION_50",
         ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_50.png"),

        ("PARTIAL_OCCLUSION_75",
         ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_75.png"),

        ("MOTION_BLUR_3", BLUR_DIR / "horizontal_blur_3.png"),
        ("MOTION_BLUR_5", BLUR_DIR / "horizontal_blur_5.png"),
        ("MOTION_BLUR_7", BLUR_DIR / "horizontal_blur_7.png"),
        ("MOTION_BLUR_9", BLUR_DIR / "horizontal_blur_9.png"),
        ("MOTION_BLUR_11", BLUR_DIR / "horizontal_blur_11.png"),
        ("MOTION_BLUR_15", BLUR_DIR / "horizontal_blur_15.png"),

        (
            "REDUCED_LIGHTING",
            BASE_DIR / "results" / "lighting_reduced" / "obstacle_scene.png"
        ),

        (
            "BRIGHT_LIGHTING",
            BASE_DIR / "results" / "lighting_bright" / "obstacle_scene.png"
        ),
    ]


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(path):
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(
            f"Unable to load image: {path}"
        )

    if image.shape[:2] != (960, 1280):
        raise ValueError(
            f"Unexpected image dimensions: {image.shape}"
        )

    return image


def extract_roi(image):
    x2 = ROI_X + ROI_WIDTH
    y2 = ROI_Y + ROI_HEIGHT

    roi = image[ROI_Y:y2, ROI_X:x2]

    if roi.shape[:2] != (ROI_HEIGHT, ROI_WIDTH):
        raise ValueError(
            f"Invalid ROI dimensions: {roi.shape}"
        )

    return roi


# ============================================================
# IMAGE QUALITY METRICS
# ============================================================

def calculate_metrics(roi):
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

    gradient = cv2.magnitude(
        sobel_x,
        sobel_y
    )

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    edge_mask = edges > 0

    edge_gradient = (
        float(np.mean(gradient[edge_mask]))
        if np.any(edge_mask)
        else 0.0
    )

    return {
        "laplacian_variance": float(laplacian.var()),

        "mean_absolute_laplacian": float(
            np.mean(np.abs(laplacian))
        ),

        "mean_sobel_magnitude": float(
            np.mean(gradient)
        ),

        "sobel_90th_percentile": float(
            np.percentile(gradient, 90)
        ),

        "edge_density_percent": float(
            np.count_nonzero(edges) / edges.size * 100
        ),

        "mean_edge_gradient": edge_gradient,
    }


# ============================================================
# PRODUCTION DETECTOR VALIDATION
# ============================================================

def test_production_detector(image):
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    detection = estimator.detect_object(
        hsv,
        estimator.BLUE_LOWER,
        estimator.BLUE_UPPER
    )

    if detection is None:
        return {
            "detected": False,
            "bbox_width": None,
            "bbox_height": None,
            "truncated": None,
        }

    truncated = estimator.detect_boundary_truncation(
        detection,
        image.shape[1],
        image.shape[0]
    )

    return {
        "detected": True,
        "bbox_width": detection["width"],
        "bbox_height": detection["height"],
        "truncated": truncated,
    }


# ============================================================
# ANNOTATION
# ============================================================

def save_annotation(image, condition, metrics, detection):
    annotated = image.copy()

    cv2.rectangle(
        annotated,
        (ROI_X, ROI_Y),
        (ROI_X + ROI_WIDTH, ROI_Y + ROI_HEIGHT),
        (0, 255, 255),
        2
    )

    if detection["detected"]:
        cv2.putText(
            annotated,
            "BLUE DETECTED",
            (25, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            BLUE_COLOR,
            2
        )
    else:
        cv2.putText(
            annotated,
            "BLUE NOT DETECTED",
            (25, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    text = (
        f"Laplacian variance: "
        f"{metrics['laplacian_variance']:.2f}"
    )

    cv2.putText(
        annotated,
        text,
        (25, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    path = OUTPUT_DIR / "annotated" / f"{condition}.png"

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not cv2.imwrite(str(path), annotated):
        raise IOError(
            f"Unable to save annotation: {path}"
        )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run_experiment():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []
    missing = []

    dataset = build_dataset()

    print("=" * 80)
    print("AUTOMOU M5.4.7: ENVIRONMENTAL IMAGE QUALITY VALIDATION")
    print("=" * 80)

    print(
        f"\nROI: ({ROI_X}, {ROI_Y}) "
        f"{ROI_WIDTH}x{ROI_HEIGHT}"
    )

    for condition, path in dataset:
        if not path.exists():
            missing.append(
                (condition, str(path))
            )
            continue

        image = load_image(path)

        roi = extract_roi(image)

        metrics = calculate_metrics(roi)

        detection = test_production_detector(image)

        row = {
            "condition": condition,
            "laplacian_variance": metrics["laplacian_variance"],
            "mean_absolute_laplacian": metrics["mean_absolute_laplacian"],
            "mean_sobel_magnitude": metrics["mean_sobel_magnitude"],
            "sobel_90th_percentile": metrics["sobel_90th_percentile"],
            "edge_density_percent": metrics["edge_density_percent"],
            "mean_edge_gradient": metrics["mean_edge_gradient"],
            "blue_detected": detection["detected"],
            "bbox_width": detection["bbox_width"],
            "bbox_height": detection["bbox_height"],
            "blue_truncated": detection["truncated"],
        }

        rows.append(row)

        save_annotation(
            image,
            condition,
            metrics,
            detection
        )

        print("\n" + "-" * 80)
        print(f"Condition: {condition}")

        print(
            f"Laplacian variance: "
            f"{metrics['laplacian_variance']:.3f}"
        )

        print(
            f"Mean absolute Laplacian: "
            f"{metrics['mean_absolute_laplacian']:.3f}"
        )

        print(
            f"Mean Sobel magnitude: "
            f"{metrics['mean_sobel_magnitude']:.3f}"
        )

        print(
            f"Edge density: "
            f"{metrics['edge_density_percent']:.3f}%"
        )

        print(
            f"Mean edge gradient: "
            f"{metrics['mean_edge_gradient']:.3f}"
        )

        print(
            f"Blue detected: {detection['detected']}"
        )

        print(
            f"Blue bbox: "
            f"{detection['bbox_width']} x "
            f"{detection['bbox_height']}"
        )

    if not rows:
        raise RuntimeError(
            "No experiment images were successfully loaded."
        )

    # --------------------------------------------------------
    # CSV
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
    # REPORT
    # --------------------------------------------------------

    report = [
        "# M5.4.7: Environmental Image Quality Validation",
        "",
        "## Objective",
        "",
        "Evaluate whether image-quality metrics can distinguish",
        "motion blur from other environmental image conditions.",
        "",
        "## Configuration",
        "",
        f"- ROI: ({ROI_X}, {ROI_Y})",
        f"- ROI size: {ROI_WIDTH} x {ROI_HEIGHT}",
        "- Production blue detector: unchanged",
        "- No image-quality rejection threshold applied",
        "",
        "## Results",
        "",
        "| Condition | Laplacian variance | Sobel mean | "
        "Edge density (%) | Edge gradient | Blue detected |",
        "|---|---:|---:|---:|---:|---|",
    ]

    for row in rows:
        report.append(
            f"| {row['condition']} "
            f"| {row['laplacian_variance']:.3f} "
            f"| {row['mean_sobel_magnitude']:.3f} "
            f"| {row['edge_density_percent']:.3f} "
            f"| {row['mean_edge_gradient']:.3f} "
            f"| {row['blue_detected']} |"
        )

    report.extend([
        "",
        "## Missing images",
        "",
    ])

    if missing:
        for condition, path in missing:
            report.append(
                f"- {condition}: `{path}`"
            )
    else:
        report.append("None.")

    report.extend([
        "",
        "## Interpretation",
        "",
        "Quality metrics are diagnostic only. This experiment",
        "does not establish a production rejection threshold.",
        "",
        "A low sharpness score must not automatically be",
        "interpreted as motion blur. Lighting, noise, scene",
        "content and occlusion may also affect image quality.",
        "",
        "## Outputs",
        "",
        f"- CSV: `{CSV_PATH.name}`",
        f"- Report: `{REPORT_PATH.name}`",
        "- Annotated images: `annotated/`",
    ])

    REPORT_PATH.write_text(
        "\n".join(report) + "\n"
    )

    print("\n" + "=" * 80)
    print("ENVIRONMENTAL VALIDATION COMPLETE")
    print("=" * 80)

    print(f"Successful images: {len(rows)}")
    print(f"Missing images: {len(missing)}")

    print(f"\nCSV: {CSV_PATH}")
    print(f"Report: {REPORT_PATH}")

    if missing:
        print("\nMissing image paths:")

        for condition, path in missing:
            print(f"{condition}: {path}")


if __name__ == "__main__":
    run_experiment()

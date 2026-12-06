import csv
import sys
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# AUTOMOU M5.4.5: INTEGRATED PERCEPTION ROBUSTNESS REGRESSION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent

sys.path.insert(0, str(BASE_DIR))

import color_segmentation as segmentation
import distance_estimation as estimator


ROBUSTNESS_DIR = BASE_DIR / "results" / "robustness"

OUTPUT_DIR = (
    ROBUSTNESS_DIR / "integrated_validation"
)

ANNOTATED_DIR = OUTPUT_DIR / "annotated"

CSV_PATH = OUTPUT_DIR / "integrated_results.csv"

REPORT_PATH = OUTPUT_DIR / "M5.4.5_Integrated_Robustness_Report.md"


# Ground-truth horizontal range to the blue cylinder.
# Camera: (0.120, 0.030)
# Cylinder axis: (5.000, 4.910)
GROUND_TRUTH_BLUE_RANGE = 6.901362184

RANGE_TOLERANCE_PERCENT = 2.0

PARTIAL_OCCLUSION_CONDITIONS = {
    "PARTIAL_OCCLUSION_0",
    "PARTIAL_OCCLUSION_25",
    "PARTIAL_OCCLUSION_50",
    "PARTIAL_OCCLUSION_75",
}


# Every image represents the same underlying obstacle scene.
CONDITIONS = {
    "BASELINE":
        ROBUSTNESS_DIR / "baseline.png",

    "GAUSSIAN_NOISE_20":
        ROBUSTNESS_DIR / "gaussian_noise.png",

    "MOTION_BLUR":
        ROBUSTNESS_DIR / "motion_blur.png",

    "SHADOW":
        ROBUSTNESS_DIR / "shadow.png",

    "FULL_OCCLUSION":
        ROBUSTNESS_DIR / "occlusion.png",

    "PARTIAL_OCCLUSION_0":
        ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_0.png",

    "PARTIAL_OCCLUSION_25":
        ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_25.png",

    "PARTIAL_OCCLUSION_50":
        ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_50.png",

    "PARTIAL_OCCLUSION_75":
        ROBUSTNESS_DIR / "partial_occlusion" / "occlusion_75.png",

    "REDUCED_LIGHTING":
        BASE_DIR / "results" / "lighting_reduced" / "obstacle_scene.png",

    "BRIGHT_LIGHTING":
        BASE_DIR / "results" / "lighting_bright" / "obstacle_scene.png",
}


PROCESSING_MODES = (
    "PRODUCTION",
    "BLUR_CANDIDATE",
)


COLOURS = {
    "RED": (0, 0, 255),
    "GREEN": (0, 255, 0),
    "BLUE": (255, 0, 0),
}


# ============================================================
# IMAGE PROCESSING
# ============================================================

def preprocess_image(image, mode):
    """
    Production:
        No additional image preprocessing.

    Blur candidate:
        Apply a 3x3 Gaussian blur before the existing
        production HSV segmentation and morphology.
    """

    if mode == "PRODUCTION":
        return image.copy()

    if mode == "BLUR_CANDIDATE":
        return cv2.GaussianBlur(
            image,
            (3, 3),
            0
        )

    raise ValueError(f"Unknown processing mode: {mode}")


def create_colour_masks(hsv):
    """Create the three production colour masks."""

    red_low = segmentation.create_mask(
        hsv,
        segmentation.RED_LOW_LOWER,
        segmentation.RED_LOW_UPPER
    )

    red_high = segmentation.create_mask(
        hsv,
        segmentation.RED_HIGH_LOWER,
        segmentation.RED_HIGH_UPPER
    )

    red_mask = cv2.bitwise_or(
        red_low,
        red_high
    )

    green_mask = segmentation.create_mask(
        hsv,
        segmentation.GREEN_LOWER,
        segmentation.GREEN_UPPER
    )

    blue_mask = segmentation.create_mask(
        hsv,
        segmentation.BLUE_LOWER,
        segmentation.BLUE_UPPER
    )

    return {
        "RED": segmentation.clean_mask(red_mask),
        "GREEN": segmentation.clean_mask(green_mask),
        "BLUE": segmentation.clean_mask(blue_mask),
    }


def extract_grouped_boxes(mask):
    """
    Apply the existing production contour-area filter
    and contour-grouping logic.
    """

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < segmentation.MIN_CONTOUR_AREA:
            continue

        boxes.append(
            cv2.boundingRect(contour)
        )

    return segmentation.group_boxes(boxes)


def box_to_string(box):
    if box is None:
        return ""

    return ",".join(
        str(value) for value in box
    )


# ============================================================
# DISTANCE ESTIMATION
# ============================================================

def detect_red_for_range(hsv):
    """Use the existing production red-object detector."""

    red_low = estimator.detect_object(
        hsv,
        estimator.RED_LOW_LOWER,
        estimator.RED_LOW_UPPER
    )

    red_high = estimator.detect_object(
        hsv,
        estimator.RED_HIGH_LOWER,
        estimator.RED_HIGH_UPPER
    )

    if red_low and red_high:

        if red_low["area"] >= red_high["area"]:
            return red_low

        return red_high

    return red_low or red_high


def calculate_blue_measurement(
    detection,
    image_width,
    image_height
):
    if detection is None:
        return {
            "status": "NOT_DETECTED",
            "range_m": None,
            "bearing_deg": None,
            "error_m": None,
            "error_percent": None,
        }

    truncated = estimator.detect_boundary_truncation(
        detection,
        image_width,
        image_height
    )

    if truncated:
        return {
            "status": "TRUNCATED",
            "range_m": None,
            "bearing_deg": None,
            "error_m": None,
            "error_percent": None,
        }

    left_edge = detection["x"]

    right_edge = (
        detection["x"] + detection["width"]
    )

    try:

        estimated_range, bearing = (
            estimator.estimate_cylinder_range(
                estimator.FX,
                estimator.CX,
                left_edge,
                right_edge,
                estimator.BLUE_CYLINDER_RADIUS
            )
        )

    except ValueError:

        return {
            "status": "INVALID_GEOMETRY",
            "range_m": None,
            "bearing_deg": None,
            "error_m": None,
            "error_percent": None,
        }

    absolute_error = abs(
        estimated_range - GROUND_TRUTH_BLUE_RANGE
    )

    percentage_error = (
        absolute_error / GROUND_TRUTH_BLUE_RANGE
    ) * 100.0

    if percentage_error <= RANGE_TOLERANCE_PERCENT:
        status = "WITHIN_2_PERCENT"
    else:
        status = "OUT_OF_TOLERANCE"

    return {
        "status": status,
        "range_m": estimated_range,
        "bearing_deg": bearing,
        "error_m": absolute_error,
        "error_percent": percentage_error,
    }


def calculate_red_measurement(
    detection,
    image_width,
    image_height,
    condition
):
    """
    Red cube uses the pinhole model.

    Partial occlusion is explicitly marked unreliable
    because the visible width is not the true object width.
    """

    if detection is None:
        return "NOT_DETECTED", None

    if condition in PARTIAL_OCCLUSION_CONDITIONS:
        return "UNRELIABLE_PARTIAL_OCCLUSION", None

    truncated = estimator.detect_boundary_truncation(
        detection,
        image_width,
        image_height
    )

    if truncated:
        return "TRUNCATED", None

    distance = estimator.estimate_distance(
        estimator.FX,
        estimator.OBJECT_DIMENSIONS["RED CUBE"],
        detection["width"]
    )

    return "DIAGNOSTIC_ONLY", distance


# ============================================================
# ANNOTATION
# ============================================================

def annotate_image(
    image,
    boxes_by_colour,
    mode,
    condition,
    blue_measurement
):
    output = image.copy()

    for colour, boxes in boxes_by_colour.items():

        draw_colour = COLOURS[colour]

        for index, box in enumerate(boxes, start=1):

            x, y, width, height = box

            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                draw_colour,
                2
            )

            cv2.putText(
                output,
                f"{colour} {index}",
                (x, max(y - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                draw_colour,
                2
            )

    title = f"{condition} | {mode}"

    cv2.putText(
        output,
        title,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    if blue_measurement["range_m"] is not None:

        range_text = (
            f"Blue range: "
            f"{blue_measurement['range_m']:.2f}m"
        )

        cv2.putText(
            output,
            range_text,
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    return output


# ============================================================
# SINGLE EVALUATION
# ============================================================

def evaluate_condition(condition, image_path, mode):

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Unable to load image: {image_path}"
        )

    image_height, image_width = image.shape[:2]

    processed_image = preprocess_image(
        image,
        mode
    )

    hsv = cv2.cvtColor(
        processed_image,
        cv2.COLOR_BGR2HSV
    )

    masks = create_colour_masks(hsv)

    boxes_by_colour = {}

    for colour, mask in masks.items():

        boxes_by_colour[colour] = (
            extract_grouped_boxes(mask)
        )

    # Use the production distance estimator.
    blue_detection = estimator.detect_object(
        hsv,
        estimator.BLUE_LOWER,
        estimator.BLUE_UPPER
    )

    red_detection = detect_red_for_range(hsv)

    blue_measurement = calculate_blue_measurement(
        blue_detection,
        image_width,
        image_height
    )

    red_status, red_distance = calculate_red_measurement(
        red_detection,
        image_width,
        image_height,
        condition
    )

    blue_boxes = boxes_by_colour["BLUE"]

    # A range measurement is considered suitable for
    # comparison only when the segmentation pipeline
    # identifies exactly one blue region.
    if len(blue_boxes) != 1:

        blue_measurement["status"] = (
            "AMBIGUOUS_BLUE_DETECTION"
        )

    # Partial occlusion applies to the red cube in these
    # generated images. Its apparent width is unreliable.
    if condition in PARTIAL_OCCLUSION_CONDITIONS:
        red_status = "UNRELIABLE_PARTIAL_OCCLUSION"
        red_distance = None

    row = {
        "condition": condition,
        "mode": mode,

        "red_count": len(boxes_by_colour["RED"]),
        "green_count": len(boxes_by_colour["GREEN"]),
        "blue_count": len(boxes_by_colour["BLUE"]),

        "red_boxes": str(boxes_by_colour["RED"]),
        "green_boxes": str(boxes_by_colour["GREEN"]),
        "blue_boxes": str(boxes_by_colour["BLUE"]),

        "red_range_status": red_status,
        "red_diagnostic_range_m": (
            red_distance
            if red_distance is not None
            else ""
        ),

        "blue_range_status": blue_measurement["status"],

        "blue_estimated_range_m": (
            blue_measurement["range_m"]
            if blue_measurement["range_m"] is not None
            else ""
        ),

        "blue_ground_truth_range_m": (
            GROUND_TRUTH_BLUE_RANGE
        ),

        "blue_absolute_error_m": (
            blue_measurement["error_m"]
            if blue_measurement["error_m"] is not None
            else ""
        ),

        "blue_percentage_error": (
            blue_measurement["error_percent"]
            if blue_measurement["error_percent"] is not None
            else ""
        ),

        "blue_bearing_deg": (
            blue_measurement["bearing_deg"]
            if blue_measurement["bearing_deg"] is not None
            else ""
        ),

        "warnings": "",
    }

    warnings = []

    if len(boxes_by_colour["RED"]) != 1:
        warnings.append("RED_REGION_COUNT_NOT_ONE")

    if len(boxes_by_colour["GREEN"]) != 1:
        warnings.append("GREEN_REGION_COUNT_NOT_ONE")

    if len(boxes_by_colour["BLUE"]) != 1:
        warnings.append("BLUE_REGION_COUNT_NOT_ONE")

    if blue_measurement["status"] == "OUT_OF_TOLERANCE":
        warnings.append("BLUE_RANGE_ERROR_ABOVE_2_PERCENT")

    if blue_measurement["status"] == "TRUNCATED":
        warnings.append("BLUE_OBJECT_TRUNCATED")

    if condition in PARTIAL_OCCLUSION_CONDITIONS:
        warnings.append("RED_RANGE_UNRELIABLE_PARTIAL_OCCLUSION")

    if red_status == "TRUNCATED":
        warnings.append("RED_OBJECT_TRUNCATED")

    row["warnings"] = ";".join(warnings)

    annotated = annotate_image(
        processed_image,
        boxes_by_colour,
        mode,
        condition,
        blue_measurement
    )

    image_name = (
        f"{condition.lower()}_{mode.lower()}.png"
    )

    image_path_out = ANNOTATED_DIR / image_name

    if not cv2.imwrite(
        str(image_path_out),
        annotated
    ):
        raise RuntimeError(
            f"Could not save annotated image: {image_path_out}"
        )

    return row


# ============================================================
# CSV AND REPORT
# ============================================================

def save_csv(results):

    if not results:
        raise RuntimeError("No evaluation results to save.")

    fieldnames = list(results[0].keys())

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)


def write_report(results):

    production = [
        row for row in results
        if row["mode"] == "PRODUCTION"
    ]

    candidate = [
        row for row in results
        if row["mode"] == "BLUR_CANDIDATE"
    ]

    within_tolerance = sum(
        row["blue_range_status"] == "WITHIN_2_PERCENT"
        for row in results
    )

    out_of_tolerance = sum(
        row["blue_range_status"] == "OUT_OF_TOLERANCE"
        for row in results
    )

    invalid_blue = sum(
        row["blue_range_status"] not in {
            "WITHIN_2_PERCENT",
            "OUT_OF_TOLERANCE",
        }
        for row in results
    )

    production_valid = sum(
        row["blue_range_status"] == "WITHIN_2_PERCENT"
        for row in production
    )

    candidate_valid = sum(
        row["blue_range_status"] == "WITHIN_2_PERCENT"
        for row in candidate
    )

    production_out = sum(
        row["blue_range_status"] == "OUT_OF_TOLERANCE"
        for row in production
    )

    candidate_out = sum(
        row["blue_range_status"] == "OUT_OF_TOLERANCE"
        for row in candidate
    )

    if out_of_tolerance > 0 or invalid_blue > 0:
        verdict = "REVIEW_REQUIRED"
    else:
        verdict = "PASS"

    lines = [
        "# AUTOMOU M5.4.5 Integrated Robustness Report",
        "",
        "## Test configuration",
        "",
        f"- Scene conditions: {len(CONDITIONS)}",
        f"- Processing modes: {len(PROCESSING_MODES)}",
        f"- Total evaluations: {len(results)}",
        "- Production morphology: 5x5",
        "- Candidate preprocessing: 3x3 Gaussian blur",
        "- Candidate morphology: unchanged production 5x5",
        f"- Blue-cylinder ground truth: {GROUND_TRUTH_BLUE_RANGE:.5f} m",
        f"- Blue range tolerance: {RANGE_TOLERANCE_PERCENT:.1f}%",
        "",
        "## Overall result",
        "",
        f"**Verdict: {verdict}**",
        "",
        f"- Blue measurements within tolerance: {within_tolerance}",
        f"- Blue measurements outside tolerance: {out_of_tolerance}",
        f"- Invalid or ambiguous blue measurements: {invalid_blue}",
        "",
        "## Production versus blur candidate",
        "",
        "| Metric | Production | Blur candidate |",
        "|---|---:|---:|",
        f"| Evaluations | {len(production)} | {len(candidate)} |",
        f"| Blue ranges within 2% | {production_valid} | {candidate_valid} |",
        f"| Blue ranges outside 2% | {production_out} | {candidate_out} |",
        "",
        "## Per-condition results",
        "",
        "| Condition | Mode | Red | Green | Blue | Blue range (m) | Error (%) | Range status |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]

    for row in results:

        range_value = row["blue_estimated_range_m"]
        error_value = row["blue_percentage_error"]

        range_text = (
            f"{float(range_value):.3f}"
            if range_value != ""
            else "N/A"
        )

        error_text = (
            f"{float(error_value):.3f}"
            if error_value != ""
            else "N/A"
        )

        lines.append(
            f"| {row['condition']} "
            f"| {row['mode']} "
            f"| {row['red_count']} "
            f"| {row['green_count']} "
            f"| {row['blue_count']} "
            f"| {range_text} "
            f"| {error_text} "
            f"| {row['blue_range_status']} |"
        )

    lines.extend([
        "",
        "## Interpretation and limitations",
        "",
        "1. The production pipeline remains unchanged.",
        "2. The blur candidate applies Gaussian preprocessing before the existing production pipeline. It is experimental and is not a production replacement.",
        "3. Detection counts do not independently establish object identity or measurement accuracy.",
        "4. Blue-cylinder range error is calculated against the known 6.90136 m horizontal range in the original scene.",
        "5. Motion blur can change the apparent silhouette and therefore affect range estimation.",
        "6. Partial occlusion can make the red cube's visible width smaller than its real width. Red range measurements under these conditions are deliberately rejected.",
        "7. The synthetic full-occlusion image does not necessarily obstruct every obstacle.",
        "8. These image-based experiments do not replace physical-camera validation.",
        "",
        "## Evidence",
        "",
        f"- CSV: `{CSV_PATH}`",
        f"- Annotated images: `{ANNOTATED_DIR}`",
        "",
        "## Final assessment",
        "",
        f"The integrated evaluation completed {len(results)} processing runs. "
        f"The result is **{verdict}** based on the blue-cylinder range tolerance. "
        "Any out-of-tolerance or ambiguous result requires investigation before the perception pipeline is considered robust.",
        "",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("AUTOMOU M5.4.5 INTEGRATED ROBUSTNESS REGRESSION")
    print("=" * 76)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ANNOTATED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    missing = [
        str(path)
        for path in CONDITIONS.values()
        if not path.exists()
    ]

    if missing:

        print("\nERROR: Required experiment images are missing.")

        for path in missing:
            print(f"  {path}")

        raise FileNotFoundError(
            "Generate or restore the missing experiment images."
        )

    results = []

    total = len(CONDITIONS) * len(PROCESSING_MODES)

    evaluation_number = 0

    for condition, image_path in CONDITIONS.items():

        print("\n" + "=" * 76)
        print(f"CONDITION: {condition}")
        print("=" * 76)

        for mode in PROCESSING_MODES:

            evaluation_number += 1

            print(
                f"\n[{evaluation_number}/{total}] "
                f"Processing mode: {mode}"
            )

            row = evaluate_condition(
                condition,
                image_path,
                mode
            )

            results.append(row)

            print(
                f"  Red regions:   {row['red_count']}"
            )

            print(
                f"  Green regions: {row['green_count']}"
            )

            print(
                f"  Blue regions:  {row['blue_count']}"
            )

            print(
                f"  Blue range status: "
                f"{row['blue_range_status']}"
            )

            if row["blue_estimated_range_m"] != "":

                print(
                    f"  Blue range: "
                    f"{float(row['blue_estimated_range_m']):.4f} m"
                )

                print(
                    f"  Ground-truth error: "
                    f"{float(row['blue_percentage_error']):.3f}%"
                )

            if row["warnings"]:
                print(f"  Warnings: {row['warnings']}")

    save_csv(results)

    write_report(results)

    print("\n" + "=" * 76)
    print("M5.4.5 INTEGRATED VALIDATION SUMMARY")
    print("=" * 76)

    print(f"Total evaluations: {len(results)}")

    print(f"CSV report: {CSV_PATH}")

    print(f"Markdown report: {REPORT_PATH}")

    print(f"Annotated images: {ANNOTATED_DIR}")

    production = [
        row for row in results
        if row["mode"] == "PRODUCTION"
    ]

    candidate = [
        row for row in results
        if row["mode"] == "BLUR_CANDIDATE"
    ]

    print("\nProduction blue-range results:")

    for row in production:
        print(
            f"  {row['condition']}: "
            f"{row['blue_range_status']}"
        )

    print("\nBlur-candidate blue-range results:")

    for row in candidate:
        print(
            f"  {row['condition']}: "
            f"{row['blue_range_status']}"
        )

    print("\n===== INTEGRATED VALIDATION COMPLETE =====")


if __name__ == "__main__":
    main()

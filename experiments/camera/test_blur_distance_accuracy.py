import csv
import sys
from pathlib import Path

import cv2

# ============================================================
# AUTOMOU M5.4 DISTANCE-ESTIMATION BLUR VALIDATION
# ============================================================

CAMERA_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(CAMERA_DIR))

import distance_estimation as estimator


BASE_DIR = CAMERA_DIR / "results" / "robustness"

OUTPUT_DIR = BASE_DIR / "blur_distance_validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BLUR_KERNEL = (3, 3)

CONDITIONS = {
    "BASELINE": BASE_DIR / "baseline.png",

    "GAUSSIAN_NOISE_20": BASE_DIR / "gaussian_noise.png",

    "MOTION_BLUR": BASE_DIR / "motion_blur.png",

    "SHADOW": BASE_DIR / "shadow.png",

    "FULL_OCCLUSION": BASE_DIR / "occlusion.png",

    "PARTIAL_OCCLUSION_0": (
        BASE_DIR / "partial_occlusion" / "occlusion_0.png"
    ),

    "PARTIAL_OCCLUSION_25": (
        BASE_DIR / "partial_occlusion" / "occlusion_25.png"
    ),

    "PARTIAL_OCCLUSION_50": (
        BASE_DIR / "partial_occlusion" / "occlusion_50.png"
    ),

    "PARTIAL_OCCLUSION_75": (
        BASE_DIR / "partial_occlusion" / "occlusion_75.png"
    ),

    "REDUCED_LIGHTING": (
        CAMERA_DIR / "results" / "lighting_reduced"
        / "obstacle_scene.png"
    ),

    "BRIGHT_LIGHTING": (
        CAMERA_DIR / "results" / "lighting_bright"
        / "obstacle_scene.png"
    ),
}


def load_image(path):
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    return image


def detect_red(hsv):
    """Use the original red thresholds and estimator morphology."""

    red_low = estimator.detect_object(
        hsv,
        estimator.RED_LOW_LOWER,
        estimator.RED_LOW_UPPER,
    )

    red_high = estimator.detect_object(
        hsv,
        estimator.RED_HIGH_LOWER,
        estimator.RED_HIGH_UPPER,
    )

    if red_low and red_high:
        return (
            red_low
            if red_low["area"] >= red_high["area"]
            else red_high
        )

    return red_low or red_high


def detect_objects(image, apply_blur):
    """Detect obstacles using the original estimator."""

    processed = image.copy()

    if apply_blur:
        processed = cv2.GaussianBlur(
            processed,
            BLUR_KERNEL,
            0,
        )

    hsv = cv2.cvtColor(
        processed,
        cv2.COLOR_BGR2HSV,
    )

    red = detect_red(hsv)

    blue = estimator.detect_object(
        hsv,
        estimator.BLUE_LOWER,
        estimator.BLUE_UPPER,
    )

    return {
        "RED CUBE": red,
        "BLUE CYLINDER": blue,
    }


def calculate_measurement(name, detection, image):
    """Calculate distance and bearing using the original models."""

    if detection is None:
        return {
            "status": "NOT_DETECTED",
            "distance": None,
            "bearing": None,
            "box": None,
        }

    height, width = image.shape[:2]

    truncated = estimator.detect_boundary_truncation(
        detection,
        width,
        height,
    )

    box = (
        detection["x"],
        detection["y"],
        detection["width"],
        detection["height"],
    )

    if truncated:
        return {
            "status": "TRUNCATED",
            "distance": None,
            "bearing": None,
            "box": box,
        }

    pixel_width = detection["width"]

    if name == "BLUE CYLINDER":

        left_edge = detection["x"]
        right_edge = left_edge + pixel_width

        distance, bearing = estimator.estimate_cylinder_range(
            estimator.FX,
            estimator.CX,
            left_edge,
            right_edge,
            estimator.BLUE_CYLINDER_RADIUS,
        )

        return {
            "status": "VALID",
            "distance": distance,
            "bearing": bearing,
            "box": box,
        }

    distance = estimator.estimate_distance(
        estimator.FX,
        estimator.OBJECT_DIMENSIONS[name],
        pixel_width,
    )

    return {
        "status": "VALID",
        "distance": distance,
        "bearing": None,
        "box": box,
    }


def calculate_difference(no_blur, with_blur):
    """Compare distance estimates between preprocessing methods."""

    if (
        no_blur["distance"] is None
        or with_blur["distance"] is None
    ):
        return None, None

    difference = abs(
        with_blur["distance"] - no_blur["distance"]
    )

    percentage = (
        difference / no_blur["distance"]
    ) * 100

    return difference, percentage


def main():

    print("=" * 75)
    print("AUTOMOU M5.4 DISTANCE-ESTIMATION BLUR VALIDATION")
    print("=" * 75)

    results = []

    for condition, image_path in CONDITIONS.items():

        print(f"\n===== {condition} =====")

        if not image_path.exists():
            print(f"SKIPPED: Missing image: {image_path}")
            continue

        image = load_image(image_path)

        print(
            f"Image dimensions: "
            f"{image.shape[1]}x{image.shape[0]}"
        )

        no_blur_detections = detect_objects(
            image,
            apply_blur=False,
        )

        blur_detections = detect_objects(
            image,
            apply_blur=True,
        )

        for name in ("RED CUBE", "BLUE CYLINDER"):

            no_blur = calculate_measurement(
                name,
                no_blur_detections[name],
                image,
            )

            with_blur = calculate_measurement(
                name,
                blur_detections[name],
                image,
            )

            range_difference, percentage_difference = (
                calculate_difference(
                    no_blur,
                    with_blur,
                )
            )

            print(f"\n{name}")

            print(
                f"  No blur: "
                f"{no_blur['status']}"
            )

            print(
                f"  3x3 blur: "
                f"{with_blur['status']}"
            )

            if no_blur["distance"] is not None:
                print(
                    f"  No-blur range: "
                    f"{no_blur['distance']:.3f} m"
                )

            if with_blur["distance"] is not None:
                print(
                    f"  Blurred range: "
                    f"{with_blur['distance']:.3f} m"
                )

            if range_difference is not None:
                print(
                    f"  Range difference: "
                    f"{range_difference:.4f} m"
                )

                print(
                    f"  Percentage difference: "
                    f"{percentage_difference:.3f}%"
                )

            if no_blur["bearing"] is not None:
                print(
                    f"  No-blur bearing: "
                    f"{no_blur['bearing']:.2f} degrees"
                )

            if with_blur["bearing"] is not None:
                print(
                    f"  Blurred bearing: "
                    f"{with_blur['bearing']:.2f} degrees"
                )

            if (
                no_blur["status"] == "VALID"
                and with_blur["status"] == "VALID"
            ):
                status = "BOTH_VALID"

            elif (
                no_blur["status"] == "NOT_DETECTED"
                and with_blur["status"] == "VALID"
            ):
                status = "BLUR_RECOVERED"

            elif (
                no_blur["status"] == "VALID"
                and with_blur["status"] == "NOT_DETECTED"
            ):
                status = "BLUR_LOST"

            elif (
                no_blur["status"] == "TRUNCATED"
                or with_blur["status"] == "TRUNCATED"
            ):
                status = "TRUNCATED"

            elif (
                no_blur["status"] == "NOT_DETECTED"
                and with_blur["status"] == "NOT_DETECTED"
            ):
                status = "BOTH_MISSED"

            else:
                status = "OTHER"

            results.append({
                "condition": condition,
                "object": name,

                "no_blur_status": no_blur["status"],
                "blur_status": with_blur["status"],

                "no_blur_box": str(no_blur["box"]),
                "blur_box": str(with_blur["box"]),

                "no_blur_distance_m": (
                    no_blur["distance"]
                    if no_blur["distance"] is not None
                    else ""
                ),

                "blur_distance_m": (
                    with_blur["distance"]
                    if with_blur["distance"] is not None
                    else ""
                ),

                "no_blur_bearing_deg": (
                    no_blur["bearing"]
                    if no_blur["bearing"] is not None
                    else ""
                ),

                "blur_bearing_deg": (
                    with_blur["bearing"]
                    if with_blur["bearing"] is not None
                    else ""
                ),

                "range_difference_m": (
                    range_difference
                    if range_difference is not None
                    else ""
                ),

                "range_difference_percent": (
                    percentage_difference
                    if percentage_difference is not None
                    else ""
                ),

                "status": status,
            })

            print(f"  Result: {status}")

    # ========================================================
    # SAVE CSV
    # ========================================================

    csv_path = OUTPUT_DIR / "distance_accuracy_results.csv"

    fieldnames = list(results[0].keys()) if results else []

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    # ========================================================
    # SUMMARY
    # ========================================================

    valid_results = [
        row for row in results
        if row["status"] == "BOTH_VALID"
    ]

    recovered = sum(
        row["status"] == "BLUR_RECOVERED"
        for row in results
    )

    lost = sum(
        row["status"] == "BLUR_LOST"
        for row in results
    )

    truncated = sum(
        row["status"] == "TRUNCATED"
        for row in results
    )

    missed = sum(
        row["status"] == "BOTH_MISSED"
        for row in results
    )

    print("\n" + "=" * 75)
    print("DISTANCE-ESTIMATION VALIDATION SUMMARY")
    print("=" * 75)

    print(f"Total evaluations: {len(results)}")
    print(f"Both methods produced valid estimates: {len(valid_results)}")
    print(f"Blur recovered detections: {recovered}")
    print(f"Blur lost detections: {lost}")
    print(f"Truncated detections: {truncated}")
    print(f"Both methods missed detections: {missed}")

    if valid_results:

        differences = [
            row["range_difference_m"]
            for row in valid_results
            if row["range_difference_m"] != ""
        ]

        percentages = [
            row["range_difference_percent"]
            for row in valid_results
            if row["range_difference_percent"] != ""
        ]

        if differences:
            print(
                f"Mean absolute range difference: "
                f"{sum(differences) / len(differences):.4f} m"
            )

            print(
                f"Maximum range difference: "
                f"{max(differences):.4f} m"
            )

        if percentages:
            print(
                f"Mean percentage difference: "
                f"{sum(percentages) / len(percentages):.3f}%"
            )

            print(
                f"Maximum percentage difference: "
                f"{max(percentages):.3f}%"
            )

    print(f"\nCSV report: {csv_path}")

    print("\n===== VALIDATION COMPLETE =====")


if __name__ == "__main__":
    main()

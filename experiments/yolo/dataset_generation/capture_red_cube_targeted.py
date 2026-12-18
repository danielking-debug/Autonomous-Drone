import argparse
import importlib.util
import json
import re
import sys

from collections import Counter
from pathlib import Path

import capture_dataset


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

MANIFEST_PATH = SCRIPT_DIR / "red_cube_targeted_manifest.json"

OUTPUT_DIR = SCRIPT_DIR / "staging_red_cube_targeted"

EXPECTED_COUNTS = {
    "right_edge": 8,
    "left_edge": 4,
    "tall_narrow": 6,
    "vertical_edge": 6,
}

PROJECTION_FIELDS = [
    "raw_left",
    "raw_top",
    "raw_right",
    "raw_bottom",
    "left",
    "top",
    "right",
    "bottom",
    "width",
    "height",
    "aspect",
]

PROJECTION_TOLERANCE = 0.01

MIN_RED_WIDTH = 8.0
MIN_RED_HEIGHT = 8.0

IMAGE_WIDTH = capture_dataset.label_generator.WIDTH
IMAGE_HEIGHT = capture_dataset.label_generator.HEIGHT


# ============================================================
# LOAD PLANNER FOR INDEPENDENT PROJECTION VERIFICATION
# ============================================================

def load_planner():

    planner_path = SCRIPT_DIR / "plan_red_cube_targeted.py"

    spec = importlib.util.spec_from_file_location(
        "targeted_planner",
        planner_path,
    )

    if spec is None or spec.loader is None:

        raise RuntimeError(
            "Could not load targeted viewpoint planner."
        )

    planner = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(planner)

    return planner


# ============================================================
# MANIFEST VALIDATION
# ============================================================

def load_and_validate_manifest():

    if not MANIFEST_PATH.is_file():

        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = json.loads(
        MANIFEST_PATH.read_text()
    )

    if not isinstance(manifest, list):

        raise RuntimeError(
            "Manifest must contain a list of viewpoints."
        )

    if len(manifest) != 24:

        raise RuntimeError(
            f"Expected 24 viewpoints, found {len(manifest)}."
        )

    names = set()
    poses = set()

    category_counts = Counter()

    planner = load_planner()

    errors = []

    for index, item in enumerate(manifest, 1):

        required = [
            "name",
            "category",
            "position",
            "yaw",
            "quaternion",
        ] + PROJECTION_FIELDS

        missing = [
            key for key in required
            if key not in item
        ]

        if missing:

            errors.append(
                f"Entry {index}: missing fields {missing}"
            )

            continue

        name = item["name"]

        category = item["category"]

        position = item["position"]

        quaternion = item["quaternion"]

        if not isinstance(name, str) or not name:

            errors.append(
                f"Entry {index}: invalid name."
            )

            continue

        if not re.fullmatch(
            r"[A-Za-z0-9_-]+",
            name,
        ):

            errors.append(
                f"Entry {index}: unsafe sample name {name!r}."
            )

            continue

        if name in names:

            errors.append(
                f"Entry {index}: duplicate name {name}."
            )

        names.add(name)

        if category not in EXPECTED_COUNTS:

            errors.append(
                f"Entry {index}: unknown category {category}."
            )

            continue

        category_counts[category] += 1

        if len(position) != 3 or len(quaternion) != 4:

            errors.append(
                f"Entry {index}: invalid position or quaternion."
            )

            continue

        x, y, z = map(float, position)

        yaw = float(item["yaw"])

        quaternion = list(map(float, quaternion))

        pose_key = (
            round(x, 6),
            round(y, 6),
            round(z, 6),
            *(round(value, 6) for value in quaternion),
        )

        if pose_key in poses:

            errors.append(
                f"Entry {index}: duplicate complete pose."
            )

        poses.add(pose_key)

        quaternion_norm = sum(
            value * value
            for value in quaternion
        ) ** 0.5

        if abs(quaternion_norm - 1.0) > 1e-5:

            errors.append(
                f"Entry {index}: quaternion is not normalized."
            )

        # Verify the quaternion represents the stored yaw.
        quaternion_yaw = planner.math.degrees(
            planner.math.atan2(
                2.0 * (
                    quaternion[3] * quaternion[2]
                    + quaternion[0] * quaternion[1]
                ),
                1.0 - 2.0 * (
                    quaternion[1] ** 2
                    + quaternion[2] ** 2
                ),
            )
        )

        yaw_difference = abs(
            (quaternion_yaw - yaw + 180.0) % 360.0 - 180.0
        )

        if yaw_difference > 0.01:

            errors.append(
                f"Entry {index}: quaternion/yaw mismatch "
                f"({yaw_difference:.5f} degrees)."
            )

        # Recalculate using the actual altitude.
        planner.DRONE_Z = z

        regenerated = planner.inspect_view(
            x,
            y,
            yaw,
        )

        for field in PROJECTION_FIELDS:

            difference = abs(
                float(item[field])
                - float(regenerated[field])
            )

            if difference > PROJECTION_TOLERANCE:

                errors.append(
                    f"Entry {index}: projection mismatch "
                    f"for {field}: {difference:.5f}px."
                )

        if (
            item["width"] <= 0
            or item["height"] <= 0
        ):

            errors.append(
                f"Entry {index}: invalid projected dimensions."
            )

    if category_counts != Counter(EXPECTED_COUNTS):

        errors.append(
            f"Category counts incorrect: {dict(category_counts)}"
        )

    if len(names) != 24:

        errors.append(
            f"Expected 24 unique names, found {len(names)}."
        )

    if len(poses) != 24:

        errors.append(
            f"Expected 24 unique poses, found {len(poses)}."
        )

    if errors:

        print("\nMANIFEST VALIDATION ERRORS:")

        for error in errors:

            print("ERROR:", error)

        raise RuntimeError(
            "Manifest validation failed. Capture aborted."
        )

    return manifest


# ============================================================
# RED-CUBE LABEL VALIDATION
# ============================================================

def validate_red_cube_labels(label_lines):

    red_box = None

    for line in label_lines:

        values = line.split()

        if len(values) != 5:

            raise RuntimeError(
                f"Malformed YOLO annotation: {line!r}"
            )

        class_id = int(values[0])

        coordinates = list(
            map(float, values[1:])
        )

        center_x, center_y, width, height = coordinates

        if class_id != 0:

            continue

        if red_box is not None:

            raise RuntimeError(
                "Multiple red-cube annotations found."
            )

        if not all(
            0.0 <= value <= 1.0
            for value in coordinates
        ):

            raise RuntimeError(
                "Red-cube annotation contains invalid values."
            )

        if width <= 0 or height <= 0:

            raise RuntimeError(
                "Red-cube annotation has zero area."
            )

        pixel_width = width * IMAGE_WIDTH

        pixel_height = height * IMAGE_HEIGHT

        if pixel_width < MIN_RED_WIDTH:

            raise RuntimeError(
                f"Red cube too narrow: {pixel_width:.2f}px."
            )

        if pixel_height < MIN_RED_HEIGHT:

            raise RuntimeError(
                f"Red cube too short: {pixel_height:.2f}px."
            )

        left = center_x - width / 2.0
        right = center_x + width / 2.0

        top = center_y - height / 2.0
        bottom = center_y + height / 2.0

        tolerance = 1e-6

        if (
            left < -tolerance
            or right > 1.0 + tolerance
            or top < -tolerance
            or bottom > 1.0 + tolerance
        ):

            raise RuntimeError(
                "Red-cube bounding box exceeds image boundaries."
            )

        red_box = {
            "width": pixel_width,
            "height": pixel_height,
            "center_x": center_x * IMAGE_WIDTH,
            "center_y": center_y * IMAGE_HEIGHT,
        }

    if red_box is None:

        raise RuntimeError(
            "Red cube was not labelled."
        )

    return red_box


# ============================================================
# RESUMABLE CAPTURE VALIDATION
# ============================================================

def targeted_sample_is_complete(name):

    original_complete = (
        capture_dataset.original_sample_is_complete(name)
    )

    if not original_complete:

        return False

    label_path = OUTPUT_DIR / "labels" / f"{name}.txt"

    try:

        label_lines = [
            line.strip()
            for line in label_path.read_text().splitlines()
            if line.strip()
        ]

        validate_red_cube_labels(label_lines)

        return True

    except Exception:

        return False


# ============================================================
# VALIDATED SAVE FUNCTION
# ============================================================

def targeted_save_sample(
    name,
    image,
    actual_pose,
    requested_pose,
):

    label_lines, _, _ = (
        capture_dataset.generate_labels(
            image,
            actual_pose,
            name,
        )
    )

    result = validate_red_cube_labels(label_lines)

    print("\nRED-CUBE VALIDATION: PASSED")

    print(
        f"Bounding box: "
        f"{result['width']:.1f} x "
        f"{result['height']:.1f}px"
    )

    print(
        f"Centre: "
        f"({result['center_x']:.1f}, "
        f"{result['center_y']:.1f})"
    )

    manifest_entry = MANIFEST_BY_NAME[name]

    enriched_request = dict(requested_pose)

    enriched_request["category"] = (
        manifest_entry["category"]
    )

    enriched_request["yaw_degrees"] = (
        manifest_entry["yaw"]
    )

    enriched_request["planned_projection"] = {
        field: manifest_entry[field]
        for field in PROJECTION_FIELDS
    }

    # The original save function generates and saves
    # the image, labels, annotated image and metadata.
    capture_dataset.original_save_sample(
        name,
        image,
        actual_pose,
        enriched_request,
    )


# ============================================================
# DRY-RUN REPORT
# ============================================================

def print_dry_run(manifest):

    counts = Counter(
        item["category"]
        for item in manifest
    )

    print("\n========== TARGETED CAPTURE DRY-RUN ==========")

    print("Manifest:", MANIFEST_PATH)

    print("Output:", OUTPUT_DIR)

    print("Total viewpoints:", len(manifest))

    print("\nCategory distribution:")

    for category, expected in EXPECTED_COUNTS.items():

        print(
            f"  {category:14s} "
            f"{counts[category]}/{expected}"
        )

    print("\nPlanned viewpoints:")

    for index, item in enumerate(manifest, 1):

        x, y, z = item["position"]

        print(
            f"{index:02d}. "
            f"{item['name']:35s} "
            f"{item['category']:14s} "
            f"XYZ=({x:.2f}, {y:.2f}, {z:.3f}) "
            f"yaw={item['yaw']:.2f}°"
        )

    existing = OUTPUT_DIR.exists()

    print("\nOutput directory exists:", existing)

    if existing:

        completed = sum(
            targeted_sample_is_complete(item["name"])
            for item in manifest
        )

        print(
            "Already complete:",
            completed,
            "/",
            len(manifest),
        )

    print("\nManifest validation: PASSED")

    print("Projection verification: PASSED")

    print("No Gazebo movement performed.")

    print("No images captured.")

    print("\nDRY-RUN: PASSED")


# ============================================================
# CAPTURE EXECUTION
# ============================================================

def run_capture(manifest):

    global MANIFEST_BY_NAME

    MANIFEST_BY_NAME = {
        item["name"]: item
        for item in manifest
    }

    # Configure the existing capture pipeline.
    capture_dataset.CAPTURE_POSITIONS = [

        {
            "name": item["name"],
            "position": item["position"],
            "quaternion": item["quaternion"],
        }

        for item in manifest

    ]

    capture_dataset.OUTPUT_DIR = OUTPUT_DIR

    capture_dataset.IMAGE_DIR = OUTPUT_DIR / "images"

    capture_dataset.LABEL_DIR = OUTPUT_DIR / "labels"

    capture_dataset.ANNOTATED_DIR = OUTPUT_DIR / "annotated"

    capture_dataset.METADATA_DIR = OUTPUT_DIR / "metadata"

    # Preserve original functions.
    capture_dataset.original_save_sample = (
        capture_dataset.save_sample
    )

    capture_dataset.original_sample_is_complete = (
        capture_dataset.sample_is_complete
    )

    # Install targeted validation.
    capture_dataset.save_sample = targeted_save_sample

    capture_dataset.sample_is_complete = (
        targeted_sample_is_complete
    )

    try:

        print("\n========== TARGETED CAPTURE ==========")

        print("Drone must remain DISARMED.")

        print("Output:", OUTPUT_DIR)

        capture_dataset.main()

    finally:

        capture_dataset.save_sample = (
            capture_dataset.original_save_sample
        )

        capture_dataset.sample_is_complete = (
            capture_dataset.original_sample_is_complete
        )

        del capture_dataset.original_save_sample

        del capture_dataset.original_sample_is_complete

        print("\nCapture pipeline functions restored.")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Capture targeted red-cube viewpoints."
    )

    parser.add_argument(
        "--capture",
        action="store_true",
        help="Execute Gazebo captures. Without this flag, dry-run only.",
    )

    args = parser.parse_args()

    print("\n==========================================")

    print(" AUTOMOU TARGETED RED-CUBE CAPTURE")

    print("==========================================")

    manifest = load_and_validate_manifest()

    print_dry_run(manifest)

    if not args.capture:

        print(
            "\nDry-run only. "
            "Use --capture to execute the experiment."
        )

        return

    run_capture(manifest)


if __name__ == "__main__":

    main()

import argparse
import json
import math
import re

from collections import Counter
from pathlib import Path

import capture_dataset


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

MANIFEST_PATH = (
    SCRIPT_DIR / "red_cube_scale_manifest.json"
)

OUTPUT_DIR = (
    SCRIPT_DIR / "staging_red_cube_scale"
)

EXPECTED_BANDS = {
    "250-300": 6,
    "300-350": 6,
    "350-400": 6,
    "400-450": 6,
    "450-500": 6,
}

D_POSITION = (2.75, -3.4375, -0.013)

D_EXCLUSION_DISTANCE = 0.35

IMAGE_WIDTH = capture_dataset.label_generator.WIDTH
IMAGE_HEIGHT = capture_dataset.label_generator.HEIGHT

MIN_RED_WIDTH = 8.0
MIN_RED_HEIGHT = 8.0

# Allow small differences caused by Gazebo pose tolerances.
DIMENSION_TOLERANCE = 0.05
CENTER_TOLERANCE_PX = 20.0
MIN_DIMENSION_TOLERANCE_PX = 15.0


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
            "Manifest must contain a list."
        )

    if len(manifest) != 30:

        raise RuntimeError(
            f"Expected 30 viewpoints, found {len(manifest)}."
        )

    required_fields = [
        "name",
        "position",
        "quaternion",
        "yaw",
        "width",
        "height",
        "center_x",
        "center_y",
        "height_band",
    ]

    names = set()
    poses = set()

    band_counts = Counter()

    errors = []

    for index, item in enumerate(manifest, start=1):

        missing = [
            field
            for field in required_fields
            if field not in item
        ]

        if missing:

            errors.append(
                f"Entry {index}: missing fields {missing}"
            )

            continue

        name = item["name"]

        if not isinstance(name, str):

            errors.append(
                f"Entry {index}: invalid name."
            )

            continue

        if not re.fullmatch(
            r"scale_h\d+_\d+",
            name,
        ):

            errors.append(
                f"Entry {index}: unsafe name {name!r}."
            )

            continue

        if name in names:

            errors.append(
                f"Entry {index}: duplicate name {name}."
            )

        names.add(name)

        band = item["height_band"]

        if band not in EXPECTED_BANDS:

            errors.append(
                f"Entry {index}: unknown height band {band}."
            )

            continue

        band_counts[band] += 1

        try:

            position = list(
                map(float, item["position"])
            )

            quaternion = list(
                map(float, item["quaternion"])
            )

            yaw = float(item["yaw"])

            width = float(item["width"])

            height = float(item["height"])

            center_x = float(item["center_x"])

            center_y = float(item["center_y"])

        except (TypeError, ValueError):

            errors.append(
                f"Entry {index}: non-numeric pose or projection."
            )

            continue

        if len(position) != 3 or len(quaternion) != 4:

            errors.append(
                f"Entry {index}: invalid pose dimensions."
            )

            continue

        values = (
            position
            + quaternion
            + [
                yaw,
                width,
                height,
                center_x,
                center_y,
            ]
        )

        if not all(math.isfinite(v) for v in values):

            errors.append(
                f"Entry {index}: non-finite values."
            )

            continue

        quaternion_norm = math.sqrt(
            sum(value * value for value in quaternion)
        )

        if abs(quaternion_norm - 1.0) > 1e-5:

            errors.append(
                f"Entry {index}: quaternion not normalized."
            )

        qx, qy, qz, qw = quaternion

        quaternion_yaw = math.degrees(
            math.atan2(
                2.0 * (qw * qz + qx * qy),
                1.0 - 2.0 * (qy * qy + qz * qz),
            )
        )

        yaw_difference = abs(
            (quaternion_yaw - yaw + 180.0) % 360.0 - 180.0
        )

        if yaw_difference > 0.01:

            errors.append(
                f"Entry {index}: yaw/quaternion mismatch."
            )

        pose_key = (
            *(round(value, 6) for value in position),
            *(round(value, 6) for value in quaternion),
        )

        if pose_key in poses:

            errors.append(
                f"Entry {index}: duplicate pose."
            )

        poses.add(pose_key)

        distance_from_d = math.dist(
            position,
            D_POSITION,
        )

        if distance_from_d <= D_EXCLUSION_DISTANCE:

            errors.append(
                f"Entry {index}: too close to diagnostic D."
            )

        if width <= 0 or height <= 0:

            errors.append(
                f"Entry {index}: invalid projected dimensions."
            )

        if not 250 <= height < 500:

            errors.append(
                f"Entry {index}: projected height outside experiment."
            )

        low, high = map(int, band.split("-"))

        if not low <= height < high:

            errors.append(
                f"Entry {index}: projected height "
                f"{height:.2f}px outside band {band}."
            )

        if (
            center_x - width / 2 < 0
            or center_x + width / 2 > IMAGE_WIDTH
            or center_y - height / 2 < 0
            or center_y + height / 2 > IMAGE_HEIGHT
        ):

            errors.append(
                f"Entry {index}: projected box outside image."
            )

    if band_counts != Counter(EXPECTED_BANDS):

        errors.append(
            f"Incorrect band counts: {dict(band_counts)}"
        )

    if len(names) != 30:

        errors.append(
            f"Expected 30 unique names, found {len(names)}."
        )

    if len(poses) != 30:

        errors.append(
            f"Expected 30 unique poses, found {len(poses)}."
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

def validate_red_cube_labels(label_lines, manifest_entry):

    red_box = None

    for line in label_lines:

        values = line.split()

        if len(values) != 5:

            raise RuntimeError(
                f"Malformed YOLO annotation: {line!r}"
            )

        try:

            class_id = int(values[0])

            coordinates = list(
                map(float, values[1:])
            )

        except ValueError as exc:

            raise RuntimeError(
                f"Invalid annotation: {line!r}"
            ) from exc

        if not all(
            math.isfinite(value)
            for value in coordinates
        ):

            raise RuntimeError(
                "Annotation contains non-finite values."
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
                "Red-cube annotation has invalid coordinates."
            )

        if width <= 0 or height <= 0:

            raise RuntimeError(
                "Red-cube annotation has zero area."
            )

        pixel_width = width * IMAGE_WIDTH
        pixel_height = height * IMAGE_HEIGHT

        pixel_center_x = center_x * IMAGE_WIDTH
        pixel_center_y = center_y * IMAGE_HEIGHT

        if pixel_width < MIN_RED_WIDTH:

            raise RuntimeError(
                f"Red cube too narrow: {pixel_width:.2f}px."
            )

        if pixel_height < MIN_RED_HEIGHT:

            raise RuntimeError(
                f"Red cube too short: {pixel_height:.2f}px."
            )

        left = center_x - width / 2
        right = center_x + width / 2

        top = center_y - height / 2
        bottom = center_y + height / 2

        tolerance = 1e-6

        if (
            left < -tolerance
            or right > 1.0 + tolerance
            or top < -tolerance
            or bottom > 1.0 + tolerance
        ):

            raise RuntimeError(
                "Red-cube box exceeds image boundaries."
            )

        red_box = {
            "width": pixel_width,
            "height": pixel_height,
            "center_x": pixel_center_x,
            "center_y": pixel_center_y,
        }

    if red_box is None:

        raise RuntimeError(
            "Red cube was not labelled."
        )

    # Compare actual projected label with planned projection.
    planned = manifest_entry

    comparisons = {
        "width": (
            red_box["width"],
            float(planned["width"]),
        ),
        "height": (
            red_box["height"],
            float(planned["height"]),
        ),
    }

    for field, (actual, expected) in comparisons.items():

        allowed = max(
            MIN_DIMENSION_TOLERANCE_PX,
            expected * DIMENSION_TOLERANCE,
        )

        difference = abs(actual - expected)

        if difference > allowed:

            raise RuntimeError(
                f"{field} mismatch: actual={actual:.1f}px, "
                f"planned={expected:.1f}px, "
                f"allowed={allowed:.1f}px."
            )

    for field in ("center_x", "center_y"):

        actual = red_box[field]

        expected = float(planned[field])

        difference = abs(actual - expected)

        if difference > CENTER_TOLERANCE_PX:

            raise RuntimeError(
                f"{field} mismatch: actual={actual:.1f}px, "
                f"planned={expected:.1f}px."
            )

    return red_box


# ============================================================
# RESUMABLE CAPTURE VALIDATION
# ============================================================

def scale_sample_is_complete(name):

    if not capture_dataset.original_sample_is_complete(name):

        return False

    label_path = OUTPUT_DIR / "labels" / f"{name}.txt"

    try:

        label_lines = [
            line.strip()
            for line in label_path.read_text().splitlines()
            if line.strip()
        ]

        validate_red_cube_labels(
            label_lines,
            MANIFEST_BY_NAME[name],
        )

        return True

    except Exception:

        return False


# ============================================================
# VALIDATED SAVE FUNCTION
# ============================================================

def scale_save_sample(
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

    manifest_entry = MANIFEST_BY_NAME[name]

    result = validate_red_cube_labels(
        label_lines,
        manifest_entry,
    )

    print("\nRED-CUBE SCALE VALIDATION: PASSED")

    print(
        f"Actual bounding box: "
        f"{result['width']:.1f} x "
        f"{result['height']:.1f}px"
    )

    print(
        f"Planned bounding box: "
        f"{manifest_entry['width']:.1f} x "
        f"{manifest_entry['height']:.1f}px"
    )

    print(
        f"Image centre: "
        f"({result['center_x']:.1f}, "
        f"{result['center_y']:.1f})"
    )

    enriched_request = dict(requested_pose)

    enriched_request["height_band"] = (
        manifest_entry["height_band"]
    )

    enriched_request["planned_projection"] = {
        field: manifest_entry[field]
        for field in (
            "width",
            "height",
            "center_x",
            "center_y",
            "yaw",
            "azimuth",
            "yaw_offset",
        )
    }

    capture_dataset.original_save_sample(
        name,
        image,
        actual_pose,
        enriched_request,
    )


# ============================================================
# PILOT SELECTION
# ============================================================

def select_pilot(manifest):

    selected = []

    for band in EXPECTED_BANDS:

        candidates = [
            item
            for item in manifest
            if item["height_band"] == band
        ]

        if not candidates:

            raise RuntimeError(
                f"No samples found for band {band}."
            )

        selected.append(candidates[0])

    return selected


# ============================================================
# DRY-RUN REPORT
# ============================================================

def print_dry_run(manifest):

    print("\n========== SCALE CAPTURE PLAN ==========")

    print("Manifest:", MANIFEST_PATH)

    print("Output:", OUTPUT_DIR)

    print("Total viewpoints:", len(manifest))

    print("\nHeight-band distribution:")

    for band, expected in EXPECTED_BANDS.items():

        items = [
            item
            for item in manifest
            if item["height_band"] == band
        ]

        print(
            f"  {band}px: {len(items)}/{expected}"
        )

    print("\nSelected viewpoints:")

    for item in manifest:

        print(
            f"  {item['name']} | "
            f"band={item['height_band']} | "
            f"height={item['height']:.1f}px | "
            f"width={item['width']:.1f}px | "
            f"yaw={item['yaw']:.1f}°"
        )


# ============================================================
# RUN CAPTURE
# ============================================================

def run_capture(manifest):

    global MANIFEST_BY_NAME

    MANIFEST_BY_NAME = {
        item["name"]: item
        for item in manifest
    }

    capture_dataset.CAPTURE_POSITIONS = [
        {
            "name": item["name"],
            "position": item["position"],
            "quaternion": item["quaternion"],
        }
        for item in manifest
    ]

    # Preserve original configuration.
    original_output_dir = capture_dataset.OUTPUT_DIR
    original_image_dir = capture_dataset.IMAGE_DIR
    original_label_dir = capture_dataset.LABEL_DIR
    original_annotated_dir = capture_dataset.ANNOTATED_DIR
    original_metadata_dir = capture_dataset.METADATA_DIR

    original_save = capture_dataset.save_sample
    original_complete = capture_dataset.sample_is_complete

    capture_dataset.OUTPUT_DIR = OUTPUT_DIR
    capture_dataset.IMAGE_DIR = OUTPUT_DIR / "images"
    capture_dataset.LABEL_DIR = OUTPUT_DIR / "labels"
    capture_dataset.ANNOTATED_DIR = OUTPUT_DIR / "annotated"
    capture_dataset.METADATA_DIR = OUTPUT_DIR / "metadata"

    capture_dataset.original_save_sample = original_save
    capture_dataset.original_sample_is_complete = original_complete

    capture_dataset.save_sample = scale_save_sample
    capture_dataset.sample_is_complete = scale_sample_is_complete

    try:

        print("\n========== SCALE DATASET CAPTURE ==========")

        print("Drone must remain DISARMED.")

        print("Output:", OUTPUT_DIR)

        capture_dataset.main()

    finally:

        capture_dataset.save_sample = original_save
        capture_dataset.sample_is_complete = original_complete

        capture_dataset.OUTPUT_DIR = original_output_dir
        capture_dataset.IMAGE_DIR = original_image_dir
        capture_dataset.LABEL_DIR = original_label_dir
        capture_dataset.ANNOTATED_DIR = original_annotated_dir
        capture_dataset.METADATA_DIR = original_metadata_dir

        del capture_dataset.original_save_sample
        del capture_dataset.original_sample_is_complete

        print("\nCapture pipeline configuration restored.")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Capture red-cube scale-diversity dataset."
    )

    parser.add_argument(
        "--capture",
        action="store_true",
        help="Execute Gazebo capture.",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Capture one viewpoint from each scale band.",
    )

    args = parser.parse_args()

    print("\n==========================================")

    print(" AUTOMOU RED-CUBE SCALE CAPTURE")

    print("==========================================")

    manifest = load_and_validate_manifest()

    print("\nManifest validation: PASSED")

    if args.pilot:

        manifest = select_pilot(manifest)

        print("\nPilot mode: one sample per height band.")

    print_dry_run(manifest)

    if not args.capture:

        print("\nDry-run only.")

        print("No Gazebo model movement.")

        print("No images captured.")

        return

    run_capture(manifest)


if __name__ == "__main__":

    main()

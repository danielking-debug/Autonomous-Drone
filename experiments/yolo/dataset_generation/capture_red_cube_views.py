import math
from itertools import product
from pathlib import Path

import capture_dataset


# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = SCRIPT_DIR / "staging_red_cube"

Z = -0.013

RED_CUBE_CENTER = (4.0, -5.0, 0.5)

CAMERA_OFFSET = (0.12, 0.03, 0.242)

# Use positions belonging to the original training region.
# Do not use validation or test positions.

X_POSITIONS = [
    0.75,
    1.5,
    2.25,
    3.0,
]

Y_POSITIONS = [
    -0.75,
    0.25,
    1.25,
    2.25,
]

# Angular offsets around the calculated target yaw.

YAW_OFFSETS = [
    -10.0,
    0.0,
    10.0,
]

# Initial experiment settings.

PILOT_MODE = False

MIN_RED_WIDTH = 20.0

MIN_RED_HEIGHT = 20.0


# ============================================================
# TARGET YAW CALCULATION
# ============================================================

def calculate_target_yaw(x, y):

    """
    Calculate the yaw required to point the camera
    towards the red cube.

    The camera mounting offset rotates with the drone.
    An iterative calculation accounts for this.
    """

    cube_x, cube_y, _ = RED_CUBE_CENTER

    # Initial estimate using the drone position.
    yaw = math.atan2(
        cube_y - y,
        cube_x - x,
    )

    # Refine the yaw using the rotated camera offset.
    for _ in range(20):

        offset_x = (
            CAMERA_OFFSET[0] * math.cos(yaw)
            - CAMERA_OFFSET[1] * math.sin(yaw)
        )

        offset_y = (
            CAMERA_OFFSET[0] * math.sin(yaw)
            + CAMERA_OFFSET[1] * math.cos(yaw)
        )

        camera_x = x + offset_x
        camera_y = y + offset_y

        yaw = math.atan2(
            cube_y - camera_y,
            cube_x - camera_x,
        )

    return math.degrees(yaw)


# ============================================================
# QUATERNION GENERATION
# ============================================================

def yaw_quaternion(degrees):

    yaw = math.radians(degrees)

    return [
        0.0,
        0.0,
        math.sin(yaw / 2.0),
        math.cos(yaw / 2.0),
    ]


# ============================================================
# VIEWPOINT GENERATION
# ============================================================

def generate_capture_positions():

    positions = []

    combinations = product(
        enumerate(X_POSITIONS),
        enumerate(Y_POSITIONS),
        YAW_OFFSETS,
    )

    for (x_index, x), (y_index, y), offset in combinations:

        target_yaw = calculate_target_yaw(x, y)

        actual_yaw = target_yaw + offset

        if offset < 0:
            offset_tag = f"m{abs(int(offset))}"

        elif offset > 0:
            offset_tag = f"p{int(offset)}"

        else:
            offset_tag = "zero"

        name = (
            f"redview_x{x_index:02d}_"
            f"y{y_index:02d}_"
            f"offset_{offset_tag}"
        )

        positions.append({

            "name": name,

            "position": [
                x,
                y,
                Z,
            ],

            "quaternion": yaw_quaternion(actual_yaw),

            "target_yaw": target_yaw,

            "actual_yaw": actual_yaw,

            "offset": offset,

        })

    return positions


ALL_CAPTURE_POSITIONS = generate_capture_positions()

assert len(ALL_CAPTURE_POSITIONS) == 48

assert len({
    item["name"]
    for item in ALL_CAPTURE_POSITIONS
}) == 48


# ============================================================
# PILOT SELECTION
# ============================================================

def select_pilot_positions(all_positions):

    """
    Select three orientations at one position,
    followed by two additional spatial viewpoints.

    Selection uses names and coordinates rather than
    hard-coded list indices.
    """

    selected = []

    def find_view(x_index, y_index, offset):

        offset_tag = (
            f"m{abs(int(offset))}"
            if offset < 0
            else f"p{int(offset)}"
            if offset > 0
            else "zero"
        )

        target_name = (
            f"redview_x{x_index:02d}_"
            f"y{y_index:02d}_"
            f"offset_{offset_tag}"
        )

        for item in all_positions:

            if item["name"] == target_name:
                return item

        raise ValueError(
            f"Pilot viewpoint not found: {target_name}"
        )

    # Same position, three different orientations.
    selected.append(find_view(0, 0, -10.0))
    selected.append(find_view(0, 0, 0.0))
    selected.append(find_view(0, 0, 10.0))

    # Two additional positions.
    selected.append(find_view(1, 0, 0.0))
    selected.append(find_view(2, 0, 10.0))

    return selected


if PILOT_MODE:

    capture_positions = select_pilot_positions(
        ALL_CAPTURE_POSITIONS
    )

else:

    capture_positions = ALL_CAPTURE_POSITIONS


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

assert len(X_POSITIONS) == 4

assert len(Y_POSITIONS) == 4

assert len(YAW_OFFSETS) == 3

assert len(ALL_CAPTURE_POSITIONS) == 48

assert len(capture_positions) == (
    5 if PILOT_MODE else 48
)

assert len({
    item["name"]
    for item in capture_positions
}) == len(capture_positions)

assert all(
    item["position"][2] == Z
    for item in capture_positions
)


# ============================================================
# RED-CUBE LABEL VALIDATION
# ============================================================

def validate_red_cube_labels(label_lines):

    """
    Validate the red-cube annotation before saving
    any dataset files.
    """

    for line in label_lines:

        values = line.split()

        if len(values) != 5:
            continue

        class_id = int(values[0])

        if class_id != 0:
            continue

        _, center_x, center_y, width, height = map(
            float,
            values,
        )

        pixel_width = (
            width * capture_dataset.label_generator.WIDTH
        )

        pixel_height = (
            height * capture_dataset.label_generator.HEIGHT
        )

        if pixel_width < MIN_RED_WIDTH:

            raise RuntimeError(
                f"Red cube too narrow: "
                f"{pixel_width:.1f}px"
            )

        if pixel_height < MIN_RED_HEIGHT:

            raise RuntimeError(
                f"Red cube too short: "
                f"{pixel_height:.1f}px"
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
                "Red cube bounding box exceeds image."
            )

        return {

            "width": pixel_width,

            "height": pixel_height,

            "center_x": (
                center_x
                * capture_dataset.label_generator.WIDTH
            ),

            "center_y": (
                center_y
                * capture_dataset.label_generator.HEIGHT
            ),

        }

    raise RuntimeError(
        "Red cube was not labelled in this capture."
    )


# ============================================================
# VALIDATED SAVE FUNCTION
# ============================================================

def validated_save_sample(
    name,
    image,
    actual_pose,
    requested_pose,
):

    """
    Generate and validate labels before saving.

    Invalid captures are rejected before image,
    label, annotation or metadata files are written.
    """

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
        f"{result['height']:.1f} px"
    )

    print(
        f"Image centre: "
        f"({result['center_x']:.1f}, "
        f"{result['center_y']:.1f})"
    )

    # Save only after validation succeeds.
    capture_dataset.save_sample_original(
        name,
        image,
        actual_pose,
        requested_pose,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==========================================")

    print(" AUTOMOU RED-CUBE VIEWPOINT EXPERIMENT")

    print("==========================================")

    print(
        "Total possible viewpoints:",
        len(ALL_CAPTURE_POSITIONS),
    )

    print(
        "Active viewpoints:",
        len(capture_positions),
    )

    print("Pilot mode:", PILOT_MODE)

    print("Output:", OUTPUT_DIR)

    print("\nPlanned viewpoints:")

    for viewpoint in capture_positions:

        print(
            f"{viewpoint['name']} | "
            f"target={viewpoint['target_yaw']:.2f}° | "
            f"yaw={viewpoint['actual_yaw']:.2f}° | "
            f"offset={viewpoint['offset']:+.0f}°"
        )

    print("\nDrone must remain disarmed.")

    # Configure the existing capture pipeline.

    capture_dataset.CAPTURE_POSITIONS = capture_positions

    capture_dataset.OUTPUT_DIR = OUTPUT_DIR

    capture_dataset.IMAGE_DIR = OUTPUT_DIR / "images"

    capture_dataset.LABEL_DIR = OUTPUT_DIR / "labels"

    capture_dataset.ANNOTATED_DIR = OUTPUT_DIR / "annotated"

    capture_dataset.METADATA_DIR = OUTPUT_DIR / "metadata"

    # Preserve the original save function.
    capture_dataset.save_sample_original = (
        capture_dataset.save_sample
    )

    # Install validation before saving.
    capture_dataset.save_sample = validated_save_sample

    try:

        capture_dataset.main()

    finally:

        # Restore the original function.
        capture_dataset.save_sample = (
            capture_dataset.save_sample_original
        )

        del capture_dataset.save_sample_original


if __name__ == "__main__":

    main()

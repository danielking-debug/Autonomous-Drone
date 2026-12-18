import math
from itertools import product
from pathlib import Path

import capture_dataset


# ============================================================
# EXPANDED DATASET CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = SCRIPT_DIR / "staging_full"

Z = -0.013

X_POSITIONS = [
    0.0,
    0.75,
    1.5,
    2.25,
    3.0,
]

Y_POSITIONS = [
    -2.25,
    -1.75,
    -1.25,
    -0.75,
    -0.25,
    0.25,
    0.75,
    1.25,
    1.75,
    2.25,
]

YAW_ANGLES = [
    -15,
    0,
    15,
]

PILOT_CAPTURE_COUNT = 5


# ============================================================
# QUATERNION GENERATION
# ============================================================

def yaw_quaternion(degrees):

    yaw = math.radians(degrees)

    return [
        0.0,
        0.0,
        math.sin(yaw / 2),
        math.cos(yaw / 2),
    ]


# ============================================================
# CAPTURE POSITION GENERATION
# ============================================================

def generate_capture_positions():

    positions = []

    combinations = product(
        enumerate(X_POSITIONS),
        enumerate(Y_POSITIONS),
        YAW_ANGLES,
    )

    for (x_index, x), (y_index, y), yaw in combinations:

        if yaw < 0:
            yaw_tag = f"m{abs(yaw)}"

        elif yaw > 0:
            yaw_tag = f"p{yaw}"

        else:
            yaw_tag = "zero"

        positions.append({

            "name": (
                f"expanded_x{x_index:02d}_"
                f"y{y_index:02d}_"
                f"yaw_{yaw_tag}"
            ),

            "position": [
                x,
                y,
                Z,
            ],

            "quaternion": yaw_quaternion(yaw),

        })

    return positions


# Generate all 150 possible viewpoints.
ALL_CAPTURE_POSITIONS = generate_capture_positions()

# Current experiment: first five viewpoints only.
capture_positions = ALL_CAPTURE_POSITIONS


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

assert len(X_POSITIONS) == 5

assert len(Y_POSITIONS) == 10

assert len(YAW_ANGLES) == 3

assert len(ALL_CAPTURE_POSITIONS) == 150

assert len({
    item["name"]
    for item in ALL_CAPTURE_POSITIONS
}) == 150

assert len(capture_positions) == len(ALL_CAPTURE_POSITIONS)

assert len({
    item["name"]
    for item in capture_positions
}) == len(capture_positions)

assert all(
    item["position"][2] == Z
    for item in capture_positions
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==========================================")

    print(" AUTOMOU EXPANDED DATASET EXPERIMENT")

    print("==========================================")

    print("Total planned viewpoints:", len(ALL_CAPTURE_POSITIONS))

    print("Active captures:", len(capture_positions))

    print("X positions:", len(X_POSITIONS))

    print("Y positions:", len(Y_POSITIONS))

    print("Yaw angles:", YAW_ANGLES)

    print("Altitude:", Z)

    print("Output:", OUTPUT_DIR)

    print("\nDrone must remain disarmed.")

    # Existing complete samples are preserved by the
    # resumable capture pipeline. Only missing or incomplete
    # samples will be captured again.
    if OUTPUT_DIR.exists():

        print(
            "Existing output directory detected. "
            "Resume mode enabled."
        )

    else:

        print("Creating a new dataset output directory.")

    # Configure the existing capture pipeline.
    capture_dataset.CAPTURE_POSITIONS = capture_positions

    capture_dataset.OUTPUT_DIR = OUTPUT_DIR

    capture_dataset.IMAGE_DIR = OUTPUT_DIR / "images"

    capture_dataset.LABEL_DIR = OUTPUT_DIR / "labels"

    capture_dataset.ANNOTATED_DIR = OUTPUT_DIR / "annotated"

    capture_dataset.METADATA_DIR = OUTPUT_DIR / "metadata"

    # Run the existing Gazebo capture implementation.
    capture_dataset.main()


if __name__ == "__main__":

    main()

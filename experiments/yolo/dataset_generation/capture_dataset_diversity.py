import math
import capture_dataset


# ============================================================
# CONFIGURATION
# ============================================================

Z = -0.013

YAW_0 = 0.0

YAW_POSITIVE_15 = math.radians(15)

YAW_NEGATIVE_15 = math.radians(-15)


def yaw_quaternion(yaw):

    return [
        0.0,
        0.0,
        math.sin(yaw / 2),
        math.cos(yaw / 2),
    ]


# ============================================================
# DATASET DIVERSITY CAPTURE POSITIONS
# ============================================================

capture_positions = [

    # Forward-facing viewpoints.

    {
        "name": "diversity_x0_y0",
        "position": [0.0, 0.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    {
        "name": "diversity_x1_y0",
        "position": [1.0, 0.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    {
        "name": "diversity_x2_y0",
        "position": [2.0, 0.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    # Positive lateral viewpoints.

    {
        "name": "diversity_x0_y1",
        "position": [0.0, 1.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    {
        "name": "diversity_x1_y1",
        "position": [1.0, 1.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    {
        "name": "diversity_x2_y1",
        "position": [2.0, 1.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    # Negative lateral viewpoints.

    {
        "name": "diversity_x0_y_minus1",
        "position": [0.0, -1.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    {
        "name": "diversity_x1_y_minus1",
        "position": [1.0, -1.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    {
        "name": "diversity_x2_y_minus1",
        "position": [2.0, -1.0, Z],
        "quaternion": yaw_quaternion(YAW_0),
    },

    # Positive yaw.

    {
        "name": "diversity_yaw_positive15",
        "position": [1.0, 0.0, Z],
        "quaternion": yaw_quaternion(YAW_POSITIVE_15),
    },

    # Negative yaw.

    {
        "name": "diversity_yaw_negative15",
        "position": [1.0, 0.0, Z],
        "quaternion": yaw_quaternion(YAW_NEGATIVE_15),
    },

]


# ============================================================
# EXECUTE EXPERIMENT
# ============================================================

def main():

    print("\n==========================================")
    print(" AUTOMOU DATASET DIVERSITY EXPERIMENT")
    print("==========================================")

    print("Planned captures:", len(capture_positions))

    print("Drone must remain disarmed.")

    capture_dataset.CAPTURE_POSITIONS = capture_positions

    capture_dataset.main()


if __name__ == "__main__":

    main()

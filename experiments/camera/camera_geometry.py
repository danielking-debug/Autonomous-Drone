import math


# Automou camera calibration parameters

FX = 539.9363327026367
FY = 539.9363708496094

CX = 640.0
CY = 480.0

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960


def pixel_to_angle(u, v):

    # Horizontal viewing angle
    horizontal_angle = math.atan(
        (u - CX) / FX
    )

    # Vertical viewing angle
    vertical_angle = math.atan(
        (v - CY) / FY
    )

    return (
        math.degrees(horizontal_angle),
        math.degrees(vertical_angle)
    )


def main():

    print("===== AUTOMOU CAMERA GEOMETRY =====")

    print("\nCamera parameters")
    print("Resolution:", IMAGE_WIDTH, "x", IMAGE_HEIGHT)
    print("FX:", FX)
    print("FY:", FY)
    print("CX:", CX)
    print("CY:", CY)

    # Coordinates from our previous detection experiment.

    obstacles = {
        "Red Cube": (645, 436),
        "Green Wall": (642, 426),
        "Blue Cylinder": (541, 453)
    }

    print("\n===== OBSTACLE VIEWING ANGLES =====")

    for name, (u, v) in obstacles.items():

        horizontal, vertical = pixel_to_angle(u, v)

        print(f"\n{name}")

        print("Pixel coordinates:", (u, v))

        print(
            "Horizontal angle:",
            round(horizontal, 3),
            "degrees"
        )

        print(
            "Vertical angle:",
            round(vertical, 3),
            "degrees"
        )


if __name__ == "__main__":
    main()

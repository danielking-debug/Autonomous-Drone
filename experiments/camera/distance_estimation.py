import cv2
import numpy as np
import math


IMAGE_PATH = "experiments/camera/obstacle_scene.png"

OUTPUT_PATH = "experiments/camera/distance_estimation.png"

# Camera calibration
FX = 539.9363327026367
FY = 539.9363708496094

CX = 640.0
CY = 480.0

# Known physical obstacle dimensions (metres)
OBJECT_DIMENSIONS = {
    "RED CUBE": 1.0,
    "BLUE CYLINDER": 0.7
}

BLUE_CYLINDER_RADIUS = 0.35

MIN_CONTOUR_AREA = 300

BOUNDARY_MARGIN = 1

# Reduced-lighting HSV thresholds
RED_LOW_LOWER = [0, 20, 20]
RED_LOW_UPPER = [5, 255, 255]

RED_HIGH_LOWER = [175, 20, 20]
RED_HIGH_UPPER = [179, 255, 255]

BLUE_LOWER = [105, 40, 40]
BLUE_UPPER = [135, 255, 255]


def estimate_distance(focal_length, real_width, pixel_width):
    """
    Basic pinhole distance estimation.

    Z = (f * W) / w
    """

    if pixel_width <= 0:
        raise ValueError("Pixel width must be positive.")

    return (focal_length * real_width) / pixel_width


def estimate_cylinder_range(
    focal_length,
    principal_x,
    left_edge,
    right_edge,
    radius
):
    """
    Estimate horizontal range to a vertical cylinder
    using its angular silhouette.
    """

    if radius <= 0:
        raise ValueError("Cylinder radius must be positive.")

    if right_edge <= left_edge:
        raise ValueError("Invalid cylinder bounding-box edges.")

    theta_left = math.atan(
        (left_edge - principal_x) / focal_length
    )

    theta_right = math.atan(
        (right_edge - principal_x) / focal_length
    )

    angular_width = theta_right - theta_left
    alpha = angular_width / 2.0

    if alpha <= 0 or alpha >= math.pi / 2:
        raise ValueError("Invalid cylinder angular width.")

    horizontal_range = radius / math.sin(alpha)

    bearing = (theta_left + theta_right) / 2.0

    return horizontal_range, math.degrees(bearing)


def detect_boundary_truncation(
    detection,
    image_width,
    image_height
):
    """
    Reject objects touching or crossing image boundaries.
    """

    x = detection["x"]
    y = detection["y"]

    width = detection["width"]
    height = detection["height"]

    left = x
    top = y
    right = x + width
    bottom = y + height

    return (
        left <= BOUNDARY_MARGIN
        or top <= BOUNDARY_MARGIN
        or right >= image_width - BOUNDARY_MARGIN
        or bottom >= image_height - BOUNDARY_MARGIN
    )


def detect_object(hsv, lower, upper):
    """
    Create a colour mask and find the largest valid contour.
    """

    lower = np.array(lower, dtype=np.uint8)
    upper = np.array(upper, dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= MIN_CONTOUR_AREA
    ]

    if not valid_contours:
        return None

    largest = max(
        valid_contours,
        key=cv2.contourArea
    )

    x, y, width, height = cv2.boundingRect(largest)

    return {
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "area": cv2.contourArea(largest),
        "center_x": x + width // 2,
        "center_y": y + height // 2,
        "mask": mask
    }


def main():

    print("===== AUTOMOU MONOCULAR DISTANCE ESTIMATION =====")

    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    image_height, image_width = image.shape[:2]

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    output = image.copy()

    # Detect red cube using reduced-lighting thresholds.
    red_low = detect_object(
        hsv,
        RED_LOW_LOWER,
        RED_LOW_UPPER
    )

    red_high = detect_object(
        hsv,
        RED_HIGH_LOWER,
        RED_HIGH_UPPER
    )

    if red_low and red_high:
        if red_low["area"] >= red_high["area"]:
            red = red_low
        else:
            red = red_high
    else:
        red = red_low or red_high

    # Detect blue cylinder.
    blue = detect_object(
        hsv,
        BLUE_LOWER,
        BLUE_UPPER
    )

    detections = {
        "RED CUBE": red,
        "BLUE CYLINDER": blue
    }

    print("\n===== DISTANCE ESTIMATES =====")

    for name, detection in detections.items():

        if detection is None:
            print(f"\n{name}: Not detected.")
            continue

        pixel_width = detection["width"]

        x = detection["x"]
        y = detection["y"]

        height = detection["height"]

        truncated = detect_boundary_truncation(
            detection,
            image_width,
            image_height
        )

        if truncated:

            label = f"{name}: TRUNCATED"

            box_color = (0, 0, 255)

            print(f"\n{name}")
            print("Bounding-box width:", pixel_width, "pixels")
            print("Status: REJECTED")
            print("Reason: Object touches image boundary.")
            print("Distance estimate: Unreliable")

        else:

            if name == "BLUE CYLINDER":

                left_edge = x
                right_edge = x + pixel_width

                distance, bearing = estimate_cylinder_range(
                    FX,
                    CX,
                    left_edge,
                    right_edge,
                    BLUE_CYLINDER_RADIUS
                )

                label = f"{name}: {distance:.2f} m"

                print(f"\n{name}")
                print("Bounding-box width:", pixel_width, "pixels")
                print(
                    "Real-world diameter:",
                    OBJECT_DIMENSIONS[name],
                    "metres"
                )
                print(
                    "Estimated horizontal range:",
                    round(distance, 3),
                    "metres"
                )
                print(
                    "Image bearing:",
                    round(bearing, 2),
                    "degrees"
                )
                print("Estimation model: Cylinder angular silhouette")
                print("Status: VALID")

            else:

                distance = estimate_distance(
                    FX,
                    OBJECT_DIMENSIONS[name],
                    pixel_width
                )

                label = f"{name}: {distance:.2f} m"

                print(f"\n{name}")
                print("Bounding-box width:", pixel_width, "pixels")
                print(
                    "Real-world width:",
                    OBJECT_DIMENSIONS[name],
                    "metres"
                )
                print(
                    "Estimated optical-axis depth:",
                    round(distance, 3),
                    "metres"
                )
                print("Estimation model: Pinhole camera")
                print("Status: VALID")

            box_color = (0, 255, 0)

        cv2.rectangle(
            output,
            (x, y),
            (x + pixel_width, y + height),
            box_color,
            3
        )

        cv2.putText(
            output,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )

    cv2.imwrite(OUTPUT_PATH, output)

    print("\nImage dimensions:", image_width, "x", image_height)
    print("Saved:", OUTPUT_PATH)

    cv2.imshow(
        "Automou Distance Estimation",
        output
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

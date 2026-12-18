import cv2
import numpy as np

# Camera calibration from Gazebo
FX = 539.9363
FY = 539.9364
CX = 640.0
CY = 480.0

WIDTH = 1280
HEIGHT = 960

# Camera position in world coordinates
CAMERA_POSITION = np.array([0.12, 0.03, 0.242])

# Obstacle centres in Gazebo world coordinates
OBSTACLES = {
    "red_cube": np.array([4.0, -5.0, 0.5]),
    "blue_cylinder": np.array([5.0, 4.91, 0.5]),
    "green_wall": np.array([8.0, 0.0, 1.0]),
}

COLORS = {
    "red_cube": (0, 0, 255),
    "blue_cylinder": (255, 0, 0),
    "green_wall": (0, 255, 0),
}

IMAGE_PATH = "experiments/camera/obstacle_scene.png"

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise SystemExit(f"Could not load {IMAGE_PATH}")

# Provisional Gazebo camera optical-frame conversion:
# optical X = -link Y
# optical Y = -link Z
# optical Z = link X
#
# The drone and camera currently have approximately zero rotation.

print("\n========== AUTOMOU PROJECTION TEST ==========")

for name, world_position in OBSTACLES.items():

    relative = world_position - CAMERA_POSITION

    camera_x = -relative[1]
    camera_y = -relative[2]
    camera_z = relative[0]

    if camera_z <= 0:
        print(f"{name}: Behind camera")
        continue

    pixel_x = FX * camera_x / camera_z + CX
    pixel_y = FY * camera_y / camera_z + CY

    inside = (
        0 <= pixel_x < WIDTH
        and 0 <= pixel_y < HEIGHT
    )

    print(f"\nObstacle: {name}")
    print(f"Camera coordinates: "
          f"({camera_x:.3f}, {camera_y:.3f}, {camera_z:.3f})")
    print(f"Pixel coordinates: ({pixel_x:.1f}, {pixel_y:.1f})")
    print(f"Inside image: {inside}")

    if inside:
        point = (int(pixel_x), int(pixel_y))

        cv2.circle(
            image,
            point,
            10,
            COLORS[name],
            -1
        )

        cv2.putText(
            image,
            name,
            (point[0] + 12, point[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLORS[name],
            2
        )

output = "experiments/yolo/dataset_generation/projection_test.jpg"

cv2.imwrite(output, image)

print("\nProjection test complete.")
print("Output:", output)

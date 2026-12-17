import argparse
import cv2
import numpy as np

from pathlib import Path


# ==========================================
# AUTOMOU CAMERA CALIBRATION
# ==========================================

FX = 539.9363
FY = 539.9364
CX = 640.0
CY = 480.0

WIDTH = 1280
HEIGHT = 960

NEAR_CLIP = 0.1

CAMERA_LOCAL_POSITION = np.array(
    [0.12, 0.03, 0.242],
    dtype=np.float64,
)

CAMERA_LOCAL_QUATERNION = np.array(
    [0.0, 0.0, 0.0, 1.0],
    dtype=np.float64,
)

CYLINDER_ANGULAR_SAMPLES = 64
CYLINDER_HEIGHT_SAMPLES = 17

YOLO_DECIMALS = 6
YOLO_SCALE = 10 ** YOLO_DECIMALS


# ==========================================
# PATHS
# ==========================================

DEFAULT_IMAGE = Path(
    "experiments/camera/obstacle_scene.png"
)

OUTPUT_DIR = Path(
    "experiments/yolo/dataset_generation"
)


# ==========================================
# OBSTACLE DEFINITIONS
# ==========================================

# Class IDs:
# 0 = red_cube
# 1 = blue_cylinder
# 2 = green_wall

OBSTACLES = {
    "red_cube": {
        "class_id": 0,
        "center": [4.0, -5.0, 0.5],
        "size": [1.0, 1.0, 1.0],
        "color": (0, 0, 255),
    },

    "blue_cylinder": {
        "class_id": 1,
        "center": [5.0, 4.91, 0.5],
        "size": [0.7, 0.7, 1.0],
        "radius": 0.35,
        "height": 1.0,
        "color": (255, 0, 0),
    },

    "green_wall": {
        "class_id": 2,
        "center": [8.0, 0.0, 1.0],
        "size": [0.3, 4.0, 2.0],
        "color": (0, 255, 0),
    },
}


# ==========================================
# CUBOID TOPOLOGY
# ==========================================

CUBOID_EDGES = []

for i in range(8):

    for bit in (1, 2, 4):

        j = i ^ bit

        if i < j:
            CUBOID_EDGES.append((i, j))


# ==========================================
# QUATERNION UTILITIES
# ==========================================

def normalize_quaternion(q):

    q = np.asarray(
        q,
        dtype=np.float64,
    )

    norm = np.linalg.norm(q)

    if norm < 1e-12:
        raise ValueError(
            "Invalid zero quaternion."
        )

    return q / norm


def quaternion_to_rotation_matrix(q):
    """
    Convert quaternion [x, y, z, w]
    into a 3D rotation matrix.
    """

    x, y, z, w = normalize_quaternion(q)

    return np.array([
        [
            1 - 2 * (y*y + z*z),
            2 * (x*y - z*w),
            2 * (x*z + y*w),
        ],
        [
            2 * (x*y + z*w),
            1 - 2 * (x*x + z*z),
            2 * (y*z - x*w),
        ],
        [
            2 * (x*z - y*w),
            2 * (y*z + x*w),
            1 - 2 * (x*x + y*y),
        ],
    ], dtype=np.float64)


# ==========================================
# CAMERA TRANSFORMATION
# ==========================================

def calculate_camera_pose(
    drone_position,
    drone_quaternion,
):
    """
    Calculate camera world position and orientation.
    """

    drone_rotation = quaternion_to_rotation_matrix(
        drone_quaternion
    )

    camera_position = (
        np.asarray(
            drone_position,
            dtype=np.float64,
        )
        + drone_rotation @ CAMERA_LOCAL_POSITION
    )

    camera_local_rotation = quaternion_to_rotation_matrix(
        CAMERA_LOCAL_QUATERNION
    )

    camera_rotation = (
        drone_rotation @ camera_local_rotation
    )

    return camera_position, camera_rotation


# ==========================================
# 3D CUBOID GEOMETRY
# ==========================================

def generate_corners(center, size):
    """
    Generate eight corners of an axis-aligned
    3D cuboid.
    """

    cx, cy, cz = center
    sx, sy, sz = size

    corners = []

    for x in [-1, 1]:

        for y in [-1, 1]:

            for z in [-1, 1]:

                corners.append([
                    cx + x * sx / 2,
                    cy + y * sy / 2,
                    cz + z * sz / 2,
                ])

    return np.asarray(
        corners,
        dtype=np.float64,
    )


# ==========================================
# CYLINDER GEOMETRY
# ==========================================

def generate_cylinder_surface(
    center,
    radius,
    height,
    angular_samples=CYLINDER_ANGULAR_SAMPLES,
    height_samples=CYLINDER_HEIGHT_SAMPLES,
):
    """
    Generate a sampled cylindrical side surface.

    The cylinder's axis is aligned with world Z.

    Returns:
        points: sampled world coordinates
        edges: connections between neighbouring samples
    """

    cx, cy, cz = center

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        angular_samples,
        endpoint=False,
    )

    heights = np.linspace(
        cz - height / 2,
        cz + height / 2,
        height_samples,
    )

    points = []

    for z in heights:

        for angle in angles:

            x = cx + radius * np.cos(angle)
            y = cy + radius * np.sin(angle)

            points.append([
                x,
                y,
                z,
            ])

    points = np.asarray(
        points,
        dtype=np.float64,
    )

    edges = []

    for layer in range(height_samples):

        for angular in range(angular_samples):

            current = (
                layer * angular_samples + angular
            )

            next_angular = (
                layer * angular_samples
                + (angular + 1) % angular_samples
            )

            edges.append((
                current,
                next_angular,
            ))

            if layer < height_samples - 1:

                next_layer = (
                    (layer + 1) * angular_samples
                    + angular
                )

                edges.append((
                    current,
                    next_layer,
                ))

                next_diagonal = (
                    (layer + 1) * angular_samples
                    + (angular + 1) % angular_samples
                )

                edges.append((
                    current,
                    next_diagonal,
                ))

    return points, edges


# ==========================================
# WORLD TO CAMERA TRANSFORMATION
# ==========================================

def world_to_camera(
    world_points,
    camera_position,
    camera_rotation,
):
    """
    Transform world coordinates into camera optical
    coordinates.
    """

    relative = (
        world_points - camera_position
    )

    camera_link_points = (
        camera_rotation.T @ relative.T
    ).T

    # Gazebo camera link to optical frame:
    #
    # Optical X = -Link Y
    # Optical Y = -Link Z
    # Optical Z =  Link X

    optical_points = np.column_stack((
        -camera_link_points[:, 1],
        -camera_link_points[:, 2],
        camera_link_points[:, 0],
    ))

    return optical_points


# ==========================================
# GENERIC NEAR-PLANE MESH CLIPPING
# ==========================================

def clip_mesh_to_near_plane(
    camera_points,
    edges,
    near_clip=NEAR_CLIP,
):
    """
    Clip sampled geometry against the camera near plane.

    Keeps:
    - Vertices in front of the near plane.
    - Intersections along mesh edges.
    """

    camera_points = np.asarray(
        camera_points,
        dtype=np.float64,
    )

    if camera_points.ndim != 2:
        raise ValueError(
            "Camera points must be a 2D array."
        )

    if camera_points.shape[1] != 3:
        raise ValueError(
            "Camera points must have three coordinates."
        )

    clipped_points = []

    depths = camera_points[:, 2]

    inside = depths >= near_clip

    clipped_points.extend(
        camera_points[inside]
    )

    for start_index, end_index in edges:

        start = camera_points[start_index]
        end = camera_points[end_index]

        start_depth = start[2]
        end_depth = end[2]

        start_inside = start_depth >= near_clip
        end_inside = end_depth >= near_clip

        if start_inside == end_inside:
            continue

        denominator = (
            end_depth - start_depth
        )

        if abs(denominator) < 1e-12:
            continue

        t = (
            near_clip - start_depth
        ) / denominator

        intersection = (
            start + t * (end - start)
        )

        clipped_points.append(intersection)

    if len(clipped_points) == 0:

        return np.empty(
            (0, 3),
            dtype=np.float64,
        )

    return np.unique(
        np.asarray(
            clipped_points,
            dtype=np.float64,
        ),
        axis=0,
    )


# ==========================================
# CUBOID NEAR-PLANE CLIPPING
# ==========================================

def clip_cuboid_to_near_plane(
    camera_points,
    near_clip=NEAR_CLIP,
):
    """
    Preserve the existing cuboid clipping interface.
    """

    if np.asarray(camera_points).shape != (8, 3):

        raise ValueError(
            "Expected exactly eight cuboid corners."
        )

    return clip_mesh_to_near_plane(
        camera_points,
        CUBOID_EDGES,
        near_clip,
    )


# ==========================================
# CAMERA PROJECTION
# ==========================================

def project_camera_points(clipped_points):
    """
    Project clipped camera-space points into pixels.
    """

    if len(clipped_points) == 0:
        return None

    depth = clipped_points[:, 2]

    pixel_x = (
        FX * clipped_points[:, 0] / depth + CX
    )

    pixel_y = (
        FY * clipped_points[:, 1] / depth + CY
    )

    pixels = np.column_stack((
        pixel_x,
        pixel_y,
    ))

    if not np.all(np.isfinite(pixels)):
        return None

    return pixels


def project_to_image(
    world_points,
    camera_position,
    camera_rotation,
):
    """
    Project cuboid geometry into the image.
    """

    camera_points = world_to_camera(
        world_points,
        camera_position,
        camera_rotation,
    )

    clipped_points = clip_cuboid_to_near_plane(
        camera_points
    )

    return project_camera_points(
        clipped_points
    )


def project_cylinder_to_image(
    center,
    radius,
    height,
    camera_position,
    camera_rotation,
):
    """
    Project sampled cylindrical geometry into the image.

    Uses a sampled cylinder surface rather than
    a cuboid approximation.
    """

    world_points, edges = generate_cylinder_surface(
        center,
        radius,
        height,
    )

    camera_points = world_to_camera(
        world_points,
        camera_position,
        camera_rotation,
    )

    clipped_points = clip_mesh_to_near_plane(
        camera_points,
        edges,
    )

    return project_camera_points(
        clipped_points
    )


# ==========================================
# BOUNDING BOX GENERATION
# ==========================================

def generate_bbox(points):
    """
    Calculate and clip image bounding rectangle.

    Returns None if the projected geometry does
    not intersect the image.
    """

    if points is None or len(points) == 0:
        return None

    x_min = max(
        0.0,
        float(np.min(points[:, 0])),
    )

    y_min = max(
        0.0,
        float(np.min(points[:, 1])),
    )

    x_max = min(
        float(WIDTH - 1),
        float(np.max(points[:, 0])),
    )

    y_max = min(
        float(HEIGHT - 1),
        float(np.max(points[:, 1])),
    )

    if x_max <= x_min or y_max <= y_min:
        return None

    return (
        x_min,
        y_min,
        x_max,
        y_max,
    )


# ==========================================
# YOLO FORMAT CONVERSION
# ==========================================

def _quantize_center_width(center, size):
    """
    Quantize YOLO center and size to six decimal places.

    Ensures that reconstructing the bounding-box edges
    cannot produce coordinates outside [0, 1].
    """

    center_units = int(
        round(center * YOLO_SCALE)
    )

    size_units = int(
        round(size * YOLO_SCALE)
    )

    size_units = max(
        0,
        min(YOLO_SCALE, size_units),
    )

    # Half-width must be rounded upward when
    # the width contains an odd number of units.
    minimum_center = (
        size_units + 1
    ) // 2

    maximum_center = (
        YOLO_SCALE - minimum_center
    )

    center_units = max(
        minimum_center,
        min(maximum_center, center_units),
    )

    return (
        center_units / YOLO_SCALE,
        size_units / YOLO_SCALE,
    )


def to_yolo(box):
    """
    Convert pixel coordinates into normalized YOLO format.

    Guarantees:
    - Coordinates remain inside [0, 1].
    - Bounding boxes have positive dimensions.
    - Six-decimal serialization does not push edges
      outside the image.
    """

    x_min, y_min, x_max, y_max = box

    # Clamp pixel coordinates.
    x_min = max(
        0.0,
        min(float(WIDTH), float(x_min)),
    )

    y_min = max(
        0.0,
        min(float(HEIGHT), float(y_min)),
    )

    x_max = max(
        0.0,
        min(float(WIDTH), float(x_max)),
    )

    y_max = max(
        0.0,
        min(float(HEIGHT), float(y_max)),
    )

    if x_max <= x_min or y_max <= y_min:

        raise ValueError(
            f"Invalid bounding box: {box}"
        )

    # Normalize pixel coordinates.
    x_center = (
        (x_min + x_max) / 2
    ) / WIDTH

    y_center = (
        (y_min + y_max) / 2
    ) / HEIGHT

    box_width = (
        x_max - x_min
    ) / WIDTH

    box_height = (
        y_max - y_min
    ) / HEIGHT

    # Quantize center and dimensions together.
    # This prevents rounding from moving an edge
    # outside the normalized image boundaries.
    x_center, box_width = _quantize_center_width(
        x_center,
        box_width,
    )

    y_center, box_height = _quantize_center_width(
        y_center,
        box_height,
    )

    return (
        x_center,
        y_center,
        box_width,
        box_height,
    )


# ==========================================
# ARGUMENTS
# ==========================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Automou pose-aware YOLO label generator"
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE,
    )

    parser.add_argument(
        "--name",
        type=str,
        default="view_x1",
    )

    parser.add_argument(
        "--drone-x",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--drone-y",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--drone-z",
        type=float,
        default=-0.013,
    )

    parser.add_argument(
        "--qx",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--qy",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--qz",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--qw",
        type=float,
        default=1.0,
    )

    return parser.parse_args()


# ==========================================
# OBSTACLE PROJECTION DISPATCH
# ==========================================

def project_obstacle_to_image(
    name,
    obstacle,
    camera_position,
    camera_rotation,
):
    """
    Select the correct geometry projection
    for each obstacle.
    """

    if name == "blue_cylinder":

        return project_cylinder_to_image(
            obstacle["center"],
            obstacle["radius"],
            obstacle["height"],
            camera_position,
            camera_rotation,
        )

    corners = generate_corners(
        obstacle["center"],
        obstacle["size"],
    )

    return project_to_image(
        corners,
        camera_position,
        camera_rotation,
    )


# ==========================================
# MAIN
# ==========================================

def main():

    args = parse_arguments()

    image = cv2.imread(
        str(args.image)
    )

    if image is None:

        raise SystemExit(
            f"Cannot load image: {args.image}"
        )

    height, width = image.shape[:2]

    if width != WIDTH or height != HEIGHT:

        raise SystemExit(
            f"Unexpected image size: {width}x{height}"
        )

    drone_position = np.array([
        args.drone_x,
        args.drone_y,
        args.drone_z,
    ], dtype=np.float64)

    drone_quaternion = np.array([
        args.qx,
        args.qy,
        args.qz,
        args.qw,
    ], dtype=np.float64)

    camera_position, camera_rotation = calculate_camera_pose(
        drone_position,
        drone_quaternion,
    )

    label_dir = OUTPUT_DIR / "labels"
    annotated_dir = OUTPUT_DIR / "annotated"

    label_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    annotated_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    label_path = (
        label_dir / f"{args.name}.txt"
    )

    image_output = (
        annotated_dir / f"{args.name}.jpg"
    )

    label_lines = []

    print(
        "\n========== AUTOMOU POSE-AWARE LABEL GENERATOR =========="
    )

    print("\nDrone world position:")
    print(drone_position)

    print("\nCamera world position:")
    print(camera_position)

    print("\nDrone quaternion:")
    print(drone_quaternion)

    # ======================================
    # PROCESS OBSTACLES
    # ======================================

    for name, obstacle in OBSTACLES.items():

        pixels = project_obstacle_to_image(
            name,
            obstacle,
            camera_position,
            camera_rotation,
        )

        if pixels is None:

            print(
                f"\n{name}: Entirely behind camera."
            )

            continue

        box = generate_bbox(pixels)

        if box is None:

            print(
                f"\n{name}: Outside image."
            )

            continue

        yolo_box = to_yolo(box)

        class_id = obstacle["class_id"]

        label_line = (
            f"{class_id} "
            f"{yolo_box[0]:.{YOLO_DECIMALS}f} "
            f"{yolo_box[1]:.{YOLO_DECIMALS}f} "
            f"{yolo_box[2]:.{YOLO_DECIMALS}f} "
            f"{yolo_box[3]:.{YOLO_DECIMALS}f}"
        )

        label_lines.append(label_line)

        x_min, y_min, x_max, y_max = map(
            int,
            box,
        )

        cv2.rectangle(
            image,
            (x_min, y_min),
            (x_max, y_max),
            obstacle["color"],
            3,
        )

        cv2.putText(
            image,
            name,
            (x_min, max(25, y_min - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            obstacle["color"],
            2,
        )

        print(f"\nObstacle: {name}")
        print(f"Pixel bounding box: {box}")
        print(f"YOLO label: {label_line}")

    # ======================================
    # SAVE OUTPUTS
    # ======================================

    label_path.write_text(
        "\n".join(label_lines) + "\n"
        if label_lines else ""
    )

    if not cv2.imwrite(
        str(image_output),
        image,
    ):

        raise SystemExit(
            "Failed to save annotated image."
        )

    print("\n========== COMPLETE ==========")

    print("Input image:", args.image)
    print("Labels:", label_path)
    print("Annotated image:", image_output)
    print("Objects labelled:", len(label_lines))


if __name__ == "__main__":
    main()

import math
from itertools import product

import numpy as np

import generate_labels as labels


# ============================================================
# CONFIGURATION
# ============================================================

RED_CUBE_CENTER = (4.0, -5.0, 0.5)
CAMERA_OFFSET = (0.12, 0.03, 0.242)

X_POSITIONS = [0.75, 1.5, 2.25, 3.0]
Y_POSITIONS = [-0.75, 0.25, 1.25, 2.25]

YAW_OFFSETS = [-30, -20, -10, 0, 10, 20, 30]

DRONE_Z = -0.013

IMAGE_WIDTH = labels.WIDTH
IMAGE_HEIGHT = labels.HEIGHT

TARGET_COUNTS = {
    "right_edge": 8,
    "left_edge": 4,
    "tall_narrow": 6,
    "vertical_edge": 6,
}


# ============================================================
# CAMERA ORIENTATION
# ============================================================

def calculate_target_yaw(x, y):

    cube_x, cube_y, _ = RED_CUBE_CENTER

    yaw = math.atan2(cube_y - y, cube_x - x)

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


def quaternion(yaw_degrees):

    yaw = math.radians(yaw_degrees)

    return np.array([
        0.0,
        0.0,
        math.sin(yaw / 2),
        math.cos(yaw / 2),
    ])


# ============================================================
# PROJECT CUBE INTO CAMERA
# ============================================================

def inspect_view(x, y, yaw):

    position = np.array([x, y, DRONE_Z])
    orientation = quaternion(yaw)

    camera_position, camera_rotation = (
        labels.calculate_camera_pose(
            position,
            orientation,
        )
    )

    projected = labels.project_obstacle_to_image(
        "red_cube",
        labels.OBSTACLES["red_cube"],
        camera_position,
        camera_rotation,
    )

    if projected is None or len(projected) == 0:
        return None

    raw_left = float(np.min(projected[:, 0]))
    raw_top = float(np.min(projected[:, 1]))
    raw_right = float(np.max(projected[:, 0]))
    raw_bottom = float(np.max(projected[:, 1]))

    box = labels.generate_bbox(projected)

    if box is None:
        return None

    left, top, right, bottom = box

    width = right - left
    height = bottom - top

    if width <= 0 or height <= 0:
        return None

    return {
        "raw_left": raw_left,
        "raw_top": raw_top,
        "raw_right": raw_right,
        "raw_bottom": raw_bottom,
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "width": width,
        "height": height,
        "aspect": width / height,
        "right_clipped": raw_right >= IMAGE_WIDTH,
        "left_clipped": raw_left <= 0,
        "vertical_clipped": (
            raw_top <= 0 or raw_bottom >= IMAGE_HEIGHT
        ),
    }


# ============================================================
# GENERATE CANDIDATES
# ============================================================

def generate_candidates():

    candidates = []

    combinations = product(
        enumerate(X_POSITIONS),
        enumerate(Y_POSITIONS),
        YAW_OFFSETS,
    )

    for (xi, x), (yi, y), offset in combinations:

        target_yaw = calculate_target_yaw(x, y)
        actual_yaw = target_yaw + offset

        geometry = inspect_view(x, y, actual_yaw)

        if geometry is None:
            continue

        name = (
            f"target_x{xi:02d}_y{yi:02d}_"
            f"offset_{offset:+03d}"
        )

        candidates.append({
            "name": name,
            "position": [x, y, DRONE_Z],
            "yaw": actual_yaw,
            "quaternion": quaternion(actual_yaw).tolist(),
            "offset": offset,
            **geometry,
        })

    return candidates


# ============================================================
# SELECT DISTINCT VIEWPOINTS
# ============================================================

def select_category(candidates, category, count, selected):

    if category == "right_edge":
        pool = [
            c for c in candidates
            if c["right_clipped"]
        ]

    elif category == "left_edge":
        pool = [
            c for c in candidates
            if c["left_clipped"]
        ]

    elif category == "tall_narrow":
        pool = [
            c for c in candidates
            if c["aspect"] <= 0.65
            and not c["right_clipped"]
            and not c["left_clipped"]
            and not c["vertical_clipped"]
        ]

    elif category == "vertical_edge":
        pool = [
            c for c in candidates
            if c["vertical_clipped"]
        ]

    else:
        raise ValueError(category)

    pool.sort(
        key=lambda c: (
            c["width"] * c["height"],
            abs(c["offset"]),
        ),
        reverse=True,
    )

    chosen = []

    for candidate in pool:

        if candidate["name"] in selected:
            continue

        chosen.append(candidate)
        selected.add(candidate["name"])

        if len(chosen) == count:
            break

    return chosen, len(pool)


# ============================================================
# MAIN
# ============================================================

def main():

    candidates = generate_candidates()

    print("\n========== TARGETED VIEWPOINT PLANNER ==========")
    print("Candidate viewpoints:", len(candidates))

    selected_names = set()
    selections = {}
    available = {}

    for category, count in TARGET_COUNTS.items():

        chosen, pool_size = select_category(
            candidates,
            category,
            count,
            selected_names,
        )

        selections[category] = chosen
        available[category] = pool_size

        print(
            f"\n{category.upper()}: "
            f"{len(chosen)}/{count} selected "
            f"({pool_size} candidates available)"
        )

        for item in chosen:

            print(
                f"  {item['name']} | "
                f"{item['width']:.1f}x"
                f"{item['height']:.1f}px | "
                f"aspect={item['aspect']:.3f} | "
                f"offset={item['offset']:+d}°"
            )

    print("\n========== PLANNING RESULT ==========")

    total = sum(
        len(items)
        for items in selections.values()
    )

    print("Selected:", total, "/ 24")

    if total != 24:
        print(
            "PLANNING INCOMPLETE. "
            "Do not start capture."
        )
        return

    print("All categories have sufficient viewpoints.")
    print("No images have been captured or modified.")


if __name__ == "__main__":
    main()

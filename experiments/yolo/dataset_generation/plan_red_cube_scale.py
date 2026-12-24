import argparse
import json
import math
from pathlib import Path

import numpy as np

import generate_labels as geometry


# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = SCRIPT_DIR / "red_cube_scale_manifest.json"

RED_CUBE_CENTER = np.array([4.0, -5.0, 0.5])
DRONE_Z = -0.013

HEIGHT_BANDS = [
    (250, 300),
    (300, 350),
    (350, 400),
    (400, 450),
    (450, 500),
]

SAMPLES_PER_BAND = 6
IMAGE_MARGIN = 15.0

RADII = np.arange(1.0, 4.51, 0.15)
AZIMUTHS = range(0, 360, 10)
YAW_OFFSETS = [-20, -10, 0, 10, 20]

D_POSITION = np.array([2.75, -3.4375, -0.013])
D_EXCLUSION_DISTANCE = 0.35


# ============================================================
# ORIENTATION
# ============================================================

def yaw_to_quaternion(yaw_degrees):
    half_angle = math.radians(yaw_degrees) / 2.0

    return [
        0.0,
        0.0,
        math.sin(half_angle),
        math.cos(half_angle),
    ]


def wrap_angle(angle):
    return (angle + 180.0) % 360.0 - 180.0


def calculate_target_yaw(position):
    dx = RED_CUBE_CENTER[0] - position[0]
    dy = RED_CUBE_CENTER[1] - position[1]

    return math.degrees(math.atan2(dy, dx))


# ============================================================
# PROJECTION
# ============================================================

def inspect_candidate(position, yaw):
    quaternion = yaw_to_quaternion(yaw)

    camera_position, camera_rotation = (
        geometry.calculate_camera_pose(
            np.asarray(position, dtype=np.float64),
            np.asarray(quaternion, dtype=np.float64),
        )
    )

    pixels = geometry.project_obstacle_to_image(
        "red_cube",
        geometry.OBSTACLES["red_cube"],
        camera_position,
        camera_rotation,
    )

    if pixels is None:
        return None

    box = geometry.generate_bbox(pixels)

    if box is None:
        return None

    left, top, right, bottom = map(float, box)

    if (
        left < IMAGE_MARGIN
        or top < IMAGE_MARGIN
        or right > geometry.WIDTH - IMAGE_MARGIN
        or bottom > geometry.HEIGHT - IMAGE_MARGIN
    ):
        return None

    width = right - left
    height = bottom - top

    if width <= 0 or height <= 0:
        return None

    return {
        "position": list(map(float, position)),
        "quaternion": quaternion,
        "yaw": float(yaw),
        "width": width,
        "height": height,
        "center_x": (left + right) / 2.0,
        "center_y": (top + bottom) / 2.0,
    }


# ============================================================
# CANDIDATE GENERATION
# ============================================================

def generate_candidates():
    candidates = []

    for radius in RADII:
        for azimuth in AZIMUTHS:
            angle = math.radians(azimuth)

            position = np.array([
                RED_CUBE_CENTER[0] + radius * math.cos(angle),
                RED_CUBE_CENTER[1] + radius * math.sin(angle),
                DRONE_Z,
            ])

            if (
                np.linalg.norm(position - D_POSITION)
                < D_EXCLUSION_DISTANCE
            ):
                continue

            target_yaw = calculate_target_yaw(position)

            for offset in YAW_OFFSETS:
                yaw = wrap_angle(target_yaw + offset)

                candidate = inspect_candidate(position, yaw)

                if candidate is None:
                    continue

                if not any(
                    low <= candidate["height"] < high
                    for low, high in HEIGHT_BANDS
                ):
                    continue

                candidate["azimuth"] = azimuth
                candidate["yaw_offset"] = offset

                candidates.append(candidate)

    return candidates


# ============================================================
# DIVERSITY SELECTION
# ============================================================

def select_band(candidates, low, high, band_index):
    pool = [
        item for item in candidates
        if low <= item["height"] < high
    ]

    selected = []

    for index in range(SAMPLES_PER_BAND):

        # Rotate the target viewing directions between bands.
        target_azimuth = (
            index * 360.0 / SAMPLES_PER_BAND
            + band_index * 20.0
        ) % 360.0

        # Distribute the cube across the image.
        horizontal_fractions = [
            0.30, 0.70, 0.40, 0.60, 0.35, 0.65
        ]

        target_center_x = (
            geometry.WIDTH
            * horizontal_fractions[
                (index + band_index) % SAMPLES_PER_BAND
            ]
        )

        target_height = (low + high) / 2.0

        def score(item):
            angular_error = abs(
                wrap_angle(
                    item["azimuth"] - target_azimuth
                )
            )

            horizontal_error = abs(
                item["center_x"] - target_center_x
            )

            height_error = abs(
                item["height"] - target_height
            )

            return (
                angular_error
                + horizontal_error / 15.0
                + height_error / 5.0
            )

        if not pool:
            break

        best = min(pool, key=score)
        selected.append(best)

        best_position = np.array(best["position"])

        # Reject near-identical poses within this band.
        pool = [
            item for item in pool
            if (
                np.linalg.norm(
                    np.array(item["position"]) - best_position
                ) > 0.08
                or abs(
                    wrap_angle(item["yaw"] - best["yaw"])
                ) > 5.0
            )
        ]

    return selected


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plan offline red-cube scale viewpoints."
    )

    parser.add_argument(
        "--write",
        action="store_true",
        help="Write the manifest after successful validation.",
    )

    args = parser.parse_args()

    print("\n========== RED CUBE SCALE PLANNER ==========")
    print("Offline geometry only. No Gazebo connection.")

    candidates = generate_candidates()

    print("Valid candidates:", len(candidates))

    manifest = []

    for band_index, (low, high) in enumerate(HEIGHT_BANDS):
        selected = select_band(
            candidates,
            low,
            high,
            band_index,
        )

        print(
            f"\nHeight band {low}-{high}px: "
            f"{len(selected)}/{SAMPLES_PER_BAND}"
        )

        for index, candidate in enumerate(selected, start=1):
            item = dict(candidate)

            item["name"] = f"scale_h{low}_{index:02d}"
            item["height_band"] = f"{low}-{high}"

            manifest.append(item)

            x, y, z = item["position"]

            print(
                f"  {item['name']} | "
                f"XYZ=({x:.3f}, {y:.3f}, {z:.3f}) | "
                f"yaw={item['yaw']:.1f}° | "
                f"azimuth={item['azimuth']}° | "
                f"offset={item['yaw_offset']:+d}° | "
                f"bbox={item['width']:.1f}"
                f"x{item['height']:.1f}px | "
                f"center_x={item['center_x']:.1f}"
            )

    expected = len(HEIGHT_BANDS) * SAMPLES_PER_BAND

    print("\n========== PLANNING RESULT ==========")
    print("Selected:", len(manifest), "/", expected)

    if len(manifest) != expected:
        print("PLANNING INCOMPLETE. No manifest written.")
        raise SystemExit(1)

    if len({item["name"] for item in manifest}) != expected:
        raise RuntimeError("Duplicate sample names.")

    print("All height bands populated.")
    print("Diagnostic D exclusion applied.")

    if args.write:
        if MANIFEST_PATH.exists():
            raise FileExistsError(
                f"Manifest already exists: {MANIFEST_PATH}"
            )

        MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=2) + "\n"
        )

        print("Manifest written:", MANIFEST_PATH)
    else:
        print("Dry-run only. No files written.")

    print("No images captured.")
    print("No Gazebo model movement.")
    print("No training dataset changes.")


if __name__ == "__main__":
    main()

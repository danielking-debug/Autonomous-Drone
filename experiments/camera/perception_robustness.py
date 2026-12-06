import cv2
import numpy as np
from pathlib import Path


# ============================================================
# AUTOMOU M5.4: PERCEPTION ROBUSTNESS EXPERIMENT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = BASE_DIR / "obstacle_scene.png"
OUTPUT_DIR = BASE_DIR / "results" / "robustness"

RANDOM_SEED = 42

# Gaussian noise parameters
NOISE_MEAN = 0
NOISE_STD = 20

# Motion blur parameters
MOTION_BLUR_SIZE = 15

# Shadow parameters
SHADOW_DARKNESS = 0.45

# Occlusion parameters
OCCLUSION_WIDTH = 100
OCCLUSION_HEIGHT = 180


def load_baseline():
    """Load and validate the original camera image."""

    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(
            f"Unable to load baseline image: {INPUT_IMAGE}"
        )

    if image.shape[:2] != (960, 1280):
        raise ValueError(
            f"Unexpected image dimensions: {image.shape}"
        )

    return image


def apply_gaussian_noise(image):
    """Simulate image sensor noise."""

    rng = np.random.default_rng(RANDOM_SEED)

    noise = rng.normal(
        NOISE_MEAN,
        NOISE_STD,
        image.shape
    )

    noisy_image = image.astype(np.float32) + noise

    return np.clip(
        noisy_image,
        0,
        255
    ).astype(np.uint8)


def apply_motion_blur(image):
    """Simulate directional camera motion."""

    kernel = np.zeros(
        (MOTION_BLUR_SIZE, MOTION_BLUR_SIZE),
        dtype=np.float32
    )

    kernel[MOTION_BLUR_SIZE // 2, :] = (
        1.0 / MOTION_BLUR_SIZE
    )

    return cv2.filter2D(
        image,
        -1,
        kernel
    )


def apply_shadow(image):
    """Simulate a large shadow across part of the scene."""

    result = image.copy()

    height, width = image.shape[:2]

    overlay = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    polygon = np.array(
        [[
            (width // 3, 0),
            (width - 100, 0),
            (width - 250, height),
            (width // 4, height)
        ]],
        dtype=np.int32
    )

    cv2.fillPoly(
        overlay,
        polygon,
        255
    )

    shadow_mask = overlay > 0

    result[shadow_mask] = (
        result[shadow_mask].astype(np.float32)
        * SHADOW_DARKNESS
    ).astype(np.uint8)

    return result


def apply_occlusion(image):
    """Simulate an object partially obstructing the camera."""

    result = image.copy()

    height, width = image.shape[:2]

    center_x = width // 2
    center_y = height // 2

    x1 = center_x - OCCLUSION_WIDTH // 2
    y1 = center_y - OCCLUSION_HEIGHT // 2

    x2 = x1 + OCCLUSION_WIDTH
    y2 = y1 + OCCLUSION_HEIGHT

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        (0, 0, 0),
        thickness=-1
    )

    return result


def save_image(name, image):
    """Save an experiment image and verify the result."""

    output_path = OUTPUT_DIR / f"{name}.png"

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:
        raise RuntimeError(
            f"Failed to save image: {output_path}"
        )

    print(
        f"Saved: {output_path.name} "
        f"| Dimensions: {image.shape[1]}x{image.shape[0]}"
    )


def main():
    print("===== AUTOMOU M5.4 PERCEPTION ROBUSTNESS =====")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = load_baseline()

    print(
        f"\nBaseline dimensions: "
        f"{baseline.shape[1]}x{baseline.shape[0]}"
    )

    experiments = {
        "baseline": baseline,
        "gaussian_noise": apply_gaussian_noise(baseline),
        "motion_blur": apply_motion_blur(baseline),
        "shadow": apply_shadow(baseline),
        "occlusion": apply_occlusion(baseline)
    }

    print("\n===== GENERATING TEST IMAGES =====")

    for name, image in experiments.items():
        save_image(name, image)

    print("\n===== EXPERIMENT GENERATION COMPLETE =====")
    print(f"Total images: {len(experiments)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

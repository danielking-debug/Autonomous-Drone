import csv
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(
    "experiments/camera/results/robustness/wavelet_gazebo_validation"
)

IMAGE_PATH = BASE_DIR / "gazebo_baseline.png"
OUTPUT_PATH = BASE_DIR / "noise_resistant_sharpness.csv"

BACKGROUND_ROI = (0, 650, 300, 250)

SHAPES = {
    "CYLINDER": (42, 388, 111, 120),
    "CUBE": (1198, 371, 82, 142),
}

OCCUPANCY_LEVELS = [10, 20]
NOISE_LEVELS = [0, 10, 20]
BLUR_KERNELS = [1, 3, 7, 15]
MEDIAN_KERNELS = [1, 3, 5]
SEEDS = range(10)


def crop(image, region):
    x, y, w, h = region
    return image[y:y + h, x:x + w]


def extract_shape(image, region):
    patch = crop(image, region)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([90, 40, 40]),
        np.array([179, 255, 255])
    )

    if cv2.countNonZero(mask) < 10:
        mask = cv2.inRange(
            hsv,
            np.array([0, 40, 40]),
            np.array([10, 255, 255])
        )

    return gray, mask


def irregular_shape():
    texture = np.full((120, 120), 128, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)

    points = np.array([
        [20, 15], [95, 25], [80, 65],
        [105, 100], [35, 95], [10, 55]
    ])

    cv2.fillPoly(mask, [points], 255)
    texture[mask > 0] = 180

    return texture, mask


def insert_shape(background, texture, mask, occupancy):
    scene = background.copy()

    target_area = int(scene.size * occupancy / 100)
    original_area = max(cv2.countNonZero(mask), 1)

    scale = np.sqrt(target_area / original_area)

    new_w = max(1, int(texture.shape[1] * scale))
    new_h = max(1, int(texture.shape[0] * scale))

    texture = cv2.resize(
        texture, (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    mask = cv2.resize(
        mask, (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    new_w = min(new_w, scene.shape[1])
    new_h = min(new_h, scene.shape[0])

    texture = texture[:new_h, :new_w]
    mask = mask[:new_h, :new_w]

    x = (scene.shape[1] - new_w) // 2
    y = (scene.shape[0] - new_h) // 2

    roi = scene[y:y + new_h, x:x + new_w]
    roi[mask > 0] = texture[mask > 0]

    actual_occupancy = cv2.countNonZero(mask) / scene.size * 100

    return scene, actual_occupancy


def tenengrad(gray):
    gray = gray.astype(np.float32)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    return float(np.mean(gx ** 2 + gy ** 2))


def laplacian_variance(gray):
    return float(
        cv2.Laplacian(
            gray.astype(np.float32),
            cv2.CV_32F
        ).var()
    )


def main():
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    background = cv2.cvtColor(
        crop(image, BACKGROUND_ROI),
        cv2.COLOR_BGR2GRAY
    )

    shapes = {
        name: extract_shape(image, region)
        for name, region in SHAPES.items()
    }

    shapes["IRREGULAR"] = irregular_shape()

    results = []

    for shape_name, (texture, mask) in shapes.items():
        for occupancy in OCCUPANCY_LEVELS:

            scene, actual_occupancy = insert_shape(
                background, texture, mask, occupancy
            )

            for seed in SEEDS:
                rng = np.random.default_rng(seed)

                noise_samples = rng.normal(
                    0, 20, scene.shape
                )

                for noise_level in NOISE_LEVELS:

                    noisy = np.clip(
                        scene.astype(np.float32)
                        + noise_samples * (noise_level / 20),
                        0, 255
                    ).astype(np.uint8)

                    actual_noise = (
                        noisy.astype(np.float32)
                        - scene.astype(np.float32)
                    )

                    for blur_kernel in BLUR_KERNELS:

                        if blur_kernel == 1:
                            blurred = noisy
                        else:
                            blurred = cv2.GaussianBlur(
                                noisy,
                                (blur_kernel, blur_kernel),
                                0
                            )

                        for median_kernel in MEDIAN_KERNELS:

                            if median_kernel == 1:
                                processed = blurred
                            else:
                                processed = cv2.medianBlur(
                                    blurred,
                                    median_kernel
                                )

                            results.append({
                                "shape": shape_name,
                                "occupancy": occupancy,
                                "actual_occupancy": actual_occupancy,
                                "seed": seed,
                                "noise_level": noise_level,
                                "blur_kernel": blur_kernel,
                                "median_kernel": median_kernel,
                                "actual_pixel_sigma": float(
                                    np.std(actual_noise)
                                ),
                                "tenengrad": tenengrad(processed),
                                "laplacian_variance": laplacian_variance(
                                    processed
                                ),
                            })

    with OUTPUT_PATH.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("=" * 70)
    print("M5.4.7.19 NOISE-RESISTANT SHARPNESS")
    print("=" * 70)
    print("Shapes:", list(shapes))
    print("Noise levels:", NOISE_LEVELS)
    print("Blur kernels:", BLUR_KERNELS)
    print("Median kernels:", MEDIAN_KERNELS)
    print("Measurements:", len(results))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

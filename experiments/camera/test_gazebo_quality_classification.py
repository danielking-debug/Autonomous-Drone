import csv
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path("experiments/camera/results/robustness/wavelet_gazebo_validation")

IMAGE_PATH = BASE_DIR / "gazebo_baseline.png"
OUTPUT_PATH = BASE_DIR / "quality_classification_results.csv"

BACKGROUND_ROI = (0, 650, 300, 250)

SHAPES = {
    "CYLINDER": (42, 388, 111, 120),
    "CUBE": (1198, 371, 82, 142),
}

OCCUPANCY_LEVELS = [10, 20]
NOISE_LEVELS = [0, 10, 20]
BLUR_KERNELS = [1, 3, 7, 15]
SEEDS = range(10)


def crop(image, region):
    x, y, w, h = region
    return image[y:y + h, x:x + w]


def extract_shape(image, region):
    patch = crop(image, region)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

    # Extract the dominant coloured object.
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
        [20, 15],
        [95, 25],
        [80, 65],
        [105, 100],
        [35, 95],
        [10, 55],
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

    resized_texture = cv2.resize(
        texture, (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    resized_mask = cv2.resize(
        mask, (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    new_w = min(new_w, scene.shape[1])
    new_h = min(new_h, scene.shape[0])

    resized_texture = resized_texture[:new_h, :new_w]
    resized_mask = resized_mask[:new_h, :new_w]

    x = (scene.shape[1] - new_w) // 2
    y = (scene.shape[0] - new_h) // 2

    roi = scene[y:y + new_h, x:x + new_w]
    roi[resized_mask > 0] = resized_texture[resized_mask > 0]

    actual_occupancy = (
        cv2.countNonZero(resized_mask) / scene.size * 100
    )

    return scene, actual_occupancy


def diagonal_haar(gray):
    h = gray.shape[0] - gray.shape[0] % 2
    w = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:h, :w].astype(np.float32)

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    return (a - b - c + d) / 2


def estimate_wavelet(coefficients):
    median = np.median(coefficients)

    q25, q75 = np.percentile(
        coefficients, [25, 75]
    )

    return {
        "wavelet_mad_sigma": float(
            np.median(np.abs(coefficients - median))
            / 0.67448975
        ),
        "wavelet_std": float(np.std(coefficients)),
        "wavelet_iqr_sigma": float(
            (q75 - q25) / 1.349
        ),
    }


def calculate_metrics(image):
    gray = image.astype(np.float32)

    coefficients = diagonal_haar(gray)

    wavelet = estimate_wavelet(coefficients)

    gx = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3
    )

    tenengrad = float(
        np.mean(gx ** 2 + gy ** 2)
    )

    laplacian_variance = float(
        cv2.Laplacian(
            gray, cv2.CV_32F
        ).var()
    )

    return {
        **wavelet,
        "tenengrad": tenengrad,
        "laplacian_variance": laplacian_variance,
    }


def classify(noise_level, blur_kernel):
    if noise_level == 0 and blur_kernel == 1:
        return "CLEAN"

    if noise_level > 0 and blur_kernel == 1:
        return "NOISE_ONLY"

    if noise_level == 0 and blur_kernel > 1:
        return "BLUR_ONLY"

    return "NOISE_AND_BLUR"


def main():
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    background = cv2.cvtColor(
        crop(image, BACKGROUND_ROI),
        cv2.COLOR_BGR2GRAY
    )

    shapes = {}

    for name, region in SHAPES.items():
        shapes[name] = extract_shape(image, region)

    shapes["IRREGULAR"] = irregular_shape()

    results = []

    for shape_name, (texture, mask) in shapes.items():
        for occupancy in OCCUPANCY_LEVELS:

            scene, actual_occupancy = insert_shape(
                background,
                texture,
                mask,
                occupancy
            )

            for seed in SEEDS:

                # Generate one noise realization per seed.
                # Reuse it across blur levels for matched comparisons.
                rng = np.random.default_rng(seed)

                noise_samples = rng.normal(
                    0, max(NOISE_LEVELS), scene.shape
                )

                for noise_level in NOISE_LEVELS:

                    noisy = np.clip(
                        scene.astype(np.float32)
                        + noise_samples * (noise_level / max(NOISE_LEVELS)),
                        0,
                        255
                    ).astype(np.uint8)

                    actual_noise = (
                        noisy.astype(np.float32)
                        - scene.astype(np.float32)
                    )

                    for blur_kernel in BLUR_KERNELS:

                        if blur_kernel == 1:
                            processed = noisy
                        else:
                            processed = cv2.GaussianBlur(
                                noisy,
                                (blur_kernel, blur_kernel),
                                0
                            )

                        metrics = calculate_metrics(processed)

                        results.append({
                            "shape": shape_name,
                            "target_occupancy": occupancy,
                            "actual_occupancy": actual_occupancy,
                            "seed": seed,
                            "noise_level": noise_level,
                            "blur_kernel": blur_kernel,
                            "condition": classify(
                                noise_level,
                                blur_kernel
                            ),
                            "actual_pixel_sigma": float(
                                np.std(actual_noise)
                            ),
                            **metrics,
                        })

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("=" * 75)
    print("M5.4.7.16 IMAGE QUALITY CLASSIFICATION")
    print("=" * 75)

    print("Shapes:", list(shapes))
    print("Occupancies:", OCCUPANCY_LEVELS)
    print("Noise levels:", NOISE_LEVELS)
    print("Blur kernels:", BLUR_KERNELS)
    print("Measurements:", len(results))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

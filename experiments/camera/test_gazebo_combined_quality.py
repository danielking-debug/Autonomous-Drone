import csv
import cv2
import numpy as np

from pathlib import Path


BASE = (
    Path(__file__).resolve().parent
    / "results/robustness/wavelet_gazebo_validation"
)

IMAGE_PATH = BASE / "gazebo_baseline.png"
OUTPUT_PATH = BASE / "combined_quality_results.csv"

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
    return image[y:y+h, x:x+w]


def extract_shape(image, region, name):
    bgr = crop(image, region)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    if name == "CYLINDER":
        mask = cv2.inRange(
            hsv, np.array([105, 40, 40]),
            np.array([135, 255, 255])
        )
    else:
        low = cv2.inRange(
            hsv, np.array([0, 20, 20]),
            np.array([5, 255, 255])
        )
        high = cv2.inRange(
            hsv, np.array([175, 20, 20]),
            np.array([179, 255, 255])
        )
        mask = cv2.bitwise_or(low, high)

    points = cv2.findNonZero(mask)
    if points is None:
        raise RuntimeError(f"No mask found for {name}")

    x, y, w, h = cv2.boundingRect(points)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    return gray[y:y+h, x:x+w], mask[y:y+h, x:x+w]


def irregular_shape():
    mask = np.zeros((120, 110), dtype=np.uint8)

    polygon = np.array([
        [12, 15], [75, 5], [105, 35],
        [85, 65], [100, 105], [40, 95],
        [5, 65]
    ])

    cv2.fillPoly(mask, [polygon], 255)

    texture = np.full((120, 110), 75, dtype=np.uint8)

    return texture, mask


def insert_shape(background, texture, mask, occupancy):
    result = background.copy()

    target_pixels = int(result.size * occupancy / 100)
    scale = np.sqrt(target_pixels / np.count_nonzero(mask))

    width = max(1, round(mask.shape[1] * scale))
    height = max(1, round(mask.shape[0] * scale))

    texture = cv2.resize(
        texture, (width, height),
        interpolation=cv2.INTER_AREA
    )
    mask = cv2.resize(
        mask, (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    x = (result.shape[1] - width) // 2
    y = (result.shape[0] - height) // 2

    region = result[y:y+height, x:x+width]
    active = mask > 0
    region[active] = texture[active]

    actual_occupancy = np.count_nonzero(mask) / result.size * 100

    return result, actual_occupancy


def haar_diagonal(gray):
    h = gray.shape[0] - gray.shape[0] % 2
    w = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:h, :w].astype(np.float32)

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    return (a - b - c + d) / 2


def measure_quality(gray):
    coefficients = haar_diagonal(gray)

    median = np.median(coefficients)
    q25, q75 = np.percentile(coefficients, [25, 75])

    mad_sigma = (
        np.median(np.abs(coefficients - median))
        / 0.67448975
    )

    gx = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3
    )
    gy = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3
    )

    tenengrad = np.mean(gx ** 2 + gy ** 2)

    return {
        "wavelet_mad_sigma": float(mad_sigma),
        "wavelet_std": float(np.std(coefficients)),
        "wavelet_iqr_sigma": float((q75 - q25) / 1.349),
        "tenengrad": float(tenengrad),
        "laplacian_variance": float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        ),
    }


def main():
    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    background = cv2.cvtColor(
        crop(image, BACKGROUND_ROI),
        cv2.COLOR_BGR2GRAY
    )

    shapes = {
        name: extract_shape(image, region, name)
        for name, region in SHAPES.items()
    }
    shapes["IRREGULAR"] = irregular_shape()

    results = []

    for shape_name, (texture, mask) in shapes.items():
        for occupancy in OCCUPANCY_LEVELS:

            scene, actual_occupancy = insert_shape(
                background, texture, mask, occupancy
            )

            for noise_level in NOISE_LEVELS:
                for blur_kernel in BLUR_KERNELS:
                    for seed in SEEDS:

                        rng = np.random.default_rng(seed)

                        noisy = np.clip(
                            scene.astype(np.float32)
                            + rng.normal(
                                0, noise_level, scene.shape
                            ),
                            0, 255
                        ).astype(np.uint8)

                        actual_sigma = float(np.std(
                            noisy.astype(np.float32)
                            - scene.astype(np.float32)
                        ))

                        if blur_kernel > 1:
                            processed = cv2.GaussianBlur(
                                noisy,
                                (blur_kernel, blur_kernel),
                                0
                            )
                        else:
                            processed = noisy

                        measurements = measure_quality(processed)

                        results.append({
                            "shape": shape_name,
                            "occupancy": actual_occupancy,
                            "noise_level": noise_level,
                            "blur_kernel": blur_kernel,
                            "seed": seed,
                            "actual_noise_sigma": actual_sigma,
                            **measurements,
                        })

    with open(OUTPUT_PATH, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("=" * 75)
    print("M5.4.7.15 COMBINED IMAGE QUALITY")
    print("=" * 75)
    print("Shapes:", list(shapes))
    print("Noise levels:", NOISE_LEVELS)
    print("Blur kernels:", BLUR_KERNELS)
    print("Measurements:", len(results))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()


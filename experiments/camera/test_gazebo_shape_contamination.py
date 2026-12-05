import csv
import cv2
import numpy as np

from pathlib import Path


BASE = (
    Path(__file__).resolve().parent
    / "results/robustness/wavelet_gazebo_validation"
)

IMAGE_PATH = BASE / "gazebo_baseline.png"
OUTPUT_PATH = BASE / "shape_contamination_results.csv"

BACKGROUND_ROI = (0, 650, 300, 250)

SHAPES = {
    "CYLINDER": (42, 388, 111, 120),
    "CUBE": (1198, 371, 82, 142),
}

OCCUPANCY_LEVELS = [0, 5, 10, 20]
NOISE_LEVELS = [0, 10, 20]
SEEDS = range(10)


def crop(image, region):
    x, y, w, h = region
    return image[y:y + h, x:x + w]


def make_shape(image, region, kind):
    bgr = crop(image, region)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    if kind == "CYLINDER":
        mask = cv2.inRange(
            hsv,
            np.array([105, 40, 40]),
            np.array([135, 255, 255])
        )
    else:
        low = cv2.inRange(
            hsv,
            np.array([0, 20, 20]),
            np.array([5, 255, 255])
        )
        high = cv2.inRange(
            hsv,
            np.array([175, 20, 20]),
            np.array([179, 255, 255])
        )
        mask = cv2.bitwise_or(low, high)

    points = cv2.findNonZero(mask)

    if points is None:
        raise RuntimeError(f"No object pixels found for {kind}")

    x, y, w, h = cv2.boundingRect(points)

    return (
        cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[y:y+h, x:x+w],
        mask[y:y+h, x:x+w]
    )


def make_irregular_shape():
    shape = np.zeros((120, 110), dtype=np.uint8)

    polygon = np.array([
        [12, 15], [75, 5], [105, 35],
        [85, 65], [100, 105], [40, 95],
        [5, 65]
    ])

    cv2.fillPoly(shape, [polygon], 255)

    texture = np.full((120, 110), 75, dtype=np.uint8)

    return texture, shape


def resize_to_occupancy(texture, mask, roi_shape, target_percent):
    target_pixels = int(
        roi_shape[0] * roi_shape[1] * target_percent / 100
    )

    original_pixels = np.count_nonzero(mask)

    if target_pixels == 0:
        return None, None

    scale = np.sqrt(target_pixels / original_pixels)

    width = max(1, round(mask.shape[1] * scale))
    height = max(1, round(mask.shape[0] * scale))

    resized_texture = cv2.resize(
        texture, (width, height),
        interpolation=cv2.INTER_AREA
    )

    resized_mask = cv2.resize(
        mask, (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    return resized_texture, resized_mask


def haar_diagonal(gray):
    h = gray.shape[0] - gray.shape[0] % 2
    w = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:h, :w].astype(np.float32)

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    return (a - b - c + d) / 2


def estimate(coefficients):
    median = np.median(coefficients)
    q25, q75 = np.percentile(coefficients, [25, 75])

    return {
        "mad_sigma": np.median(
            np.abs(coefficients - median)
        ) / 0.67448975,
        "std": np.std(coefficients),
        "rms": np.sqrt(np.mean(coefficients ** 2)),
        "iqr_sigma": (q75 - q25) / 1.349,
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
        name: make_shape(image, region, name)
        for name, region in SHAPES.items()
    }

    shapes["IRREGULAR"] = make_irregular_shape()

    results = []

    for shape_name, (texture, mask) in shapes.items():

        for target in OCCUPANCY_LEVELS:

            scene = background.copy()

            if target:
                resized_texture, resized_mask = resize_to_occupancy(
                    texture, mask, scene.shape, target
                )

                h, w = resized_mask.shape

                if h > scene.shape[0] or w > scene.shape[1]:
                    raise ValueError("Object does not fit in ROI")

                x = (scene.shape[1] - w) // 2
                y = (scene.shape[0] - h) // 2

                region = scene[y:y+h, x:x+w]
                active = resized_mask > 0
                region[active] = resized_texture[active]

            occupancy = (
                np.count_nonzero(scene != background)
                / scene.size * 100
            )

            # Measure actual object-mask occupancy independently
            if target:
                occupancy = (
                    np.count_nonzero(resized_mask)
                    / scene.size * 100
                )

            for noise_level in NOISE_LEVELS:
                for seed in SEEDS:

                    rng = np.random.default_rng(seed)

                    noisy = np.clip(
                        scene.astype(np.float32)
                        + rng.normal(0, noise_level, scene.shape),
                        0, 255
                    ).astype(np.uint8)

                    actual_sigma = np.std(
                        noisy.astype(np.float32)
                        - scene.astype(np.float32)
                    )

                    coefficients = haar_diagonal(noisy)

                    results.append({
                        "shape": shape_name,
                        "target_occupancy": target,
                        "actual_occupancy": occupancy,
                        "noise_level": noise_level,
                        "seed": seed,
                        "actual_pixel_sigma": actual_sigma,
                        **estimate(coefficients),
                    })

    with open(OUTPUT_PATH, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("=" * 75)
    print("M5.4.7.13 MULTI-SHAPE CONTAMINATION")
    print("=" * 75)
    print("Shapes:", ", ".join(shapes))
    print("Occupancy levels:", OCCUPANCY_LEVELS)
    print("Noise levels:", NOISE_LEVELS)
    print("Measurements:", len(results))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

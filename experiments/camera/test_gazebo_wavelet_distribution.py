import csv
import cv2
import numpy as np

from collections import Counter
from pathlib import Path


CAMERA_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "wavelet_gazebo_validation"
    / "gazebo_baseline.png"
)

OUTPUT_DIR = (
    CAMERA_DIR
    / "results"
    / "robustness"
    / "wavelet_gazebo_validation"
)

CSV_PATH = OUTPUT_DIR / "coefficient_distribution.csv"


REGIONS = {
    "BLUE_CYLINDER": (22, 368, 151, 160),
    "BACKGROUND_TEXTURED": (0, 650, 300, 250),
    "BACKGROUND_UNIFORM": (0, 0, 300, 300),
    "FULL_FRAME": (0, 0, 1280, 960),
}


def load_image():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {INPUT_IMAGE}"
        )

    return image


def calculate_diagonal_coefficients(gray):
    gray = gray.astype(np.float32)

    height = gray.shape[0] - height_remainder(gray.shape[0])
    width = gray.shape[1] - height_remainder(gray.shape[1])

    gray = gray[:height, :width]

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    coefficients = (a - b - c + d) / 2.0

    return coefficients.ravel()


def height_remainder(value):
    return value % 2


def analyze_distribution(coefficients):
    median = np.median(coefficients)

    q25, q75 = np.percentile(
        coefficients,
        [25, 75]
    )

    counts = Counter(coefficients.tolist())

    most_common = counts.most_common(5)

    return {
        "coefficient_count": int(coefficients.size),
        "unique_values": int(len(counts)),
        "zero_percentage": float(
            np.mean(coefficients == 0) * 100
        ),
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "minimum": float(np.min(coefficients)),
        "maximum": float(np.max(coefficients)),
        "mean": float(np.mean(coefficients)),
        "std": float(np.std(coefficients)),
        "most_common_values": str(most_common),
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    image = load_image()

    rows = []

    print("=" * 75)
    print("M5.4.7.10.3 WAVELET COEFFICIENT DISTRIBUTION")
    print("=" * 75)

    print("\nInput image:", INPUT_IMAGE)
    print("Image dimensions:", image.shape)

    for region_name, region in REGIONS.items():
        x, y, width, height = region

        roi = image[
            y:y + height,
            x:x + width
        ]

        if roi.size == 0:
            raise ValueError(
                f"Region {region_name} is empty."
            )

        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        coefficients = calculate_diagonal_coefficients(gray)

        metrics = analyze_distribution(coefficients)

        rows.append({
            "region": region_name,
            **metrics,
        })

        print(f"\n{region_name}")
        print("-" * 50)

        for key, value in metrics.items():
            print(f"  {key:<24} {value}")

    with CSV_PATH.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 75)
    print("EXPERIMENT COMPLETE")
    print("=" * 75)

    print("Regions analyzed:", len(REGIONS))
    print("Total coefficients:", sum(
        row["coefficient_count"] for row in rows
    ))
    print("CSV:", CSV_PATH)


if __name__ == "__main__":
    main()

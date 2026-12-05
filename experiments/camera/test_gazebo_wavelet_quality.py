import csv
import cv2
import numpy as np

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

CSV_PATH = OUTPUT_DIR / "gazebo_wavelet_quality.csv"

REGIONS = {
    "BLUE_CYLINDER": (22, 368, 151, 160),
    "BACKGROUND_TEXTURED": (0, 650, 300, 250),
    "BACKGROUND_UNIFORM": (0, 0, 300, 300),
    "FULL_FRAME": (0, 0, 1280, 960),
}

MAD_SCALE = 0.67448975
IQR_SCALE = 1.349


def load_image():

    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    return image


def calculate_coefficients(gray):

    gray = gray.astype(np.float32)

    height = gray.shape[0] - gray.shape[0] % 2
    width = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:height, :width]

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    diagonal = (a - b - c + d) / 2.0

    return diagonal.ravel()


def calculate_estimators(coefficients):

    median = np.median(coefficients)

    mad = np.median(
        np.abs(coefficients - median)
    )

    q25, q75 = np.percentile(
        coefficients,
        [25, 75]
    )

    return {
        "iqr_sigma": float(
            (q75 - q25) / IQR_SCALE
        ),

        "mad_sigma": float(
            mad / MAD_SCALE
        ),

        "std": float(
            np.std(coefficients)
        ),

        "rms": float(
            np.sqrt(np.mean(coefficients ** 2))
        ),

        "coefficient_mean": float(
            np.mean(coefficients)
        ),

        "coefficient_count": int(
            coefficients.size
        ),
    }


def analyze_region(image, region):

    x, y, width, height = region

    roi = image[
        y:y + height,
        x:x + width
    ]

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    coefficients = calculate_coefficients(gray)

    estimators = calculate_estimators(
        coefficients
    )

    estimators.update({
        "gray_mean": float(np.mean(gray)),
        "gray_std": float(np.std(gray)),
    })

    return estimators


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    image = load_image()

    rows = []

    print("=" * 75)
    print("M5.4.7.10.2 GAZEBO WAVELET QUALITY VALIDATION")
    print("=" * 75)

    print("\n===== IMAGE INFORMATION =====")
    print("Input:", INPUT_IMAGE)
    print("Resolution:", image.shape[1], "x", image.shape[0])
    print("Data type:", image.dtype)

    print("\n===== REGION RESULTS =====")

    for region_name, region in REGIONS.items():

        metrics = analyze_region(
            image,
            region
        )

        row = {
            "region": region_name,
            **metrics,
        }

        rows.append(row)

        print(f"\n{region_name}")

        for metric, value in metrics.items():

            print(f"  {metric:<22} {value}")

    with CSV_PATH.open(
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n===== COMPLETE =====")
    print("Regions:", len(REGIONS))
    print("Measurements:", len(rows))
    print("CSV:", CSV_PATH)


if __name__ == "__main__":
    main()

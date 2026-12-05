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

OUTPUT_PATH = OUTPUT_DIR / "directional_wavelet_visualization.png"


def calculate_wavelet_bands(gray):

    gray = gray.astype(np.float32)

    height = gray.shape[0] - gray.shape[0] % 2
    width = gray.shape[1] - gray.shape[1] % 2

    gray = gray[:height, :width]

    a = gray[0::2, 0::2]
    b = gray[0::2, 1::2]
    c = gray[1::2, 0::2]
    d = gray[1::2, 1::2]

    horizontal = (a - b + c - d) / 2.0
    vertical = (a + b - c - d) / 2.0
    diagonal = (a - b - c + d) / 2.0

    return {
        "HORIZONTAL": np.abs(horizontal),
        "VERTICAL": np.abs(vertical),
        "DIAGONAL": np.abs(diagonal),
    }


def normalize_band(band):

    normalized = cv2.normalize(
        band,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return normalized.astype(np.uint8)


def main():

    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    bands = calculate_wavelet_bands(gray)

    visualizations = []

    for name, band in bands.items():

        normalized = normalize_band(band)

        enlarged = cv2.resize(
            normalized,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        colored = cv2.applyColorMap(
            enlarged,
            cv2.COLORMAP_JET
        )

        title = np.zeros(
            (40, image.shape[1], 3),
            dtype=np.uint8
        )

        cv2.putText(
            title,
            name,
            (20, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        panel = np.vstack([
            title,
            colored
        ])

        visualizations.append(panel)

    original_title = np.zeros(
        (40, image.shape[1], 3),
        dtype=np.uint8
    )

    cv2.putText(
        original_title,
        "ORIGINAL GAZEBO IMAGE",
        (20, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    original_panel = np.vstack([
        original_title,
        image
    ])

    combined = np.vstack([
        original_panel,
        *visualizations
    ])

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not cv2.imwrite(
        str(OUTPUT_PATH),
        combined
    ):
        raise RuntimeError("Failed to save visualization")

    print("=" * 70)
    print("GAZEBO DIRECTIONAL WAVELET VISUALIZATION")
    print("=" * 70)

    print("Original resolution:", image.shape[1], "x", image.shape[0])
    print("Panels:", len(visualizations) + 1)
    print("Output:", OUTPUT_PATH)
    print("Saved successfully.")


if __name__ == "__main__":
    main()

import csv
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(
    "experiments/camera/results/robustness/"
    "wavelet_gazebo_validation"
)

INPUT = BASE_DIR / "quality_classification_results.csv"
OUTPUT = BASE_DIR / "quality_relationships"

OUTPUT.mkdir(parents=True, exist_ok=True)


COLORS = {
    "CLEAN": "green",
    "NOISE_ONLY": "red",
    "BLUR_ONLY": "blue",
    "NOISE_AND_BLUR": "orange",
}


def main():
    with INPUT.open() as file:
        rows = list(csv.DictReader(file))

    plots = [
        ("wavelet_mad_sigma", "tenengrad",
         "Wavelet MAD", "Tenengrad",
         "wavelet_mad_vs_tenengrad.png"),

        ("wavelet_std", "tenengrad",
         "Wavelet STD", "Tenengrad",
         "wavelet_std_vs_tenengrad.png"),

        ("wavelet_mad_sigma", "laplacian_variance",
         "Wavelet MAD", "Laplacian Variance",
         "wavelet_mad_vs_laplacian.png"),
    ]

    for x_key, y_key, x_label, y_label, filename in plots:
        plt.figure(figsize=(9, 6))

        for condition, color in COLORS.items():
            selected = [
                row for row in rows
                if row["condition"] == condition
            ]

            x = [float(row[x_key]) for row in selected]
            y = [float(row[y_key]) for row in selected]

            plt.scatter(
                x, y,
                label=condition,
                alpha=0.65,
                s=20,
                color=color
            )

        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(f"{x_label} vs {y_label}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        path = OUTPUT / filename
        plt.savefig(path, dpi=150)
        plt.close()

        print("Saved:", path)

    print("\nTotal measurements:", len(rows))
    print("Conditions:", sorted(set(
        row["condition"] for row in rows
    )))


if __name__ == "__main__":
    main()

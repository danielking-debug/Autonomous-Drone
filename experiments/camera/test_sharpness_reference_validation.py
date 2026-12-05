import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

INPUT = Path(
    "experiments/camera/results/robustness/"
    "wavelet_gazebo_validation/noise_resistant_sharpness.csv"
)

OUTPUT = INPUT.parent / "sharpness_reference_validation.csv"

groups = defaultdict(list)

with INPUT.open(newline="") as file:
    for row in csv.DictReader(file):
        groups[
            (
                row["shape"],
                int(row["occupancy"]),
                int(row["seed"]),
                int(row["noise_level"]),
                int(row["blur_kernel"]),
                int(row["median_kernel"]),
            )
        ].append(row)

# Reference: same shape, occupancy and seed,
# with zero noise, no blur and no median filtering.
references = {}

for key, rows in groups.items():
    shape, occupancy, seed, noise, blur, med = key

    if noise == 0 and blur == 1 and med == 1:
        references[(shape, occupancy, seed)] = rows[0]

results = []

for key, rows in groups.items():
    shape, occupancy, seed, noise, blur, med = key

    reference = references.get((shape, occupancy, seed))

    if reference is None:
        continue

    row = rows[0]

    reference_tenengrad = float(reference["tenengrad"])
    reference_laplacian = float(reference["laplacian_variance"])

    current_tenengrad = float(row["tenengrad"])
    current_laplacian = float(row["laplacian_variance"])

    results.append({
        "shape": shape,
        "occupancy": occupancy,
        "seed": seed,
        "noise": noise,
        "blur": blur,
        "median": med,
        "tenengrad_error_pct": (
            abs(current_tenengrad - reference_tenengrad)
            / reference_tenengrad * 100
        ),
        "laplacian_error_pct": (
            abs(current_laplacian - reference_laplacian)
            / reference_laplacian * 100
            if reference_laplacian > 0 else 0
        ),
    })

summary = defaultdict(lambda: {
    "tenengrad": [],
    "laplacian": [],
})

for row in results:
    key = (
        row["noise"],
        row["blur"],
        row["median"],
    )

    summary[key]["tenengrad"].append(
        row["tenengrad_error_pct"]
    )

    summary[key]["laplacian"].append(
        row["laplacian_error_pct"]
    )

with OUTPUT.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print("=" * 75)
print("M5.4.7.20 SHARPNESS REFERENCE VALIDATION")
print("=" * 75)

print(
    "NOISE  BLUR  MEDIAN  TENENGRAD ERROR %  LAPLACIAN ERROR %"
)

for key in sorted(summary):
    noise, blur, med = key
    values = summary[key]

    print(
        f"{noise:5}  {blur:4}  {med:6}"
        f"  {median(values['tenengrad']):17.3f}"
        f"  {median(values['laplacian']):17.3f}"
    )

print("\nMeasurements:", len(results))
print("Groups:", len(summary))
print("Output:", OUTPUT)

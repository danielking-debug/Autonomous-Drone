import csv
from pathlib import Path
from collections import defaultdict

CSV_PATH = Path(
    "experiments/yolo/red_cube_analysis/red_cube_feature_analysis.csv"
)

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960
EDGE_TOLERANCE = 2

groups = defaultdict(list)

with CSV_PATH.open() as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise SystemExit("No analysis records found.")

print("========== VIEWPOINT ERROR ANALYSIS ==========")

for item in rows:
    width = float(item["gt_width_px"])
    height = float(item["gt_height_px"])
    cx = float(item["centre_x"])
    cy = float(item["centre_y"])

    aspect_ratio = width / height if height else 0

    left = cx - width / 2
    right = cx + width / 2
    top = cy - height / 2
    bottom = cy + height / 2

    touches_left = left <= EDGE_TOLERANCE
    touches_right = right >= IMAGE_WIDTH - EDGE_TOLERANCE
    touches_top = top <= EDGE_TOLERANCE
    touches_bottom = bottom >= IMAGE_HEIGHT - EDGE_TOLERANCE

    edge_count = sum([
        touches_left,
        touches_right,
        touches_top,
        touches_bottom,
    ])

    name = item["image"].replace(".png", "")

    parts = name.split("_")
    viewpoint = "_".join(parts[1:4]) if len(parts) >= 4 else "unknown"

    status = item["status"]

    groups[status].append({
        "image": item["image"],
        "viewpoint": viewpoint,
        "aspect_ratio": aspect_ratio,
        "width": width,
        "height": height,
        "centre_x": cx,
        "centre_y": cy,
        "edge_count": edge_count,
        "touches_right": touches_right,
        "touches_left": touches_left,
        "touches_top": touches_top,
        "touches_bottom": touches_bottom,
        "confidence": float(item["confidence"]),
        "iou": float(item["IoU"]),
    })

    print(f"\n{item['image']}")
    print(f"  Result:          {status}")
    print(f"  Aspect ratio:    {aspect_ratio:.3f}")
    print(f"  Dimensions:      {width:.1f} x {height:.1f}px")
    print(f"  Centre:          ({cx:.1f}, {cy:.1f})")
    print(f"  Edges touched:   {edge_count}")
    print(f"  Right boundary:  {touches_right}")
    print(f"  Confidence:      {float(item['confidence']):.4f}")
    print(f"  IoU:             {float(item['IoU']):.4f}")

print("\n========== GROUP COMPARISON ==========")

for status, records in groups.items():
    if not records:
        continue

    print(f"\n{status} ({len(records)} samples)")

    print(
        "  Mean aspect ratio:",
        f"{sum(r['aspect_ratio'] for r in records) / len(records):.3f}"
    )

    print(
        "  Mean width:",
        f"{sum(r['width'] for r in records) / len(records):.1f}px"
    )

    print(
        "  Mean height:",
        f"{sum(r['height'] for r in records) / len(records):.1f}px"
    )

    print(
        "  Right-edge samples:",
        sum(r["touches_right"] for r in records)
    )

    print(
        "  Mean confidence:",
        f"{sum(r['confidence'] for r in records) / len(records):.4f}"
    )

print("\n========== EDGE-CLIPPING COMPARISON ==========")

for status, records in groups.items():
    edge_samples = sum(r["edge_count"] > 0 for r in records)

    print(
        f"{status}: {edge_samples}/{len(records)} "
        "touch at least one image boundary"
    )

print("\n========== ANALYSIS COMPLETE ==========")

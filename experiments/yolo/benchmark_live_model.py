#!/usr/bin/env python3

import time
import statistics
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "runs/detect/experiments/yolo/training/"
    "polygon_corrected_10_epochs/weights/best.pt"
)

IMAGE_DIR = (
    ROOT / "experiments/yolo/dataset_generation/"
    "dataset_split/images/test"
)

RESOLUTIONS = [416, 320, 256]
THREAD_COUNTS = [1, 2]
WARMUP = 1
ITERATIONS = 4


def main():
    print("=" * 65)
    print("M6.4.25: CPU INFERENCE CONFIGURATION COMPARISON")
    print("=" * 65)

    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)

    images = sorted(IMAGE_DIR.glob("*.png"))

    if not images:
        raise RuntimeError("No test images found.")

    image = cv2.imread(str(images[0]))

    if image is None:
        raise RuntimeError("Could not load test image.")

    print(f"Model: {MODEL_PATH}")
    print(f"Test image: {images[0].name}")
    print(f"PyTorch: {torch.__version__}")

    model = YOLO(str(MODEL_PATH))
    results_summary = []

    for threads in THREAD_COUNTS:
        torch.set_num_threads(threads)

        print(f"\n{'=' * 65}")
        print(f"CPU THREADS: {threads}")
        print("=" * 65)

        for size in RESOLUTIONS:
            print(f"\nTesting resolution: {size}")

            for _ in range(WARMUP):
                model.predict(
                    source=image,
                    imgsz=size,
                    conf=0.25,
                    device="cpu",
                    verbose=False,
                )

            latencies = []
            detection_count = 0

            for _ in range(ITERATIONS):
                start = time.perf_counter()

                result = model.predict(
                    source=image,
                    imgsz=size,
                    conf=0.25,
                    device="cpu",
                    verbose=False,
                )

                elapsed = (time.perf_counter() - start) * 1000
                latencies.append(elapsed)
                detection_count = len(result[0].boxes)

            average = statistics.mean(latencies)
            median = statistics.median(latencies)

            results_summary.append({
                "threads": threads,
                "resolution": size,
                "average": average,
                "median": median,
                "fps": 1000 / average,
                "detections": detection_count,
            })

            print(
                f"Average: {average:.2f} ms | "
                f"Median: {median:.2f} ms | "
                f"FPS: {1000 / average:.2f} | "
                f"Detections: {detection_count}"
            )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print(
        f"{'Threads':<10}{'Image':<12}"
        f"{'Average ms':<15}{'FPS':<12}{'Detections'}"
    )

    for result in results_summary:
        print(
            f"{result['threads']:<10}"
            f"{result['resolution']:<12}"
            f"{result['average']:<15.2f}"
            f"{result['fps']:<12.2f}"
            f"{result['detections']}"
        )


if __name__ == "__main__":
    main()

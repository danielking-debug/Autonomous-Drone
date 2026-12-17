import argparse
import math
from pathlib import Path

from ultralytics import YOLO


# ==========================================
# CAMERA CALIBRATION
# ==========================================

FX = 539.9363
FY = 539.9364

CX = 640.0
CY = 480.0

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960


# ==========================================
# BEARING ESTIMATION
# ==========================================

def estimate_bearing(box):
    """
    Estimate horizontal and vertical bearing
    from a YOLO bounding box.

    Camera optical convention:
        X = right
        Y = down
        Z = forward

    Returned vertical angle:
        Positive = upwards
        Negative = downwards
    """

    x1, y1, x2, y2 = box

    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    horizontal_rad = math.atan2(
        center_x - CX,
        FX,
    )

    vertical_rad = math.atan2(
        CY - center_y,
        FY,
    )

    horizontal_deg = math.degrees(horizontal_rad)
    vertical_deg = math.degrees(vertical_rad)

    return {
        "center_x": center_x,
        "center_y": center_y,
        "horizontal_deg": horizontal_deg,
        "vertical_deg": vertical_deg,
    }


# ==========================================
# YOLO DETECTION
# ==========================================

def detect_obstacles(model_path, image_path, confidence):

    model = YOLO(model_path)

    results = model.predict(
        source=str(image_path),
        imgsz=416,
        conf=confidence,
        device="cpu",
        verbose=False,
    )

    detections = []

    for result in results:

        for detection in result.boxes:

            box = detection.xyxy[0].tolist()

            class_id = int(detection.cls[0])
            score = float(detection.conf[0])

            class_name = model.names[class_id]

            bearing = estimate_bearing(box)

            detections.append({
                "class": class_name,
                "confidence": score,
                "box": box,
                **bearing,
            })

    return detections


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Estimate obstacle bearing from YOLO detections."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to input image",
    )

    parser.add_argument(
        "--model",
        default=(
            "runs/detect/experiments/yolo/training/"
            "baseline_10_epochs/weights/best.pt"
        ),
        help="Path to trained YOLO model",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold",
    )

    args = parser.parse_args()

    image_path = Path(args.image)
    model_path = Path(args.model)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    detections = detect_obstacles(
        model_path,
        image_path,
        args.conf,
    )

    print("\n========== OBSTACLE BEARINGS ==========")
    print(f"Image: {image_path}")
    print(f"Detections: {len(detections)}")

    if not detections:
        print("No obstacles detected.")

    for index, detection in enumerate(detections, start=1):

        print(f"\nObstacle {index}")
        print(f"Class: {detection['class']}")
        print(f"Confidence: {detection['confidence']:.4f}")

        print(
            f"Bounding box centre: "
            f"({detection['center_x']:.2f}, "
            f"{detection['center_y']:.2f})"
        )

        print(
            f"Horizontal bearing: "
            f"{detection['horizontal_deg']:+.2f} degrees"
        )

        print(
            f"Vertical bearing: "
            f"{detection['vertical_deg']:+.2f} degrees"
        )

    print("\n=======================================")


if __name__ == "__main__":
    main()

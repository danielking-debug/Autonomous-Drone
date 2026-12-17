import sys
import time

from pathlib import Path

import cv2
import numpy as np
import gz.transport

from gz.msgs import image_pb2, pose_v_pb2

SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_DIR))

from capture_dataset import (
    CameraReader,
    PoseReader,
    set_model_pose,
    WORLD,
    MODEL_NAME,
    CAMERA_TOPIC,
    POSE_TOPIC,
    IMAGE_DIR,
    LABEL_DIR,
    ANNOTATED_DIR,
    METADATA_DIR,
    save_sample,
)

POSITION = [0.0, 0.3, -0.013]
QUATERNION = [0.0, 0.0, 0.0, 1.0]

NAME = "partial_boundary_y03"


def main():

    for directory in [
        IMAGE_DIR,
        LABEL_DIR,
        ANNOTATED_DIR,
        METADATA_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    node = gz.transport.Node()

    camera = CameraReader(node)
    pose_reader = PoseReader(node)

    print("\nAUTOMOU PARTIAL VISIBILITY TEST")
    print("Target position:", POSITION)

    try:

        camera.start()
        pose_reader.start()

        pose_reader.pose_received.clear()

        set_model_pose(
            POSITION,
            QUATERNION,
        )

        actual_pose = pose_reader.wait_for_target(
            POSITION,
            QUATERNION,
        )

        print("Verified position:", actual_pose["position"])

        time.sleep(0.5)

        image = camera.capture_fresh()

        if image.shape[:2] != (960, 1280):
            raise RuntimeError(
                f"Unexpected image dimensions: {image.shape}"
            )

        save_sample(
            NAME,
            image,
            actual_pose,
            {
                "position": POSITION,
                "quaternion": QUATERNION,
            },
        )

        print("\nPARTIAL VISIBILITY CAPTURE COMPLETE")

    finally:

        camera.stop()
        pose_reader.stop()

        print("Gazebo subscriptions closed.")


if __name__ == "__main__":
    main()

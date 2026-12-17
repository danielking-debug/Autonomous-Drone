import json
import subprocess
import threading
import time
import sys

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import gz.transport

from gz.msgs import image_pb2
from gz.msgs import pose_v_pb2


# ============================================================
# IMPORT LABEL GENERATOR
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

CAMERA_DIR = Path(__file__).resolve().parents[2] / "camera"

sys.path.insert(0, str(SCRIPT_DIR))

import generate_labels as label_generator


# ============================================================
# CONFIGURATION
# ============================================================

WORLD = "automou_obstacles"

MODEL_NAME = "x500_mono_cam_0"

POSE_TOPIC = f"/world/{WORLD}/pose/info"

CAMERA_TOPIC = (
    f"/world/{WORLD}/model/{MODEL_NAME}/"
    "link/camera_link/sensor/imager/image"
)

SET_POSE_SERVICE = f"/world/{WORLD}/set_pose"

OUTPUT_DIR = SCRIPT_DIR / "staging"

IMAGE_DIR = OUTPUT_DIR / "images"
LABEL_DIR = OUTPUT_DIR / "labels"
ANNOTATED_DIR = OUTPUT_DIR / "annotated"
METADATA_DIR = OUTPUT_DIR / "metadata"

POSE_TIMEOUT = 15
IMAGE_TIMEOUT = 15

POSITION_TOLERANCE = 0.03
QUATERNION_TOLERANCE = 0.02


# ============================================================
# THREE INITIAL CAPTURE POSITIONS
# ============================================================

CAPTURE_POSITIONS = [

    {
        "name": "view_x0",
        "position": [0.0, 0.0, -0.013],
        "quaternion": [0.0, 0.0, 0.0, 1.0],
    },

    {
        "name": "view_x1",
        "position": [1.0, 0.0, -0.013],
        "quaternion": [0.0, 0.0, 0.0, 1.0],
    },

    {
        "name": "view_x2",
        "position": [2.0, 0.0, -0.013],
        "quaternion": [0.0, 0.0, 0.0, 1.0],
    },

]


# ============================================================
# IMAGE FORMAT DEFINITIONS
# ============================================================

FORMAT_VALUES = (
    image_pb2.Image.DESCRIPTOR
    .fields_by_name["pixel_format_type"]
    .enum_type.values_by_name
)

RGB_INT8 = FORMAT_VALUES["RGB_INT8"].number
BGR_INT8 = FORMAT_VALUES["BGR_INT8"].number
RGBA_INT8 = FORMAT_VALUES["RGBA_INT8"].number
BGRA_INT8 = FORMAT_VALUES["BGRA_INT8"].number


# ============================================================
# GAZEBO CAMERA READER
# ============================================================

class CameraReader:

    def __init__(self, node):

        self.node = node

        self.frame = None

        self.lock = threading.Lock()

        self.frame_received = threading.Event()

        self.active = False

    def callback(self, message):

        try:

            width = message.width
            height = message.height
            stride = message.step

            pixel_format = message.pixel_format_type

            if pixel_format == RGB_INT8:

                channels = 3
                conversion = cv2.COLOR_RGB2BGR

            elif pixel_format == BGR_INT8:

                channels = 3
                conversion = None

            elif pixel_format == RGBA_INT8:

                channels = 4
                conversion = cv2.COLOR_RGBA2BGR

            elif pixel_format == BGRA_INT8:

                channels = 4
                conversion = cv2.COLOR_BGRA2BGR

            else:

                return

            row_size = width * channels

            if stride == 0:

                stride = row_size

            if stride < row_size:

                return

            data = np.frombuffer(
                message.data,
                dtype=np.uint8,
            )

            expected_size = stride * height

            if data.size < expected_size:

                return

            data = data[:expected_size]

            image = data.reshape(
                height,
                stride,
            )

            image = image[:, :row_size]

            image = image.reshape(
                height,
                width,
                channels,
            )

            if conversion is not None:

                image = cv2.cvtColor(
                    image,
                    conversion,
                )

            with self.lock:

                self.frame = image.copy()

            self.frame_received.set()

        except Exception as error:

            print(
                "Camera callback error:",
                error,
            )

    def start(self):

        self.active = self.node.subscribe(
            image_pb2.Image,
            CAMERA_TOPIC,
            self.callback,
        )

        if not self.active:

            raise RuntimeError(
                "Camera subscription failed."
            )

        print("Camera subscription established.")

    def capture_fresh(self):

        self.frame_received.clear()

        print("Waiting for fresh camera frame...")

        if not self.frame_received.wait(
            timeout=IMAGE_TIMEOUT
        ):

            raise TimeoutError(
                "Camera image timeout."
            )

        with self.lock:

            if self.frame is None:

                raise RuntimeError(
                    "Empty camera frame."
                )

            return self.frame.copy()

    def stop(self):

        if self.active:

            self.node.unsubscribe(CAMERA_TOPIC)

            self.active = False


# ============================================================
# GAZEBO POSE READER
# ============================================================

class PoseReader:

    def __init__(self, node):

        self.node = node

        self.lock = threading.Lock()

        self.latest_pose = None

        self.pose_received = threading.Event()

        self.active = False

    def callback(self, message):

        for pose in message.pose:

            if pose.name != MODEL_NAME:

                continue

            result = {

                "position": [

                    pose.position.x,
                    pose.position.y,
                    pose.position.z,

                ],

                "quaternion": [

                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,

                ],

            }

            with self.lock:

                self.latest_pose = result

            self.pose_received.set()

            return

    def start(self):

        self.active = self.node.subscribe(
            pose_v_pb2.Pose_V,
            POSE_TOPIC,
            self.callback,
        )

        if not self.active:

            raise RuntimeError(
                "Gazebo pose subscription failed."
            )

        print("Pose subscription established.")

    def get_latest(self):

        with self.lock:

            if self.latest_pose is None:

                return None

            return {

                "position": (
                    self.latest_pose["position"].copy()
                ),

                "quaternion": (
                    self.latest_pose["quaternion"].copy()
                ),

            }

    def wait_for_target(
        self,
        target_position,
        target_quaternion,
    ):

        deadline = time.monotonic() + POSE_TIMEOUT

        while time.monotonic() < deadline:

            self.pose_received.clear()

            remaining = deadline - time.monotonic()

            if not self.pose_received.wait(
                timeout=min(remaining, 1.0)
            ):

                continue

            actual = self.get_latest()

            if actual is None:

                continue

            actual_position = np.array(
                actual["position"],
                dtype=np.float64,
            )

            expected_position = np.array(
                target_position,
                dtype=np.float64,
            )

            actual_quaternion = np.array(
                actual["quaternion"],
                dtype=np.float64,
            )

            expected_quaternion = np.array(
                target_quaternion,
                dtype=np.float64,
            )

            position_error = np.linalg.norm(
                actual_position - expected_position
            )

            quaternion_error = min(

                np.linalg.norm(
                    actual_quaternion - expected_quaternion
                ),

                np.linalg.norm(
                    actual_quaternion + expected_quaternion
                ),

            )

            if (

                position_error <= POSITION_TOLERANCE

                and quaternion_error <= QUATERNION_TOLERANCE

            ):

                return actual

        raise TimeoutError(
            "Gazebo did not reach the requested pose."
        )

    def stop(self):

        if self.active:

            self.node.unsubscribe(POSE_TOPIC)

            self.active = False


# ============================================================
# GAZEBO MODEL POSITIONING
# ============================================================

def set_model_pose(position, quaternion):

    x, y, z = position

    qx, qy, qz, qw = quaternion

    request = (

        f'name: "{MODEL_NAME}" '

        f'position {{ x: {x} y: {y} z: {z} }} '

        f'orientation {{ x: {qx} y: {qy} '
        f'z: {qz} w: {qw} }}'

    )

    command = [

        "gz",
        "service",

        "-s",
        SET_POSE_SERVICE,

        "--reqtype",
        "gz.msgs.Pose",

        "--reptype",
        "gz.msgs.Boolean",

        "--timeout",
        "3000",

        "--req",
        request,

    ]

    last_error = None

    for attempt in range(1, 4):

        try:

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode != 0:

                raise RuntimeError(
                    f"Gazebo set_pose failed. "
                    f"Return code: {result.returncode}. "
                    f"STDOUT: {result.stdout!r}. "
                    f"STDERR: {result.stderr!r}"
                )

            if "data: true" not in result.stdout:

                raise RuntimeError(
                    f"Gazebo did not confirm pose. "
                    f"STDOUT: {result.stdout!r}. "
                    f"STDERR: {result.stderr!r}"
                )

            print("Gazebo accepted requested pose.")

            return

        except (RuntimeError, subprocess.TimeoutExpired) as exc:

            last_error = exc

            print(
                f"Pose request attempt {attempt}/3 failed: {exc}"
            )

            if attempt < 3:

                print("Retrying Gazebo pose request...")

                time.sleep(1)

    raise RuntimeError(
        f"Gazebo pose request failed after 3 attempts: {last_error}"
    ) from last_error


# ============================================================
# YOLO LABEL GENERATION
# ============================================================

def generate_labels(image, actual_pose, name):

    drone_position = np.array(
        actual_pose["position"],
        dtype=np.float64,
    )

    drone_quaternion = np.array(
        actual_pose["quaternion"],
        dtype=np.float64,
    )

    camera_position, camera_rotation = (
        label_generator.calculate_camera_pose(
            drone_position,
            drone_quaternion,
        )
    )

    annotated = image.copy()

    label_lines = []

    print("\nGenerating obstacle labels...")

    for obstacle_name, obstacle in (
        label_generator.OBSTACLES.items()
    ):

        # Use the correct geometric projection.
        #
        # Red cube   -> cuboid projection
        # Blue cylinder -> cylindrical projection
        # Green wall -> cuboid projection

        pixels = label_generator.project_obstacle_to_image(
            obstacle_name,
            obstacle,
            camera_position,
            camera_rotation,
        )

        if pixels is None:

            print(
                f"{obstacle_name}: Projection rejected."
            )

            continue

        box = label_generator.generate_bbox(pixels)

        if box is None:

            print(
                f"{obstacle_name}: Outside image."
            )

            continue

        yolo_box = label_generator.to_yolo(box)

        class_id = obstacle["class_id"]

        label_line = (

            f"{class_id} "

            f"{yolo_box[0]:.6f} "

            f"{yolo_box[1]:.6f} "

            f"{yolo_box[2]:.6f} "

            f"{yolo_box[3]:.6f}"

        )

        label_lines.append(label_line)

        x_min, y_min, x_max, y_max = map(
            int,
            box,
        )

        cv2.rectangle(

            annotated,

            (x_min, y_min),

            (x_max, y_max),

            obstacle["color"],

            3,

        )

        cv2.putText(

            annotated,

            obstacle_name,

            (x_min, max(25, y_min - 10)),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            obstacle["color"],

            2,

        )

        print(
            f"{obstacle_name}: {label_line}"
        )

    return label_lines, annotated, camera_position


# ============================================================
# SAVE DATASET SAMPLE
# ============================================================

def save_sample(
    name,
    image,
    actual_pose,
    requested_pose,
):

    label_lines, annotated, camera_position = (
        generate_labels(
            image,
            actual_pose,
            name,
        )
    )

    image_path = IMAGE_DIR / f"{name}.png"

    label_path = LABEL_DIR / f"{name}.txt"

    annotated_path = ANNOTATED_DIR / f"{name}.jpg"

    metadata_path = METADATA_DIR / f"{name}.json"

    if not cv2.imwrite(
        str(image_path),
        image,
    ):

        raise RuntimeError(
            f"Could not save image: {image_path}"
        )

    label_path.write_text(

        "\n".join(label_lines) + "\n"

        if label_lines else ""

    )

    if not cv2.imwrite(
        str(annotated_path),
        annotated,
    ):

        raise RuntimeError(
            f"Could not save annotation: {annotated_path}"
        )

    metadata = {

        "sample": name,

        "captured_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "requested_pose": requested_pose,

        "actual_pose": actual_pose,

        "camera_world_position": (
            camera_position.tolist()
        ),

        "image": str(image_path),

        "labels": str(label_path),

        "annotated_image": str(annotated_path),

        "objects_labelled": len(label_lines),

    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4)
    )

    print("\nSample saved:", name)

    print("Objects labelled:", len(label_lines))

    print("Image:", image_path)

    print("Labels:", label_path)

    print("Metadata:", metadata_path)


# ============================================================
# DIRECTORY INITIALIZATION
# ============================================================

def create_directories():

    for directory in [

        IMAGE_DIR,
        LABEL_DIR,
        ANNOTATED_DIR,
        METADATA_DIR,

    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# ============================================================
# RESUMABLE DATASET CAPTURE
# ============================================================

def sample_is_complete(name):

    image_path = IMAGE_DIR / f"{name}.png"

    label_path = LABEL_DIR / f"{name}.txt"

    annotated_path = ANNOTATED_DIR / f"{name}.jpg"

    metadata_path = METADATA_DIR / f"{name}.json"

    required_files = [
        image_path,
        label_path,
        annotated_path,
        metadata_path,
    ]

    if not all(file.is_file() for file in required_files):

        return False

    # Empty label files are valid when no obstacle is visible.
    # Image, annotation and metadata files must contain data.

    nonempty_files = [
        image_path,
        annotated_path,
        metadata_path,
    ]

    return all(
        file.stat().st_size > 0
        for file in nonempty_files
    )


# ============================================================
# MAIN
# ============================================================

def main():

    create_directories()

    node = gz.transport.Node()

    camera = CameraReader(node)

    pose_reader = PoseReader(node)

    print("\n==========================================")

    print(" AUTOMOU AUTOMATED DATASET CAPTURE")

    print("==========================================")

    print("World:", WORLD)

    print("Model:", MODEL_NAME)

    print("Output:", OUTPUT_DIR)

    try:

        camera.start()

        pose_reader.start()

        for index, viewpoint in enumerate(
            CAPTURE_POSITIONS,
            start=1,
        ):

            name = viewpoint["name"]

            position = viewpoint["position"]

            quaternion = viewpoint["quaternion"]

            print("\n==========================================")

            print(
                f" CAPTURE {index}/{len(CAPTURE_POSITIONS)}"
            )

            print("==========================================")

            print("Target:", name)

            if sample_is_complete(name):

                print("Sample already complete. Skipping.")

                continue

            # Clear previous pose event.
            pose_reader.pose_received.clear()

            # Reposition the disarmed Gazebo model.
            set_model_pose(
                position,
                quaternion,
            )

            # Confirm actual Gazebo pose.
            actual_pose = pose_reader.wait_for_target(

                position,

                quaternion,

            )

            print("\nVerified actual position:")

            print(actual_pose["position"])

            print("\nVerified quaternion:")

            print(actual_pose["quaternion"])

            # Allow the scene to settle.
            time.sleep(0.5)

            # Capture a fresh camera frame.
            image = camera.capture_fresh()

            if image.shape[:2] != (

                label_generator.HEIGHT,

                label_generator.WIDTH,

            ):

                raise RuntimeError(
                    f"Unexpected camera image size: {image.shape}"
                )

            save_sample(

                name,

                image,

                actual_pose,

                {

                    "position": position,

                    "quaternion": quaternion,

                },

            )

        print("\n==========================================")

        print(" AUTOMOU DATASET CAPTURE COMPLETE")

        print("==========================================")

        completed_samples = sum(
            sample_is_complete(viewpoint["name"])
            for viewpoint in CAPTURE_POSITIONS
        )

        print(
            "Completed samples:",
            completed_samples,
            "/",
            len(CAPTURE_POSITIONS),
        )

        print("Output directory:", OUTPUT_DIR)

    finally:

        camera.stop()

        pose_reader.stop()

        print("\nGazebo subscriptions closed.")


if __name__ == "__main__":

    main()

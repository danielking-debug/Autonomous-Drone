import threading
import time
from pathlib import Path

import cv2
import numpy as np
import gz.transport
from gz.msgs import image_pb2


TOPIC = (
    "/world/automou_obstacles/model/x500_mono_cam_0/"
    "link/camera_link/sensor/imager/image"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "results/robustness/wavelet_gazebo_validation"
)

FRAME_DIR = OUTPUT_DIR / "frames"

CAPTURE_TIMEOUT = 15
FRAME_COUNT = 30


class CameraCapture:

    def __init__(self):

        self.node = gz.transport.Node()

        self.frames = []
        self.lock = threading.Lock()
        self.frames_received = threading.Event()

        self.subscription_active = False

    def callback(self, message):

        try:

            width = message.width
            height = message.height
            stride = message.step
            pixel_format = message.pixel_format_type

            formats = (
                image_pb2.Image.DESCRIPTOR
                .fields_by_name["pixel_format_type"]
                .enum_type.values_by_name
            )

            rgb = formats["RGB_INT8"].number
            bgr = formats["BGR_INT8"].number
            rgba = formats["RGBA_INT8"].number
            bgra = formats["BGRA_INT8"].number

            if pixel_format == rgb:
                channels = 3
                conversion = cv2.COLOR_RGB2BGR

            elif pixel_format == bgr:
                channels = 3
                conversion = None

            elif pixel_format == rgba:
                channels = 4
                conversion = cv2.COLOR_RGBA2BGR

            elif pixel_format == bgra:
                channels = 4
                conversion = cv2.COLOR_BGRA2BGR

            else:
                return

            if width <= 0 or height <= 0:
                return

            row_size = width * channels

            if stride == 0:
                stride = row_size

            if stride < row_size:
                return

            expected_size = stride * height

            data = np.frombuffer(
                message.data,
                dtype=np.uint8
            )

            if data.size < expected_size:
                return

            image = data[:expected_size].reshape(
                height,
                stride
            )

            image = image[:, :row_size]
            image = image.reshape(
                height,
                width,
                channels
            )

            if conversion is not None:
                image = cv2.cvtColor(
                    image,
                    conversion
                )

            with self.lock:

                if len(self.frames) >= FRAME_COUNT:
                    return

                self.frames.append({
                    "image": image.copy(),
                    "timestamp": time.time()
                })

                if len(self.frames) >= FRAME_COUNT:
                    self.frames_received.set()

        except Exception as error:

            print("Callback error:", error)

    def start(self):

        self.subscription_active = self.node.subscribe(
            image_pb2.Image,
            TOPIC,
            self.callback
        )

        if not self.subscription_active:
            raise RuntimeError(
                "Could not subscribe to Gazebo camera."
            )

        print("Camera subscription established.")

    def capture(self):

        print(
            f"Collecting {FRAME_COUNT} consecutive frames..."
        )

        received = self.frames_received.wait(
            timeout=CAPTURE_TIMEOUT
        )

        if not received:

            raise TimeoutError(
                f"Received only {len(self.frames)} frames."
            )

        with self.lock:
            return list(self.frames)

    def stop(self):

        if self.subscription_active:

            self.node.unsubscribe(TOPIC)
            self.subscription_active = False

            time.sleep(0.2)


def main():

    camera = CameraCapture()

    try:

        print("===== GAZEBO TEMPORAL FRAME CAPTURE =====")
        print("Topic:", TOPIC)

        FRAME_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        camera.start()

        frames = camera.capture()

        first_timestamp = frames[0]["timestamp"]
        last_timestamp = frames[-1]["timestamp"]

        print("\n===== SAVING FRAMES =====")

        for index, frame in enumerate(frames):

            image = frame["image"]

            output_path = (
                FRAME_DIR
                / f"frame_{index + 1:03d}.png"
            )

            success = cv2.imwrite(
                str(output_path),
                image
            )

            if not success:
                raise RuntimeError(
                    f"Failed to save {output_path}"
                )

        sample = frames[0]["image"]

        print("\n===== CAPTURE SUCCESSFUL =====")
        print("Frames saved:", len(frames))
        print("Resolution:", sample.shape[1], "x", sample.shape[0])
        print("Channels:", sample.shape[2])
        print("Data type:", sample.dtype)

        print(
            "Capture duration:",
            round(last_timestamp - first_timestamp, 4),
            "seconds"
        )

        print("Output directory:", FRAME_DIR)

    except Exception as error:

        print("\nCAPTURE FAILED:", error)

    finally:

        camera.stop()

        print("Camera capture closed.")


if __name__ == "__main__":
    main()

import asyncio
import math
import threading
import time

import gz.transport

from gz.msgs.pose_v_pb2 import Pose_V

from mavsdk.asyncio import (
    Mavsdk,
    Configuration,
    ComponentType,
)

from mavsdk.asyncio.plugins.telemetry import TelemetryAsync


# ============================================================
# CONFIGURATION
# ============================================================

POSE_TOPIC = (
    "/world/automou_obstacles/pose/info"
)

DRONE_MODEL_NAME = "x500_mono_cam_0"

MAVSDK_CONNECTION = "udpin://0.0.0.0:14540"

SAMPLE_COUNT = 10
SAMPLE_INTERVAL = 0.5

GAZEBO_TIMEOUT_S = 15.0
PX4_TIMEOUT_S = 15.0
SAMPLE_TIMEOUT_S = 30.0

MAX_GAZEBO_SAMPLE_AGE_S = 1.0


# ============================================================
# GAZEBO POSITION BUFFER
# ============================================================

class GazeboPoseBuffer:

    def __init__(self):

        self.lock = threading.Lock()

        self.position = None
        self.received_at = None

    def callback(self, message):

        for pose in message.pose:

            if pose.name != DRONE_MODEL_NAME:
                continue

            # Gazebo uses ENU:
            # X = East
            # Y = North
            # Z = Up
            #
            # Convert to NED:
            # North = Y
            # East  = X
            # Down  = -Z

            position = (
                pose.position.y,
                pose.position.x,
                -pose.position.z,
            )

            with self.lock:

                self.position = position
                self.received_at = time.monotonic()

            return

    def snapshot(self):

        with self.lock:

            return self.position, self.received_at


# ============================================================
# GAZEBO SUBSCRIPTION
# ============================================================

def start_gazebo_subscription():

    pose_buffer = GazeboPoseBuffer()

    pose_node = gz.transport.Node()

    subscribed = pose_node.subscribe(
        Pose_V,
        POSE_TOPIC,
        pose_buffer.callback,
    )

    if not subscribed:

        raise RuntimeError(
            "Could not subscribe to Gazebo pose topic."
        )

    return pose_node, pose_buffer


# ============================================================
# WAIT FOR GAZEBO POSITION
# ============================================================

async def wait_for_gazebo_position(pose_buffer):

    deadline = (
        time.monotonic() + GAZEBO_TIMEOUT_S
    )

    while time.monotonic() < deadline:

        position, received_at = (
            pose_buffer.snapshot()
        )

        if position is not None:

            age = time.monotonic() - received_at

            if age <= MAX_GAZEBO_SAMPLE_AGE_S:
                return position

        await asyncio.sleep(0.1)

    raise RuntimeError(
        f"Gazebo did not report {DRONE_MODEL_NAME} "
        f"within {GAZEBO_TIMEOUT_S} seconds."
    )


# ============================================================
# COLLECT SYNCHRONIZED POSITION SAMPLES
# ============================================================

async def collect_position_samples(
    telemetry,
    pose_buffer,
):

    samples = []

    print("\nCollecting synchronized position samples...")
    print("Keep the drone stationary and disarmed.\n")

    async for state in telemetry.subscribe_position_velocity_ned():

        gazebo_position, received_at = (
            pose_buffer.snapshot()
        )

        if gazebo_position is None:
            continue

        if received_at is None:
            continue

        age = time.monotonic() - received_at

        # Reject stale Gazebo readings.
        if age > MAX_GAZEBO_SAMPLE_AGE_S:
            continue

        # MAVSDK position is already NED.
        mav_position = (
            state.position.north_m,
            state.position.east_m,
            state.position.down_m,
        )

        # Difference convention:
        # MAVSDK position - Gazebo position

        difference = tuple(
            mav_position[index]
            - gazebo_position[index]
            for index in range(3)
        )

        sample = {
            "gazebo": gazebo_position,
            "mavsdk": mav_position,
            "difference": difference,
            "gazebo_age": age,
        }

        samples.append(sample)

        sample_number = len(samples)

        print(
            f"Sample {sample_number:02d}/{SAMPLE_COUNT}"
        )

        print(
            "  Gazebo NED : "
            f"N={gazebo_position[0]: .4f}, "
            f"E={gazebo_position[1]: .4f}, "
            f"D={gazebo_position[2]: .4f}"
        )

        print(
            "  MAVSDK NED : "
            f"N={mav_position[0]: .4f}, "
            f"E={mav_position[1]: .4f}, "
            f"D={mav_position[2]: .4f}"
        )

        print(
            "  Difference : "
            f"N={difference[0]: .4f}, "
            f"E={difference[1]: .4f}, "
            f"D={difference[2]: .4f}"
        )

        print(
            f"  Gazebo age : {age:.3f}s\n"
        )

        if len(samples) >= SAMPLE_COUNT:
            break

        await asyncio.sleep(SAMPLE_INTERVAL)

    if len(samples) < SAMPLE_COUNT:

        raise RuntimeError(
            f"Only collected {len(samples)} "
            f"of {SAMPLE_COUNT} samples."
        )

    return samples


# ============================================================
# ANALYSE POSITION DIFFERENCES
# ============================================================

def analyse_samples(samples):

    print("\n" + "=" * 60)
    print("POSITION COMPARISON RESULTS")
    print("=" * 60)

    axes = [
        ("North", 0),
        ("East", 1),
        ("Down", 2),
    ]

    mean_offsets = []

    for axis_name, axis_index in axes:

        values = [
            sample["difference"][axis_index]
            for sample in samples
        ]

        mean_value = (
            sum(values) / len(values)
        )

        variance = sum(
            (value - mean_value) ** 2
            for value in values
        ) / len(values)

        standard_deviation = math.sqrt(variance)

        mean_offsets.append(mean_value)

        print(f"\n{axis_name}:")

        print(
            f"  Mean difference: "
            f"{mean_value:+.4f} m"
        )

        print(
            f"  Standard deviation: "
            f"{standard_deviation:.4f} m"
        )

        print(
            f"  Minimum difference: "
            f"{min(values):+.4f} m"
        )

        print(
            f"  Maximum difference: "
            f"{max(values):+.4f} m"
        )

    horizontal_offset = math.sqrt(
        mean_offsets[0] ** 2
        + mean_offsets[1] ** 2
    )

    three_dimensional_offset = math.sqrt(
        sum(value ** 2 for value in mean_offsets)
    )

    print("\n" + "-" * 60)

    print(
        "Mean horizontal offset: "
        f"{horizontal_offset:.4f} m"
    )

    print(
        "Mean 3D offset: "
        f"{three_dimensional_offset:.4f} m"
    )

    print("\nMean offset convention:")
    print("MAVSDK position minus Gazebo position.")

    print("\n" + "=" * 60)

    print("IMPORTANT:")
    print(
        "A non-zero offset may indicate different "
        "local coordinate origins."
    )

    print(
        "This comparison checks position-frame "
        "alignment. It does not assume that the "
        "PX4 estimator origin equals the Gazebo "
        "world origin."
    )

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

async def main():

    print("=" * 60)
    print("AUTOMOU COORDINATE FRAME DIAGNOSTIC")
    print("=" * 60)

    sdk = None
    pose_node = None

    try:

        # ----------------------------------------------------
        # 1. Subscribe to Gazebo
        # ----------------------------------------------------

        pose_node, pose_buffer = (
            start_gazebo_subscription()
        )

        print("\nGazebo pose subscription established.")

        # ----------------------------------------------------
        # 2. Connect to PX4 through MAVSDK
        # ----------------------------------------------------

        sdk = Mavsdk(
            Configuration.create_with_component_type(
                ComponentType.GROUND_STATION
            )
        )

        print("\nConnecting to PX4...")

        await sdk.add_any_connection(
            MAVSDK_CONNECTION
        )

        drone = await sdk.first_autopilot(
            PX4_TIMEOUT_S
        )

        if drone is None:

            raise RuntimeError(
                "MAVSDK could not discover PX4 autopilot."
            )

        print("PX4 autopilot discovered.")

        # ----------------------------------------------------
        # 3. Create telemetry interface
        # ----------------------------------------------------

        telemetry = TelemetryAsync(drone)

        # ----------------------------------------------------
        # 4. Wait for Gazebo position
        # ----------------------------------------------------

        gazebo_position = await asyncio.wait_for(
            wait_for_gazebo_position(pose_buffer),
            timeout=GAZEBO_TIMEOUT_S + 2.0,
        )

        print("\nInitial Gazebo NED position:")

        print(
            f"  North: {gazebo_position[0]:.4f} m"
        )

        print(
            f"  East : {gazebo_position[1]:.4f} m"
        )

        print(
            f"  Down : {gazebo_position[2]:.4f} m"
        )

        # ----------------------------------------------------
        # 5. Collect synchronized samples
        # ----------------------------------------------------

        samples = await asyncio.wait_for(
            collect_position_samples(
                telemetry,
                pose_buffer,
            ),
            timeout=SAMPLE_TIMEOUT_S,
        )

        # ----------------------------------------------------
        # 6. Analyse results
        # ----------------------------------------------------

        analyse_samples(samples)

    finally:

        if sdk is not None:

            # MAVSDK 4.2.1 destroy() is synchronous.
            sdk.destroy()

            print("\nMAVSDK connection closed.")

        # Keep the Gazebo node alive until collection ends.
        pose_node = None


if __name__ == "__main__":

    asyncio.run(main())

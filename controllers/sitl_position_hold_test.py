import asyncio
import math
import sys
import time

from mavsdk.asyncio import Mavsdk, Configuration, ComponentType
from mavsdk.asyncio.plugins.action import ActionAsync
from mavsdk.asyncio.plugins.telemetry import TelemetryAsync
from mavsdk.plugins.telemetry import LandedState


CONNECTION_URL = "udpin://0.0.0.0:14540"

TARGET_ALTITUDE_M = 2.0
MINIMUM_ALTITUDE_M = 1.8
HOVER_DURATION_S = 5.0

CONNECTION_TIMEOUT_S = 15
HEALTH_TIMEOUT_S = 30
TAKEOFF_TIMEOUT_S = 35
LANDING_TIMEOUT_S = 30

SAMPLE_INTERVAL_S = 0.1


async def telemetry_pump(stream, key, latest, errors):
    """Continuously save the latest value from a telemetry stream."""
    try:
        async for value in stream:
            latest[key] = value
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        errors[key] = exc


async def wait_until(condition, timeout_s, description):
    """Wait until a telemetry condition becomes true."""
    start = time.monotonic()

    while time.monotonic() - start < timeout_s:
        if condition():
            return

        await asyncio.sleep(0.1)

    raise TimeoutError(f"Timed out waiting for: {description}")


async def run_test():
    sdk = Mavsdk(
        Configuration.create_with_component_type(
            ComponentType.GROUND_STATION
        )
    )

    action = None
    tasks = []

    latest = {}
    errors = {}

    arm_commanded = False
    flight_started = False
    success = False

    try:
        print("\n========== AUTOMOU POSITION HOLD TEST ==========")

        print("\nConnecting to PX4...")
        await sdk.add_any_connection(CONNECTION_URL)

        system = await sdk.first_autopilot(
            timeout_s=CONNECTION_TIMEOUT_S
        )

        if system is None:
            raise RuntimeError("No PX4 autopilot discovered.")

        print("Connected to PX4.")

        action = ActionAsync(system)
        telemetry = TelemetryAsync(system)

        # Start independent telemetry streams.
        streams = {
            "health": telemetry.subscribe_health(),
            "landed": telemetry.subscribe_landed_state(),
            "armed": telemetry.subscribe_armed(),
            "global_position": telemetry.subscribe_position(),
            "position_velocity": telemetry.subscribe_position_velocity_ned(),
        }

        for key, stream in streams.items():
            tasks.append(
                asyncio.create_task(
                    telemetry_pump(stream, key, latest, errors)
                )
            )

        # --------------------------------------------------
        # 1. Health checks
        # --------------------------------------------------

        print("\nChecking vehicle health...")

        await wait_until(
            lambda: (
                latest.get("health") is not None
                and latest["health"].is_armable
                and latest["health"].is_local_position_ok
            ),
            HEALTH_TIMEOUT_S,
            "vehicle health and local position",
        )

        health = latest["health"]

        print(f"Armable: {health.is_armable}")
        print(f"Local position OK: {health.is_local_position_ok}")

        await wait_until(
            lambda: latest.get("landed") == LandedState.ON_GROUND,
            10,
            "vehicle on ground",
        )

        if latest.get("armed") is not False:
            raise RuntimeError("Vehicle is not confirmed disarmed.")

        print("Ground state confirmed.")
        print("Vehicle is disarmed.")

        # --------------------------------------------------
        # 2. Takeoff
        # --------------------------------------------------

        print(f"\nSetting takeoff altitude to {TARGET_ALTITUDE_M:.1f} m...")

        await action.set_takeoff_altitude(TARGET_ALTITUDE_M)

        print("Arming...")
        await action.arm()
        arm_commanded = True

        await wait_until(
            lambda: latest.get("armed") is True,
            10,
            "armed state",
        )

        print("Armed successfully.")

        print("\nTaking off...")
        await action.takeoff()
        flight_started = True

        # Wait for both airborne state and minimum altitude.
        await wait_until(
            lambda: (
                latest.get("global_position") is not None
                and latest.get("landed") == LandedState.IN_AIR
                and latest["global_position"].relative_altitude_m
                >= MINIMUM_ALTITUDE_M
            ),
            TAKEOFF_TIMEOUT_S,
            f"airborne state and altitude >= {MINIMUM_ALTITUDE_M} m",
        )

        altitude = latest["global_position"].relative_altitude_m

        print("\nTAKEOFF CONFIRMED")
        print(f"Altitude reached: {altitude:.2f} m")

        # --------------------------------------------------
        # 3. Measure horizontal position hold
        # --------------------------------------------------

        print(f"\nStarting {HOVER_DURATION_S:.0f}-second position hold...")

        initial = latest["position_velocity"].position

        start_north = initial.north_m
        start_east = initial.east_m

        max_drift = 0.0
        max_horizontal_speed = 0.0

        min_altitude = altitude
        max_altitude = altitude

        hold_start = time.monotonic()

        while time.monotonic() - hold_start < HOVER_DURATION_S:

            if latest.get("landed") != LandedState.IN_AIR:
                raise RuntimeError(
                    "Vehicle unexpectedly left the airborne state."
                )

            sample = latest.get("position_velocity")
            global_position = latest.get("global_position")

            if sample is None or global_position is None:
                await asyncio.sleep(SAMPLE_INTERVAL_S)
                continue

            position = sample.position
            velocity = sample.velocity

            north_drift = position.north_m - start_north
            east_drift = position.east_m - start_east

            horizontal_drift = math.hypot(
                north_drift,
                east_drift,
            )

            horizontal_speed = math.hypot(
                velocity.north_m_s,
                velocity.east_m_s,
            )

            current_altitude = global_position.relative_altitude_m

            max_drift = max(max_drift, horizontal_drift)
            max_horizontal_speed = max(
                max_horizontal_speed,
                horizontal_speed,
            )

            min_altitude = min(min_altitude, current_altitude)
            max_altitude = max(max_altitude, current_altitude)

            if current_altitude < 1.5:
                raise RuntimeError(
                    "Altitude dropped below 1.5 m during position hold."
                )

            await asyncio.sleep(SAMPLE_INTERVAL_S)

        # --------------------------------------------------
        # 4. Report measurements
        # --------------------------------------------------

        print("\n========== POSITION HOLD RESULTS ==========")

        print(f"Target altitude: {TARGET_ALTITUDE_M:.2f} m")
        print(f"Maximum altitude: {max_altitude:.2f} m")
        print(f"Minimum altitude: {min_altitude:.2f} m")

        print(f"\nHover duration: {HOVER_DURATION_S:.1f} seconds")

        print(f"Maximum horizontal drift: {max_drift:.3f} m")
        print(
            "Maximum horizontal speed: "
            f"{max_horizontal_speed:.3f} m/s"
        )

        print("\nPosition hold measurement completed.")

        success = True

    except Exception as exc:
        print(f"\nTEST ERROR: {exc}")

    finally:
        # --------------------------------------------------
        # 5. Always attempt landing after arming
        # --------------------------------------------------

        if action is not None and (
            arm_commanded
            or flight_started
            or latest.get("landed") == LandedState.IN_AIR
        ):
            print("\nInitiating landing...")

            try:
                await action.land()

                await wait_until(
                    lambda: (
                        latest.get("landed") == LandedState.ON_GROUND
                        and latest.get("armed") is False
                    ),
                    LANDING_TIMEOUT_S,
                    "landed and disarmed",
                )

                print("Landing confirmed.")
                print("Disarmed confirmed.")

            except Exception as exc:
                success = False
                print(f"LANDING CONFIRMATION ERROR: {exc}")
                print("Check the PX4 terminal and vehicle state.")

        for task in tasks:
            task.cancel()

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    if success:
        print("\nSUCCESS: Position hold test completed.")
    else:
        print("\nFAILED: Position hold test did not complete successfully.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_test())

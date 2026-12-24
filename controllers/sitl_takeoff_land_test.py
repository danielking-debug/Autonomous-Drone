import asyncio
import time

from mavsdk.asyncio import Mavsdk, Configuration, ComponentType
from mavsdk.asyncio.plugins.action import ActionAsync
from mavsdk.asyncio.plugins.telemetry import TelemetryAsync
from mavsdk.plugins.telemetry.telemetry import LandedState


CONNECTION_URL = "udpin://0.0.0.0:14540"

TAKEOFF_ALTITUDE_M = 2.0
MINIMUM_ALTITUDE_M = 1.5
HOLD_DURATION_S = 5
CONNECTION_TIMEOUT_S = 15
PREFLIGHT_TIMEOUT_S = 30
TAKEOFF_TIMEOUT_S = 25
LANDING_TIMEOUT_S = 45


async def next_value(stream, timeout):
    return await asyncio.wait_for(anext(stream), timeout=timeout)


async def wait_for_health(telemetry):
    print("Checking vehicle health...")

    stream = telemetry.subscribe_health()
    deadline = time.monotonic() + PREFLIGHT_TIMEOUT_S

    try:
        while time.monotonic() < deadline:
            health = await next_value(
                stream,
                max(0.1, deadline - time.monotonic())
            )

            print(health)

            if health.is_armable and health.is_local_position_ok:
                print("Vehicle is armable and local position is valid.")
                return

        raise TimeoutError("Vehicle did not become armable.")

    finally:
        await stream.aclose()


async def wait_for_landed(telemetry, expected_state, timeout):
    stream = telemetry.subscribe_landed_state()
    deadline = time.monotonic() + timeout

    try:
        while time.monotonic() < deadline:
            state = await next_value(
                stream,
                max(0.1, deadline - time.monotonic())
            )

            print(f"Landed state: {state.name}")

            if state == expected_state:
                return

        raise TimeoutError(
            f"Vehicle did not reach {expected_state.name}."
        )

    finally:
        await stream.aclose()


async def wait_for_takeoff(telemetry):
    print("Monitoring takeoff...")

    landed_stream = telemetry.subscribe_landed_state()
    position_stream = telemetry.subscribe_position()

    deadline = time.monotonic() + TAKEOFF_TIMEOUT_S
    in_air = False
    altitude_reached = False

    try:
        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())

            if not in_air:
                state = await next_value(landed_stream, remaining)
                print(f"Flight state: {state.name}")

                if state == LandedState.IN_AIR:
                    in_air = True

            position = await next_value(position_stream, remaining)

            altitude = position.relative_altitude_m
            print(f"Relative altitude: {altitude:.2f} m")

            if altitude >= MINIMUM_ALTITUDE_M:
                altitude_reached = True

            if in_air and altitude_reached:
                print("Takeoff confirmed.")
                return

        raise TimeoutError("Expected takeoff altitude was not reached.")

    finally:
        await landed_stream.aclose()
        await position_stream.aclose()


async def wait_for_disarm(telemetry, timeout=15):
    stream = telemetry.subscribe_armed()
    deadline = time.monotonic() + timeout

    try:
        while time.monotonic() < deadline:
            armed = await next_value(
                stream,
                max(0.1, deadline - time.monotonic())
            )

            if not armed:
                print("Vehicle confirmed disarmed.")
                return

        raise TimeoutError("Vehicle did not disarm after landing.")

    finally:
        await stream.aclose()


async def main():
    sdk = Mavsdk(
        Configuration.create_with_component_type(
            ComponentType.GROUND_STATION
        )
    )

    print("Connecting to PX4 SITL...")

    await sdk.add_any_connection(CONNECTION_URL)

    system = await sdk.first_autopilot(
        timeout_s=CONNECTION_TIMEOUT_S
    )

    if system is None:
        raise TimeoutError("No PX4 autopilot discovered.")

    print("PX4 autopilot discovered.")

    action = ActionAsync(system)
    telemetry = TelemetryAsync(system)

    await wait_for_health(telemetry)

    await wait_for_landed(
        telemetry,
        LandedState.ON_GROUND,
        timeout=10
    )

    print("Setting takeoff altitude to 2 metres...")
    await action.set_takeoff_altitude(TAKEOFF_ALTITUDE_M)

    armed = False

    try:
        print("Arming...")
        await action.arm()
        armed = True

        print("Taking off...")
        await action.takeoff()

        await wait_for_takeoff(telemetry)

        print(f"Holding position for {HOLD_DURATION_S} seconds...")
        await asyncio.sleep(HOLD_DURATION_S)

        print("Landing...")
        await action.land()

        await wait_for_landed(
            telemetry,
            LandedState.ON_GROUND,
            LANDING_TIMEOUT_S
        )

        await wait_for_disarm(telemetry)

        print("\nSUCCESS: Takeoff and landing test completed.")

    except Exception:
        if armed:
            print("\nTEST INTERRUPTED. Requesting landing...")

            try:
                await action.land()
                print("Landing command sent.")
            except Exception as landing_error:
                print(f"Landing command failed: {landing_error}")

        raise


if __name__ == "__main__":
    asyncio.run(main())

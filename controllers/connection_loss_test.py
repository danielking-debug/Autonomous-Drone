import asyncio

from multi_waypoint_test import (
    connect_to_drone,
    supervise_flight,
)


async def waiting_operation():

    print("\nTest operation started.")
    print("Waiting for connection-loss detection...")

    try:

        while True:
            await asyncio.sleep(0.25)

    finally:

        print("PASS: Supervision cancelled the waiting operation.")


async def main():

    print("=" * 55)
    print("AUTOMOU CONNECTION-LOSS INTEGRATION TEST")
    print("=" * 55)

    sdk, drone = await connect_to_drone()

    print("\nInitial connection:", await drone.is_connected())

    print("\nIMPORTANT:")
    print("- Vehicle must remain DISARMED.")
    print("- Do not issue any flight commands.")
    print("- QGroundControl must remain connected.")
    print("\nWaiting for PX4 MAVSDK link interruption...")

    try:

        await supervise_flight(
            drone,
            waiting_operation()
        )

    except RuntimeError as error:

        if "PX4 connection lost" in str(error):

            print("\n" + "=" * 55)
            print("PASS: CONNECTION LOSS DETECTED")
            print("PASS: SUPERVISION REPORTED THE FAILURE")
            print("=" * 55)

        else:
            raise

    else:

        raise RuntimeError(
            "FAIL: Supervision ended without detecting "
            "a connection loss."
        )

    _ = sdk


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nTest manually interrupted.")

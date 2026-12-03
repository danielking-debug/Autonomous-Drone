import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

# Ensure the project root is available for package imports.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multi_waypoint_test import connect_to_drone

from missions.examples.triangular_mission import triangular_mission
from missions.models import MissionStatus
from missions.planner import MissionPlanner
from navigation.manager import NavigationManager


async def main():

    print("=" * 60)
    print("AUTOMOU MISSION CANCELLATION INTEGRATION TEST")
    print("=" * 60)

    sdk, drone = await connect_to_drone()

    if not await drone.is_connected():
        raise RuntimeError(
            "FAIL: PX4 connection is unavailable."
        )

    print("\nPX4 connection confirmed.")

    print("\nIMPORTANT:")
    print("- Vehicle must remain DISARMED.")
    print("- QGroundControl must remain connected.")
    print("- No flight commands will be issued.")
    print("- Offboard interface is mocked.")

    # -----------------------------------------------
    # Create a real mission execution plan
    # -----------------------------------------------

    planner = MissionPlanner()
    plan = planner.create_plan(triangular_mission)

    print(f"\nMission: {plan.mission_name}")
    print(f"Waypoints: {plan.total_waypoints}")

    # -----------------------------------------------
    # Create a NavigationManager with mocked
    # telemetry and Offboard interfaces.
    # -----------------------------------------------

    telemetry = MagicMock()

    offboard = MagicMock()
    offboard.set_position_ned = AsyncMock()

    manager = NavigationManager(
        telemetry=telemetry,
        offboard=offboard,
        origin_north=0.0,
        origin_east=0.0,
        origin_down=0.0,
    )

    navigation_started = asyncio.Event()
    navigation_calls = []

    # -----------------------------------------------
    # Controlled navigation operation.
    # Waits for cancellation and sends no commands.
    # -----------------------------------------------

    async def controlled_navigation(waypoint):

        navigation_calls.append(waypoint.waypoint_id)

        print(
            "\nNavigation operation started for waypoint:",
            waypoint.waypoint_id,
        )

        navigation_started.set()

        await manager._cancellation_event.wait()

        print(
            "\nNavigation operation interrupted "
            "by cancellation."
        )

    manager.navigate_to_waypoint = controlled_navigation

    mission_task = None

    try:

        # Start mission execution.

        mission_task = asyncio.create_task(
            manager.execute_plan(plan)
        )

        await asyncio.wait_for(
            navigation_started.wait(),
            timeout=5.0,
        )

        if plan.status != MissionStatus.EXECUTING:
            raise RuntimeError(
                "FAIL: Mission did not enter EXECUTING state."
            )

        print("\nMission execution confirmed.")

        # Request cancellation.

        print("\nRequesting mission cancellation...")

        cancellation_accepted = manager.cancel_mission()

        if not cancellation_accepted:
            raise RuntimeError(
                "FAIL: Mission cancellation was rejected."
            )

        await asyncio.wait_for(
            mission_task,
            timeout=5.0,
        )

        # Verify mission state.

        if plan.status != MissionStatus.CANCELLED:
            raise RuntimeError(
                f"FAIL: Unexpected mission status: {plan.status}"
            )

        if plan.completed_waypoints != 0:
            raise RuntimeError(
                "FAIL: A waypoint was completed after cancellation."
            )

        if len(navigation_calls) != 1:
            raise RuntimeError(
                "FAIL: Unexpected number of navigation operations: "
                f"{len(navigation_calls)}"
            )

        if offboard.set_position_ned.await_count != 0:
            raise RuntimeError(
                "FAIL: An Offboard setpoint was requested."
            )

        if manager._active_plan is not None:
            raise RuntimeError(
                "FAIL: Active mission reference was not cleared."
            )

        # Verify PX4 connection remains available.

        if not await drone.is_connected():
            raise RuntimeError(
                "FAIL: PX4 connection was lost."
            )

        # Report results.

        print("\n" + "=" * 60)
        print("PASS: MISSION CANCELLATION ACCEPTED")
        print("PASS: MISSION STATUS IS CANCELLED")
        print("PASS: NO WAYPOINT WAS COMPLETED")
        print("PASS: NO ADDITIONAL WAYPOINT EXECUTED")
        print("PASS: NO OFFBOARD SETPOINT WAS REQUESTED")
        print("PASS: ACTIVE MISSION REFERENCE CLEARED")
        print("PASS: PX4 CONNECTION REMAINED AVAILABLE")
        print("=" * 60)

    finally:

        if mission_task is not None and not mission_task.done():

            mission_task.cancel()

            await asyncio.gather(
                mission_task,
                return_exceptions=True,
            )

        _ = sdk


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nTest manually interrupted.")

import asyncio

from mavsdk.asyncio.plugins.telemetry import TelemetryAsync
from mavsdk.asyncio.plugins.action import ActionAsync
from mavsdk.asyncio.plugins.offboard import (
    OffboardAsync,
    PositionNedYaw,
)

from mavsdk.plugins.telemetry import LandedState, FlightMode

from controllers.multi_waypoint_test import (
    TAKEOFF_ALTITUDE,
    ARM_COMMAND_TIMEOUT,
    TAKEOFF_COMMAND_TIMEOUT,
    OFFBOARD_START_TIMEOUT,
    LANDING_TIMEOUT,
    CONNECTION_TIMEOUT,
    check_vehicle_health,
    connect_to_drone,
    get_local_position,
    get_current_yaw,
    get_armed_state,
    get_landed_state,
    get_current_flight_mode,
    wait_for_armed,
    monitor_takeoff_stability,
    wait_for_offboard_mode,
    recover_and_land,
    postflight_hold_cleanup,
    supervise_flight,
)

from missions.examples.triangular_mission import triangular_mission
from missions.planner import MissionPlanner
from missions.models import MissionStatus

from navigation.manager import NavigationManager


# ==========================================
# MISSION CONFIGURATION
# ==========================================

TAKEOFF_TIMEOUT = 40

# ==========================================
# FLIGHT SEQUENCE
# ==========================================


async def flight_sequence(
    telemetry,
    action,
    offboard,
    plan,
):
    """
    Execute a validated mission using PX4 Offboard control.

    Mission coordinates are relative to the ground position
    captured before takeoff.
    """

    print("\n========================================")
    print("AUTOMOU MISSION EXECUTION")
    print("========================================")

    # 1. Preflight checks.

    await check_vehicle_health(telemetry)

    # 2. Capture ground position before takeoff.

    print("\nCapturing mission origin...")

    ground_state = await get_local_position(telemetry)

    origin_north = ground_state.position.north_m
    origin_east = ground_state.position.east_m
    origin_down = ground_state.position.down_m

    print(f"Origin North: {origin_north:.2f} m")
    print(f"Origin East:  {origin_east:.2f} m")
    print(f"Origin Down:  {origin_down:.2f} m")

    # 3. Configure takeoff altitude.

    await action.set_takeoff_altitude(
        TAKEOFF_ALTITUDE
    )

    # 4. Arm.

    print("\nArming drone...")

    await asyncio.wait_for(
        action.arm(),
        timeout=ARM_COMMAND_TIMEOUT,
    )

    await wait_for_armed(telemetry)

    # 5. Takeoff.

    print("\nSending takeoff command...")

    await asyncio.wait_for(
        action.takeoff(),
        timeout=TAKEOFF_COMMAND_TIMEOUT,
    )

    print("Takeoff command accepted!")

    await asyncio.wait_for(
        monitor_takeoff_stability(
            telemetry,
            origin_down,
        ),
        timeout=TAKEOFF_TIMEOUT,
    )

    # 6. Capture actual airborne position and yaw.

    state = await get_local_position(telemetry)

    position = state.position

    yaw = await get_current_yaw(telemetry)

    yaw = ((yaw + 180.0) % 360.0) - 180.0

    print("\nAirborne starting position:")

    print(f"North: {position.north_m:.2f} m")
    print(f"East:  {position.east_m:.2f} m")
    print(f"Down:  {position.down_m:.2f} m")
    print(f"Yaw:   {yaw:.2f} degrees")

    # 7. Send initial position setpoint before Offboard.

    initial_position = PositionNedYaw(
        north_m=position.north_m,
        east_m=position.east_m,
        down_m=position.down_m,
        yaw_deg=yaw,
    )

    await offboard.set_position_ned(
        initial_position
    )

    # 8. Start Offboard.

    print("\nStarting Offboard mode...")

    await asyncio.wait_for(
        offboard.start(),
        timeout=OFFBOARD_START_TIMEOUT,
    )

    await asyncio.wait_for(
        wait_for_offboard_mode(telemetry),
        timeout=5,
    )

    active = await offboard.is_active()

    if not active:
        raise RuntimeError(
            "PX4 reports Offboard mode, but MAVSDK "
            "reports it inactive."
        )

    print("Offboard mode confirmed!")

    # 9. Initialize navigation manager.

    navigation = NavigationManager(
        telemetry=telemetry,
        offboard=offboard,
        origin_north=origin_north,
        origin_east=origin_east,
        origin_down=origin_down,
    )

    # 10. Execute the mission.

    print("\n========================================")
    print("STARTING MISSION NAVIGATION")
    print("========================================")

    await navigation.execute_plan(plan)

    # 11. Verify mission lifecycle state.

    if plan.status != MissionStatus.COMPLETED:

        raise RuntimeError(
            "Mission execution returned without completion. "
            f"Current status: {plan.status.value}"
        )

    print("\n========================================")
    print("ALL MISSION WAYPOINTS COMPLETED")
    print("========================================")

    print(f"Completed waypoints: {plan.completed_waypoints}")
    print(f"Total waypoints: {plan.total_waypoints}")
    print(f"Mission progress: {plan.progress:.1f}%")

    # 12. Land.

    landing_success = await recover_and_land(
        action,
        telemetry,
    )

    if not landing_success:

        raise RuntimeError(
            "Mission completed, but landing "
            "could not be confirmed."
        )

    print("\n========================================")
    print("MISSION FLIGHT COMPLETED SUCCESSFULLY")
    print("========================================")

    print("Preflight: successful")
    print("Takeoff: successful")
    print("Navigation: successful")
    print("Mission: COMPLETED")
    print("Landing: successful")
    print("Disarming: confirmed")


# ==========================================
# MAIN
# ==========================================


async def main():

    sdk = None
    drone = None
    telemetry = None
    action = None
    offboard = None

    # Validate and construct the plan before connecting
    # or attempting any flight operation.

    print("\nCreating mission execution plan...")

    planner = MissionPlanner()

    plan = planner.create_plan(
        triangular_mission
    )

    print(f"Mission: {plan.mission_name}")
    print(f"Mission ID: {plan.mission_id}")
    print(f"Waypoints: {plan.total_waypoints}")
    print(f"Status: {plan.status.value}")

    try:

        # Connect to PX4.

        sdk, drone = await connect_to_drone()

        telemetry = TelemetryAsync(drone)
        action = ActionAsync(drone)
        offboard = OffboardAsync(drone)

        print("\nStarting supervised mission...")

        await supervise_flight(
            drone,
            flight_sequence(
                telemetry,
                action,
                offboard,
                plan,
            ),
        )

    except asyncio.CancelledError:

        print("\nCRITICAL: Mission execution cancelled!")

        if plan.status in (
            MissionStatus.EXECUTING,
            MissionStatus.PAUSED,
        ):
            plan.cancel()

        raise

    except Exception as error:

        print(f"\nMISSION ERROR: {error}")

        if plan.status in (
            MissionStatus.EXECUTING,
            MissionStatus.PAUSED,
        ):
            plan.fail()

    finally:

        # Do not attempt flight cleanup if PX4 was never
        # discovered and no telemetry interface exists.

        if telemetry is not None:

            print("\n========================================")
            print("POST-FLIGHT SAFETY CHECK")
            print("========================================")

            armed_now = None
            landed_now = None

            try:

                armed_now = await get_armed_state(telemetry)

                landed_now = await get_landed_state(telemetry)

                print(f"Armed: {armed_now}")
                print(f"Landed state: {landed_now}")

            except Exception as error:

                print(
                    "\nWARNING: Cannot determine vehicle state: "
                    f"{error}"
                )

                print(
                    "Vehicle state is UNKNOWN. "
                    "Check QGroundControl immediately."
                )

            already_safe = (
                armed_now is False
                and landed_now == LandedState.ON_GROUND
            )

            if already_safe:

                print(
                    "\nVehicle confirmed landed and disarmed."
                )

            else:

                print(
                    "\nWARNING: Vehicle safety state "
                    "is not fully confirmed."
                )

                if action is not None:

                    await recover_and_land(
                        action,
                        telemetry,
                    )

            # Hold cleanup is only safe after landing
            # and disarming have been confirmed.

            try:

                await postflight_hold_cleanup(
                    action,
                    telemetry,
                )

            except Exception as error:

                print(
                    "\nWARNING: Post-flight cleanup failed: "
                    f"{error}"
                )

                print(
                    "Check QGroundControl immediately."
                )

        # Keep the SDK alive for the lifetime of the connection.

        _ = sdk


# ==========================================
# ENTRY POINT
# ==========================================


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nMission runner interrupted.")

        print(
            "If the aircraft is airborne, use QGroundControl "
            "to command landing immediately."
        )

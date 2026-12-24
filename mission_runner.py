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
    wait_for_landing_and_disarming,
    recover_and_land,
    postflight_hold_cleanup,
    supervise_flight,
)

from missions.examples.green_wall_avoidance import (
    green_wall_avoidance_mission,
)

from missions.planner import MissionPlanner
from missions.models import MissionStatus, Waypoint

from navigation.manager import NavigationManager

from navigation.obstacle_avoidance import (
    GREEN_WALL,
    RectangularObstacle,
)

from navigation.obstacle_aware_planner import (
    ObstacleAwarePlanner,
)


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

    # 7. Generate an obstacle-aware execution plan.
    # This happens BEFORE Offboard activation.

    print("\n========================================")
    print("GENERATING OBSTACLE-AWARE ROUTE")
    print("========================================")

    # Convert the actual airborne position into mission-local
    # North-East-Altitude coordinates.

    start = Waypoint(
        north_m=position.north_m - origin_north,
        east_m=position.east_m - origin_east,
        altitude_m=origin_down - position.down_m,
        yaw_deg=yaw,
    )

    # Convert the known Gazebo world obstacle coordinates
    # into the mission-local coordinate frame.

    local_obstacle = RectangularObstacle(
        name=GREEN_WALL.name,
        center_north_m=(
            GREEN_WALL.center_north_m - origin_north
        ),
        center_east_m=(
            GREEN_WALL.center_east_m - origin_east
        ),
        half_width_north_m=(
            GREEN_WALL.half_width_north_m
        ),
        half_width_east_m=(
            GREEN_WALL.half_width_east_m
        ),
    )

    print(
        f"Obstacle: {local_obstacle.name}"
    )

    print(
        f"Local obstacle centre: "
        f"North={local_obstacle.center_north_m:.2f} m, "
        f"East={local_obstacle.center_east_m:.2f} m"
    )

    obstacle_planner = ObstacleAwarePlanner()

    avoidance_plan = obstacle_planner.create_plan(
        execution_plan=plan,
        start=start,
        obstacle=local_obstacle,
        safety_margin_m=1.0,
    )

    # Preserve the original ExecutionPlan object so that
    # mission status and progress tracking remain consistent.

    plan.waypoints = avoidance_plan.waypoints

    print("\nGenerated avoidance route:")

    for index, waypoint in enumerate(
        plan.waypoints,
        start=1,
    ):
        print(
            f"{index}: "
            f"North={waypoint.north_m:.2f} m, "
            f"East={waypoint.east_m:.2f} m, "
            f"Altitude={waypoint.altitude_m:.2f} m"
        )

    print("\nOriginal destination count: 1")

    print(
        f"Generated execution waypoints: "
        f"{plan.total_waypoints}"
    )

    # 8. Send initial position setpoint before Offboard.

    initial_position = PositionNedYaw(
        north_m=position.north_m,
        east_m=position.east_m,
        down_m=position.down_m,
        yaw_deg=yaw,
    )

    await offboard.set_position_ned(
        initial_position
    )

    # 9. Start Offboard.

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

    # 10. Initialize navigation manager.

    navigation = NavigationManager(
        telemetry=telemetry,
        offboard=offboard,
        origin_north=origin_north,
        origin_east=origin_east,
        origin_down=origin_down,
    )

    # 11. Execute the mission.

    print("\n========================================")
    print("STARTING MISSION NAVIGATION")
    print("========================================")

    await navigation.execute_plan(plan)

    # 12. Verify mission lifecycle state.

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

    # 13. Land.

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
# CONNECTION VERIFICATION
# ==========================================


async def confirm_px4_connection(
    drone,
    stage,
):
    """
    Verify that PX4 is still reachable before issuing
    a post-flight command.

    Returns False if the connection is unavailable
    or cannot be verified.
    """

    if drone is None:

        print(
            f"\nCRITICAL: No PX4 connection object "
            f"available {stage}."
        )

        return False

    try:

        connected = await drone.is_connected()

    except Exception as error:

        print(
            f"\nCRITICAL: PX4 connection verification "
            f"failed {stage}: {error}"
        )

        return False

    if not connected:

        print(
            f"\nCRITICAL: PX4 connection lost {stage}."
        )

        print(
            "No further flight commands will be sent."
        )

        print(
            "Check QGroundControl immediately and "
            "verify the aircraft's actual state."
        )

        return False

    return True


# ==========================================
# POST-FLIGHT STATE VERIFICATION
# ==========================================


async def verify_landed_and_disarmed(telemetry):
    """
    Independently verify the final aircraft state.

    Returns True only when telemetry confirms both:
    - LandedState.ON_GROUND
    - armed == False

    Unknown or unavailable telemetry is treated as unsafe.
    """

    try:

        armed = await get_armed_state(telemetry)

        landed = await get_landed_state(telemetry)

    except Exception as error:

        print(
            "\nWARNING: Final landing-state telemetry "
            f"could not be read: {error}"
        )

        return False

    print(f"Final armed state: {armed}")
    print(f"Final landed state: {landed}")

    confirmed = (
        armed is False
        and landed == LandedState.ON_GROUND
    )

    if confirmed:

        print(
            "\nFinal landing and disarming "
            "independently confirmed."
        )

    else:

        print(
            "\nCRITICAL: Final landing and disarming "
            "are NOT confirmed."
        )

    return confirmed


# ==========================================
# POST-FLIGHT SAFETY
# ==========================================


async def postflight_safety_cleanup(
    drone,
    action,
    telemetry,
):
    """
    Perform state-driven post-flight recovery.

    Landing is considered successful only when telemetry
    confirms the aircraft is on the ground and disarmed.

    Hold cleanup is attempted only after that confirmation.
    """

    if telemetry is None:

        print(
            "\nNo telemetry interface available. "
            "Flight cleanup skipped."
        )

        return False

    print("\n========================================")
    print("POST-FLIGHT SAFETY CHECK")
    print("========================================")

    # 1. Verify the initial connection.

    connected = await confirm_px4_connection(
        drone,
        "before vehicle-state inspection",
    )

    if not connected:

        print(
            "Vehicle state is UNKNOWN. "
            "No landing or Hold commands will be sent."
        )

        return False

    print("PX4 connection confirmed.")

    # 2. Read the initial aircraft state.

    armed_now = None
    landed_now = None
    current_mode = None

    try:

        armed_now = await get_armed_state(telemetry)

        landed_now = await get_landed_state(telemetry)

        print(f"Armed: {armed_now}")
        print(f"Landed state: {landed_now}")

    except Exception as error:

        print(
            "\nWARNING: Initial vehicle-state telemetry "
            f"could not be read: {error}"
        )

    # 3. Determine whether the aircraft is already safe.

    landing_confirmed = (
        armed_now is False
        and landed_now == LandedState.ON_GROUND
    )

    if landing_confirmed:

        print(
            "\nVehicle already confirmed landed and disarmed."
        )

    else:

        print(
            "\nVehicle is not confirmed landed and disarmed."
        )

        # 4. Inspect flight mode before choosing recovery.

        try:

            current_mode = await get_current_flight_mode(
                telemetry
            )

            print(f"Current flight mode: {current_mode}")

        except Exception as error:

            print(
                "\nWARNING: Current flight mode could "
                f"not be determined: {error}"
            )

        # 5. If PX4 is already landing, monitor that procedure.
        # Otherwise, request recovery and landing.

        if current_mode == FlightMode.LAND:

            print(
                "\nPX4 is already in LAND mode. "
                "Monitoring the existing landing procedure."
            )

            try:

                await wait_for_landing_and_disarming(
                    telemetry
                )

            except Exception as error:

                print(
                    "\nWARNING: Existing landing procedure "
                    f"did not complete verification: {error}"
                )

                print(
                    "Final aircraft state will be checked "
                    "independently."
                )

        else:

            connected = await confirm_px4_connection(
                drone,
                "before recovery",
            )

            if not connected:

                print(
                    "Recovery skipped because PX4 "
                    "connection is unavailable."
                )

                return False

            print("\nAttempting recovery and landing...")

            try:

                recovery_result = await recover_and_land(
                    action,
                    telemetry,
                )

                if not recovery_result:

                    print(
                        "\nWARNING: Recovery helper did not "
                        "confirm successful landing."
                    )

            except Exception as error:

                print(
                    "\nCRITICAL: Recovery procedure failed: "
                    f"{error}"
                )

                print(
                    "Final aircraft state will still be checked."
                )

        # 6. Independently verify the final state.
        # Do not trust the recovery helper's return value alone.

        landing_confirmed = (
            await verify_landed_and_disarmed(telemetry)
        )

    # 7. Never attempt Hold unless landing and disarming
    # have been independently confirmed.

    if not landing_confirmed:

        print(
            "\nCRITICAL: Post-flight Hold cleanup skipped."
        )

        print(
            "Aircraft safety state remains unconfirmed. "
            "Check QGroundControl immediately."
        )

        return False

    # 8. Recheck connection before Hold cleanup.

    connected = await confirm_px4_connection(
        drone,
        "before Hold cleanup",
    )

    if not connected:

        print(
            "Landing and disarming are confirmed, "
            "but Hold cleanup was skipped."
        )

        return True

    # The existing helper independently checks that the
    # vehicle is landed and disarmed before requesting Hold.

    try:

        hold_confirmed = await postflight_hold_cleanup(
            action,
            telemetry,
        )

        if not hold_confirmed:

            print(
                "\nWARNING: Hold mode was not confirmed. "
                "Landing and disarming remain confirmed."
            )

    except Exception as error:

        print(
            "\nWARNING: Post-flight Hold cleanup failed: "
            f"{error}"
        )

        print(
            "Landing and disarming remain independently confirmed."
        )

    # Return landing/disarming status, not Hold status.

    return True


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
        green_wall_avoidance_mission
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

        if telemetry is not None:

            try:

                await postflight_safety_cleanup(
                    drone,
                    action,
                    telemetry,
                )

            except asyncio.CancelledError:

                print(
                    "\nCRITICAL: Post-flight cleanup "
                    "was cancelled."
                )

                print(
                    "Check QGroundControl immediately."
                )

                raise

            except Exception as error:

                print(
                    "\nCRITICAL: Unexpected post-flight "
                    f"cleanup error: {error}"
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

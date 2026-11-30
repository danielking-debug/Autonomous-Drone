import asyncio
import math
from dataclasses import dataclass

from mavsdk.asyncio.plugins.offboard import PositionNedYaw

from missions.planner import ExecutionPlan
from missions.models import MissionStatus
from navigation.coordinates import waypoint_to_ned


@dataclass(frozen=True)
class NavigationConfig:
    """Configuration for waypoint navigation."""

    velocity_tolerance_m_s: float = 0.3
    stability_time_s: float = 1.5
    waypoint_timeout_s: float = 45.0
    telemetry_print_interval_s: float = 0.5


class NavigationManager:
    """
    Executes mission waypoints using MAVSDK Offboard control.

    This component assumes:
    - The vehicle is already airborne.
    - Offboard mode is already active.
    - The mission origin was captured before takeoff.
    """

    def __init__(
        self,
        telemetry,
        offboard,
        origin_north: float,
        origin_east: float,
        origin_down: float,
        config: NavigationConfig | None = None,
    ):
        self.telemetry = telemetry
        self.offboard = offboard

        self.origin_north = origin_north
        self.origin_east = origin_east
        self.origin_down = origin_down

        self.config = config or NavigationConfig()

    async def navigate_to_waypoint(self, waypoint) -> None:
        """Navigate to one waypoint and verify arrival."""

        target = waypoint_to_ned(
            waypoint,
            self.origin_north,
            self.origin_east,
            self.origin_down,
        )

        print(
            f"\nNavigating to waypoint {waypoint.waypoint_id}"
        )

        position_target = PositionNedYaw(
            north_m=target.north_m,
            east_m=target.east_m,
            down_m=target.down_m,
            yaw_deg=target.yaw_deg,
        )

        await self.offboard.set_position_ned(position_target)

        arrival_start = None
        last_print = 0.0

        async with asyncio.timeout(
            self.config.waypoint_timeout_s
        ):

            async for state in (
                self.telemetry.subscribe_position_velocity_ned()
            ):

                position = state.position
                velocity = state.velocity

                north_error = target.north_m - position.north_m
                east_error = target.east_m - position.east_m
                down_error = target.down_m - position.down_m

                distance = math.sqrt(
                    north_error ** 2
                    + east_error ** 2
                    + down_error ** 2
                )

                speed = math.sqrt(
                    velocity.north_m_s ** 2
                    + velocity.east_m_s ** 2
                    + velocity.down_m_s ** 2
                )

                now = asyncio.get_running_loop().time()

                if (
                    now - last_print
                    >= self.config.telemetry_print_interval_s
                ):
                    print(
                        f"Distance: {distance:.2f} m | "
                        f"Speed: {speed:.2f} m/s"
                    )

                    last_print = now

                if (
                    distance <= waypoint.acceptance_radius_m
                    and speed <= self.config.velocity_tolerance_m_s
                ):

                    if arrival_start is None:
                        arrival_start = now

                    elif (
                        now - arrival_start
                        >= self.config.stability_time_s
                    ):
                        print("Waypoint reached and stabilized.")
                        return

                else:
                    arrival_start = None

        raise RuntimeError(
            f"Telemetry stream stopped while navigating "
            f"to waypoint {waypoint.waypoint_id}."
        )

    async def execute_plan(
        self,
        plan: ExecutionPlan,
    ) -> None:
        """Execute all waypoints in an execution plan."""

        if plan.status != MissionStatus.READY:
            raise RuntimeError(
                "Execution plan must be READY before execution."
            )

        plan.start()

        print(f"\nStarting mission: {plan.mission_name}")
        print(f"Total waypoints: {plan.total_waypoints}")

        try:
            while plan.current_waypoint is not None:

                waypoint = plan.current_waypoint

                await self.navigate_to_waypoint(waypoint)

                # Stop immediately if cancellation occurred
                # during waypoint navigation.
                if plan.status == MissionStatus.CANCELLED:
                    print("\nMission cancelled.")
                    return

                if waypoint.hold_time_s > 0:
                    await asyncio.sleep(waypoint.hold_time_s)

                # Check again in case cancellation occurred
                # during the waypoint hold period.
                if plan.status == MissionStatus.CANCELLED:
                    print("\nMission cancelled.")
                    return

                plan.complete_current_waypoint()

                print(
                    f"Mission progress: {plan.progress:.1f}%"
                )

            print("\nMission completed successfully.")

        except Exception:
            if plan.status in (
                MissionStatus.EXECUTING,
                MissionStatus.PAUSED,
            ):
                plan.fail()

            raise

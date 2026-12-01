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

    Mission cancellation stops navigation execution.
    Aircraft recovery and landing remain the responsibility
    of the mission runner.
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

        self._cancellation_event = asyncio.Event()
        self._active_plan = None

    # -----------------------------------------------
    # Mission cancellation
    # -----------------------------------------------

    def cancel_mission(self) -> bool:
        """
        Request cancellation of the currently executing mission.

        Returns True if cancellation was accepted.
        Returns False if no cancellable mission is active.

        This method does not issue aircraft flight commands.
        """

        if self._active_plan is None:
            return False

        if self._active_plan.status not in (
            MissionStatus.EXECUTING,
            MissionStatus.PAUSED,
        ):
            return False

        self._active_plan.cancel()
        self._cancellation_event.set()

        print("\nMission cancellation requested.")

        return True

    def _is_cancelled(self, plan=None) -> bool:
        """Check the cancellation event and optional plan state."""

        if self._cancellation_event.is_set():
            return True

        if plan is not None:
            return plan.status == MissionStatus.CANCELLED

        return False

    # -----------------------------------------------
    # Interruptible asynchronous operations
    # -----------------------------------------------

    async def _next_telemetry_state(self, stream):
        """
        Wait for telemetry or mission cancellation.

        Returns None when cancellation is requested.
        Raises StopAsyncIteration if telemetry ends.
        """

        telemetry_task = asyncio.create_task(
            anext(stream)
        )

        cancellation_task = asyncio.create_task(
            self._cancellation_event.wait()
        )

        try:
            done, pending = await asyncio.wait(
                {
                    telemetry_task,
                    cancellation_task,
                },
                return_when=asyncio.FIRST_COMPLETED,
            )

            if cancellation_task in done:
                return None

            return telemetry_task.result()

        finally:
            for task in (
                telemetry_task,
                cancellation_task,
            ):
                if not task.done():
                    task.cancel()

            await asyncio.gather(
                telemetry_task,
                cancellation_task,
                return_exceptions=True,
            )

    async def _wait_for_hold_or_cancellation(
        self,
        hold_time_s: float,
    ) -> None:
        """Wait for waypoint hold time or cancellation."""

        if hold_time_s <= 0:
            return

        if self._cancellation_event.is_set():
            return

        sleep_task = asyncio.create_task(
            asyncio.sleep(hold_time_s)
        )

        cancellation_task = asyncio.create_task(
            self._cancellation_event.wait()
        )

        try:
            done, pending = await asyncio.wait(
                {
                    sleep_task,
                    cancellation_task,
                },
                return_when=asyncio.FIRST_COMPLETED,
            )

        finally:
            for task in (
                sleep_task,
                cancellation_task,
            ):
                if not task.done():
                    task.cancel()

            await asyncio.gather(
                sleep_task,
                cancellation_task,
                return_exceptions=True,
            )

    # -----------------------------------------------
    # Waypoint navigation
    # -----------------------------------------------

    async def navigate_to_waypoint(self, waypoint) -> None:
        """Navigate to one waypoint and verify arrival."""

        if self._cancellation_event.is_set():
            return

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

        if self._cancellation_event.is_set():
            return

        arrival_start = None
        last_print = 0.0

        stream = (
            self.telemetry.subscribe_position_velocity_ned()
        )

        try:
            async with asyncio.timeout(
                self.config.waypoint_timeout_s
            ):

                while True:

                    try:
                        state = await self._next_telemetry_state(
                            stream
                        )

                    except StopAsyncIteration as exc:
                        raise RuntimeError(
                            f"Telemetry stream stopped while navigating "
                            f"to waypoint {waypoint.waypoint_id}."
                        ) from exc

                    if state is None:
                        print(
                            "\nWaypoint navigation interrupted "
                            "by mission cancellation."
                        )
                        return

                    position = state.position
                    velocity = state.velocity

                    north_error = (
                        target.north_m - position.north_m
                    )

                    east_error = (
                        target.east_m - position.east_m
                    )

                    down_error = (
                        target.down_m - position.down_m
                    )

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

                    now = (
                        asyncio.get_running_loop().time()
                    )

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
                        and speed
                        <= self.config.velocity_tolerance_m_s
                    ):

                        if arrival_start is None:
                            arrival_start = now

                        elif (
                            now - arrival_start
                            >= self.config.stability_time_s
                        ):
                            print(
                                "Waypoint reached and stabilized."
                            )
                            return

                    else:
                        arrival_start = None

        finally:
            await stream.aclose()

        raise RuntimeError(
            f"Telemetry stream stopped while navigating "
            f"to waypoint {waypoint.waypoint_id}."
        )

    # -----------------------------------------------
    # Mission execution
    # -----------------------------------------------

    async def execute_plan(
        self,
        plan: ExecutionPlan,
    ) -> None:
        """Execute all waypoints in an execution plan."""

        if plan.status != MissionStatus.READY:
            raise RuntimeError(
                "Execution plan must be READY before execution."
            )

        self._cancellation_event.clear()
        self._active_plan = plan

        try:
            plan.start()

            print(f"\nStarting mission: {plan.mission_name}")
            print(f"Total waypoints: {plan.total_waypoints}")

            while plan.current_waypoint is not None:

                if self._is_cancelled(plan):
                    print("\nMission cancelled.")
                    return

                waypoint = plan.current_waypoint

                await self.navigate_to_waypoint(waypoint)

                if self._is_cancelled(plan):
                    print("\nMission cancelled.")
                    return

                if waypoint.hold_time_s > 0:

                    await self._wait_for_hold_or_cancellation(
                        waypoint.hold_time_s
                    )

                if self._is_cancelled(plan):
                    print("\nMission cancelled.")
                    return

                plan.complete_current_waypoint()

                print(
                    f"Mission progress: {plan.progress:.1f}%"
                )

            print("\nMission completed successfully.")

        except asyncio.CancelledError:

            if plan.status in (
                MissionStatus.EXECUTING,
                MissionStatus.PAUSED,
            ):
                plan.cancel()

            raise

        except Exception:

            if plan.status in (
                MissionStatus.EXECUTING,
                MissionStatus.PAUSED,
            ):
                plan.fail()

            raise

        finally:
            if self._active_plan is plan:
                self._active_plan = None

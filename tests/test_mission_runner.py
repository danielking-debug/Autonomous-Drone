import asyncio
import unittest

from types import SimpleNamespace

from unittest.mock import (
    AsyncMock,
    MagicMock,
    patch,
)

import mission_runner

from missions.examples.triangular_mission import (
    triangular_mission,
)

from missions.planner import MissionPlanner
from missions.models import (
    Mission,
    MissionStatus,
    Waypoint,
)

from navigation.obstacle_avoidance import (
    RectangularObstacle,
    route_is_clear,
)


class TestMissionRunnerOrchestration(
    unittest.IsolatedAsyncioTestCase
):

    def create_test_plan(self):

        return MissionPlanner().create_plan(
            triangular_mission
        )

    async def run_main_with_supervisor_failure(
        self,
        supervisor_error,
    ):

        plan = self.create_test_plan()

        planner_mock = MagicMock()
        planner_mock.create_plan.return_value = plan

        sdk = MagicMock()
        drone = MagicMock()
        telemetry = MagicMock()
        action = MagicMock()
        offboard = MagicMock()

        async def connect():

            return sdk, drone

        async def supervisor_side_effect(
            connected_drone,
            flight_coroutine,
        ):

            # Prevent the mocked flight coroutine from running.
            flight_coroutine.close()

            # Simulate a mission that entered execution.
            plan.start()

            self.assertIs(
                connected_drone,
                drone,
            )

            raise supervisor_error

        with patch(
            "mission_runner.MissionPlanner",
            return_value=planner_mock,
        ), patch(
            "mission_runner.connect_to_drone",
            new_callable=AsyncMock,
            side_effect=connect,
        ) as connect_mock, patch(
            "mission_runner.TelemetryAsync",
            return_value=telemetry,
        ), patch(
            "mission_runner.ActionAsync",
            return_value=action,
        ), patch(
            "mission_runner.OffboardAsync",
            return_value=offboard,
        ), patch(
            "mission_runner.flight_sequence",
        ) as flight_sequence_mock, patch(
            "mission_runner.supervise_flight",
            new_callable=AsyncMock,
            side_effect=supervisor_side_effect,
        ) as supervisor_mock, patch(
            "mission_runner.postflight_safety_cleanup",
            new_callable=AsyncMock,
            return_value=True,
        ) as cleanup_mock:

            if isinstance(
                supervisor_error,
                asyncio.CancelledError,
            ):

                with self.assertRaises(
                    asyncio.CancelledError
                ):

                    await mission_runner.main()

            else:

                await mission_runner.main()

        connect_mock.assert_awaited_once()

        flight_sequence_mock.assert_called_once_with(
            telemetry,
            action,
            offboard,
            plan,
        )

        supervisor_mock.assert_awaited_once()

        cleanup_mock.assert_awaited_once_with(
            drone,
            action,
            telemetry,
        )

        return plan, cleanup_mock

    async def test_cancellation_marks_plan_cancelled_and_runs_cleanup(
        self,
    ):

        plan, cleanup_mock = (
            await self.run_main_with_supervisor_failure(
                asyncio.CancelledError()
            )
        )

        self.assertEqual(
            plan.status,
            MissionStatus.CANCELLED,
        )

        cleanup_mock.assert_awaited_once()

    async def test_execution_failure_marks_plan_failed_and_runs_cleanup(
        self,
    ):

        plan, cleanup_mock = (
            await self.run_main_with_supervisor_failure(
                RuntimeError(
                    "Simulated supervision failure"
                )
            )
        )

        self.assertEqual(
            plan.status,
            MissionStatus.FAILED,
        )

        cleanup_mock.assert_awaited_once()


class TestObstacleAwareMissionIntegration(
    unittest.IsolatedAsyncioTestCase
):

    async def run_obstacle_avoidance_test(
        self,
        origin_north,
        origin_east,
        destination_north,
        destination_east,
    ):

        # Create a mission using local coordinates.
        mission = Mission(
            name="M7 Obstacle Avoidance Integration Test",
            waypoints=[
                Waypoint(
                    north_m=destination_north,
                    east_m=destination_east,
                    altitude_m=2.0,
                    yaw_deg=0.0,
                ),
            ],
        )

        plan = MissionPlanner().create_plan(
            mission
        )

        # Simulated ground position.
        ground_state = SimpleNamespace(
            position=SimpleNamespace(
                north_m=origin_north,
                east_m=origin_east,
                down_m=0.0,
            )
        )

        # Simulated airborne position at 2 metres.
        airborne_state = SimpleNamespace(
            position=SimpleNamespace(
                north_m=0.0,
                east_m=0.0,
                down_m=-2.0,
            )
        )

        telemetry = MagicMock()
        action = MagicMock()
        offboard = MagicMock()

        action.set_takeoff_altitude = AsyncMock()
        action.arm = AsyncMock()
        action.takeoff = AsyncMock()

        events = []

        # Convert the known world obstacle into
        # the mission-local coordinate frame.
        local_obstacle = RectangularObstacle(
            name=mission_runner.GREEN_WALL.name,
            center_north_m=(
                mission_runner.GREEN_WALL.center_north_m
                - origin_north
            ),
            center_east_m=(
                mission_runner.GREEN_WALL.center_east_m
                - origin_east
            ),
            half_width_north_m=(
                mission_runner.GREEN_WALL.half_width_north_m
            ),
            half_width_east_m=(
                mission_runner.GREEN_WALL.half_width_east_m
            ),
        )

        def verify_route():

            # Expect two detour waypoints and the destination.
            self.assertEqual(
                plan.total_waypoints,
                3,
                "Expected two detour waypoints and the destination.",
            )

            # Convert the airborne global position into
            # mission-local coordinates.
            points = [
                (
                    airborne_state.position.north_m - origin_north,
                    airborne_state.position.east_m - origin_east,
                ),
            ]

            # Add all generated mission waypoints.
            points.extend(
                (
                    waypoint.north_m,
                    waypoint.east_m,
                )
                for waypoint in plan.waypoints
            )

            # Verify that the complete route avoids
            # the expanded obstacle.
            self.assertTrue(
                route_is_clear(
                    points,
                    [local_obstacle],
                    safety_margin_m=1.0,
                ),
                "Generated route intersects the expanded obstacle.",
            )

            # Ensure the original destination is preserved.
            self.assertEqual(
                plan.waypoints[-1].north_m,
                destination_north,
            )

            self.assertEqual(
                plan.waypoints[-1].east_m,
                destination_east,
            )

        # The route must already be installed before
        # MAVSDK receives its initial setpoint.
        async def set_position_side_effect(position):

            verify_route()

            events.append("initial_setpoint")

        offboard.set_position_ned = AsyncMock(
            side_effect=set_position_side_effect
        )

        # The route must still be valid when Offboard starts.
        async def offboard_start_side_effect():

            verify_route()

            events.append("offboard_start")

        offboard.start = AsyncMock(
            side_effect=offboard_start_side_effect
        )

        offboard.is_active = AsyncMock(
            return_value=True
        )

        navigation = MagicMock()

        async def execute_plan_side_effect(received_plan):

            # The original ExecutionPlan must be preserved.
            self.assertIs(
                received_plan,
                plan,
            )

            verify_route()

            events.append("navigation")

            # Simulate successful navigation completion.
            received_plan.current_waypoint_index = (
                received_plan.total_waypoints
            )

            received_plan.status = (
                MissionStatus.COMPLETED
            )

        navigation.execute_plan = AsyncMock(
            side_effect=execute_plan_side_effect
        )

        with patch(
            "mission_runner.check_vehicle_health",
            new_callable=AsyncMock,
        ), patch(
            "mission_runner.get_local_position",
            new_callable=AsyncMock,
            side_effect=[
                ground_state,
                airborne_state,
            ],
        ), patch(
            "mission_runner.get_current_yaw",
            new_callable=AsyncMock,
            return_value=0.0,
        ), patch(
            "mission_runner.wait_for_armed",
            new_callable=AsyncMock,
        ), patch(
            "mission_runner.monitor_takeoff_stability",
            new_callable=AsyncMock,
        ), patch(
            "mission_runner.wait_for_offboard_mode",
            new_callable=AsyncMock,
        ), patch(
            "mission_runner.NavigationManager",
            return_value=navigation,
        ), patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
            return_value=True,
        ):

            await mission_runner.flight_sequence(
                telemetry,
                action,
                offboard,
                plan,
            )

        # Verify route installation and execution order.
        self.assertEqual(
            events,
            [
                "initial_setpoint",
                "offboard_start",
                "navigation",
            ],
        )

        offboard.set_position_ned.assert_awaited_once()

        offboard.start.assert_awaited_once()

        navigation.execute_plan.assert_awaited_once_with(
            plan
        )

        # Verify mission completion.
        self.assertEqual(
            plan.status,
            MissionStatus.COMPLETED,
        )

        self.assertEqual(
            plan.completed_waypoints,
            3,
        )

        return plan

    async def test_avoidance_route_with_zero_origin(
        self,
    ):

        plan = await self.run_obstacle_avoidance_test(
            origin_north=0.0,
            origin_east=0.0,
            destination_north=0.0,
            destination_east=12.0,
        )

        self.assertEqual(
            plan.total_waypoints,
            3,
        )

    async def test_avoidance_route_with_nonzero_origin(
        self,
    ):

        plan = await self.run_obstacle_avoidance_test(
            origin_north=10.0,
            origin_east=20.0,
            destination_north=-10.0,
            destination_east=-8.0,
        )

        self.assertEqual(
            plan.total_waypoints,
            3,
        )


if __name__ == "__main__":
    unittest.main()

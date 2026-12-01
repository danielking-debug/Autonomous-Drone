import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from missions.examples.triangular_mission import triangular_mission
from missions.models import MissionStatus
from missions.planner import MissionPlanner
from navigation.manager import NavigationConfig, NavigationManager


class TestNavigationManager(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.planner = MissionPlanner()
        self.plan = self.planner.create_plan(triangular_mission)

        self.telemetry = MagicMock()
        self.offboard = MagicMock()

        self.offboard.set_position_ned = AsyncMock()

        self.config = NavigationConfig(
            velocity_tolerance_m_s=0.3,
            stability_time_s=0.1,
            waypoint_timeout_s=2.0,
            telemetry_print_interval_s=10.0,
        )

        self.manager = NavigationManager(
            telemetry=self.telemetry,
            offboard=self.offboard,
            origin_north=0.0,
            origin_east=0.0,
            origin_down=0.0,
            config=self.config,
        )

    # -----------------------------------------------
    # Test helpers
    # -----------------------------------------------

    @staticmethod
    def create_telemetry_state(
        north=0.0,
        east=0.0,
        down=0.0,
        north_velocity=0.0,
        east_velocity=0.0,
        down_velocity=0.0,
    ):
        return SimpleNamespace(
            position=SimpleNamespace(
                north_m=north,
                east_m=east,
                down_m=down,
            ),
            velocity=SimpleNamespace(
                north_m_s=north_velocity,
                east_m_s=east_velocity,
                down_m_s=down_velocity,
            ),
        )

    # -----------------------------------------------
    # Navigation tests
    # -----------------------------------------------

    async def test_correct_ned_target_sent_to_offboard(self):
        waypoint = triangular_mission.waypoints[0]

        async def telemetry_stream():
            while True:
                yield self.create_telemetry_state(
                    north=waypoint.north_m,
                    east=waypoint.east_m,
                    down=-waypoint.altitude_m,
                )
                await asyncio.sleep(0.02)

        self.telemetry.subscribe_position_velocity_ned = (
            telemetry_stream
        )

        await self.manager.navigate_to_waypoint(waypoint)

        self.offboard.set_position_ned.assert_awaited_once()

        target = self.offboard.set_position_ned.await_args.args[0]

        self.assertAlmostEqual(target.north_m, waypoint.north_m)
        self.assertAlmostEqual(target.east_m, waypoint.east_m)
        self.assertAlmostEqual(target.down_m, -waypoint.altitude_m)
        self.assertAlmostEqual(target.yaw_deg, waypoint.yaw_deg)

    async def test_arrival_within_acceptance_radius(self):
        waypoint = triangular_mission.waypoints[0]

        async def telemetry_stream():
            while True:
                yield self.create_telemetry_state(
                    north=waypoint.north_m + 0.2,
                    east=waypoint.east_m,
                    down=-waypoint.altitude_m,
                )
                await asyncio.sleep(0.02)

        self.telemetry.subscribe_position_velocity_ned = (
            telemetry_stream
        )

        await self.manager.navigate_to_waypoint(waypoint)

        self.offboard.set_position_ned.assert_awaited_once()

    async def test_waits_for_velocity_stabilization(self):
        waypoint = triangular_mission.waypoints[0]

        velocity_samples = [
            1.0,
            0.8,
            0.5,
            0.2,
            0.1,
            0.0,
            0.0,
            0.0,
            0.0,
        ]

        async def telemetry_stream():
            for velocity in velocity_samples:
                yield self.create_telemetry_state(
                    north=waypoint.north_m,
                    east=waypoint.east_m,
                    down=-waypoint.altitude_m,
                    north_velocity=velocity,
                )
                await asyncio.sleep(0.05)

        self.telemetry.subscribe_position_velocity_ned = (
            telemetry_stream
        )

        await self.manager.navigate_to_waypoint(waypoint)

        self.offboard.set_position_ned.assert_awaited_once()

    async def test_rejects_arrival_when_velocity_remains_high(self):
        waypoint = triangular_mission.waypoints[0]

        config = NavigationConfig(
            velocity_tolerance_m_s=0.3,
            stability_time_s=0.1,
            waypoint_timeout_s=0.25,
            telemetry_print_interval_s=10.0,
        )

        manager = NavigationManager(
            telemetry=self.telemetry,
            offboard=self.offboard,
            origin_north=0.0,
            origin_east=0.0,
            origin_down=0.0,
            config=config,
        )

        async def telemetry_stream():
            while True:
                yield self.create_telemetry_state(
                    north=waypoint.north_m,
                    east=waypoint.east_m,
                    down=-waypoint.altitude_m,
                    north_velocity=0.5,
                )
                await asyncio.sleep(0.02)

        self.telemetry.subscribe_position_velocity_ned = (
            telemetry_stream
        )

        with self.assertRaises(TimeoutError):
            await manager.navigate_to_waypoint(waypoint)

        self.offboard.set_position_ned.assert_awaited_once()

    async def test_waypoint_timeout_when_target_not_reached(self):
        waypoint = triangular_mission.waypoints[0]

        config = NavigationConfig(
            velocity_tolerance_m_s=0.3,
            stability_time_s=0.1,
            waypoint_timeout_s=0.25,
            telemetry_print_interval_s=10.0,
        )

        manager = NavigationManager(
            telemetry=self.telemetry,
            offboard=self.offboard,
            origin_north=0.0,
            origin_east=0.0,
            origin_down=0.0,
            config=config,
        )

        async def telemetry_stream():
            while True:
                yield self.create_telemetry_state(
                    north=0.0,
                    east=0.0,
                    down=0.0,
                )
                await asyncio.sleep(0.02)

        self.telemetry.subscribe_position_velocity_ned = (
            telemetry_stream
        )

        with self.assertRaises(TimeoutError):
            await manager.navigate_to_waypoint(waypoint)

        self.offboard.set_position_ned.assert_awaited_once()

    async def test_telemetry_stream_interruption(self):
        waypoint = triangular_mission.waypoints[0]

        async def telemetry_stream():
            yield self.create_telemetry_state(
                north=0.0,
                east=0.0,
                down=0.0,
            )

        self.telemetry.subscribe_position_velocity_ned = (
            telemetry_stream
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Telemetry stream stopped",
        ):
            await self.manager.navigate_to_waypoint(waypoint)

        self.offboard.set_position_ned.assert_awaited_once()

    async def test_navigation_stops_when_cancellation_requested(self):
        waypoint = triangular_mission.waypoints[0]

        async def telemetry_stream():
            while True:
                yield self.create_telemetry_state(
                    north=0.0,
                    east=0.0,
                    down=0.0,
                )
                await asyncio.sleep(0.02)

        self.telemetry.subscribe_position_velocity_ned = (
            telemetry_stream
        )

        navigation_task = asyncio.create_task(
            self.manager.navigate_to_waypoint(waypoint)
        )

        await asyncio.sleep(0.05)
        self.manager._cancellation_event.set()

        await asyncio.wait_for(
            navigation_task,
            timeout=0.5,
        )

        self.offboard.set_position_ned.assert_awaited_once()

    # -----------------------------------------------
    # Mission execution tests
    # -----------------------------------------------

    async def test_execute_plan_completes_all_waypoints(self):
        plan = self.planner.create_plan(triangular_mission)

        executed_waypoints = []

        async def mock_navigation(waypoint):
            executed_waypoints.append(waypoint.waypoint_id)

        self.manager.navigate_to_waypoint = AsyncMock(
            side_effect=mock_navigation
        )

        await self.manager.execute_plan(plan)

        expected_waypoints = [
            waypoint.waypoint_id
            for waypoint in plan.waypoints
        ]

        self.assertEqual(
            executed_waypoints,
            expected_waypoints,
        )

        self.assertEqual(
            plan.status,
            MissionStatus.COMPLETED,
        )

        self.assertEqual(
            plan.completed_waypoints,
            plan.total_waypoints,
        )

        self.assertEqual(plan.progress, 100.0)

        self.assertEqual(
            self.manager.navigate_to_waypoint.await_count,
            plan.total_waypoints,
        )

    async def test_execute_plan_marks_mission_failed_on_navigation_error(self):
        plan = self.planner.create_plan(triangular_mission)

        self.manager.navigate_to_waypoint = AsyncMock(
            side_effect=RuntimeError("Navigation failure")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Navigation failure",
        ):
            await self.manager.execute_plan(plan)

        self.assertEqual(
            plan.status,
            MissionStatus.FAILED,
        )

        self.assertEqual(
            plan.completed_waypoints,
            0,
        )

        self.manager.navigate_to_waypoint.assert_awaited_once()

    async def test_execute_plan_waits_for_waypoint_hold_time(self):
        plan = self.planner.create_plan(triangular_mission)

        plan.waypoints[0].hold_time_s = 3.0

        self.manager.navigate_to_waypoint = AsyncMock()

        with patch(
            "navigation.manager.asyncio.sleep",
            new_callable=AsyncMock,
        ) as mock_sleep:

            await self.manager.execute_plan(plan)

        mock_sleep.assert_awaited_once_with(3.0)

        self.assertEqual(
            plan.status,
            MissionStatus.COMPLETED,
        )

        self.assertEqual(
            plan.completed_waypoints,
            plan.total_waypoints,
        )

        self.assertEqual(
            self.manager.navigate_to_waypoint.await_count,
            plan.total_waypoints,
        )

    async def test_execute_plan_rejects_pending_mission(self):
        plan = self.planner.create_plan(triangular_mission)

        plan.status = MissionStatus.PENDING

        self.manager.navigate_to_waypoint = AsyncMock()

        with self.assertRaisesRegex(
            RuntimeError,
            "Execution plan must be READY",
        ):
            await self.manager.execute_plan(plan)

        self.manager.navigate_to_waypoint.assert_not_awaited()

        self.assertEqual(
            plan.status,
            MissionStatus.PENDING,
        )

    async def test_execute_plan_stops_when_mission_cancelled(self):
        plan = self.planner.create_plan(triangular_mission)

        executed_waypoints = []

        async def mock_navigation(waypoint):
            executed_waypoints.append(waypoint.waypoint_id)

            if len(executed_waypoints) == 1:
                plan.cancel()

        self.manager.navigate_to_waypoint = AsyncMock(
            side_effect=mock_navigation
        )

        await self.manager.execute_plan(plan)

        self.assertEqual(
            plan.status,
            MissionStatus.CANCELLED,
        )

        self.assertEqual(
            plan.completed_waypoints,
            0,
        )

        self.assertEqual(
            len(executed_waypoints),
            1,
        )

        self.manager.navigate_to_waypoint.assert_awaited_once()

    async def test_cancel_mission_cancels_active_plan(self):
        plan = self.planner.create_plan(triangular_mission)

        navigation_started = asyncio.Event()
        cancellation_received = asyncio.Event()

        async def mock_navigation(waypoint):
            navigation_started.set()

            await self.manager._cancellation_event.wait()

            cancellation_received.set()

        self.manager.navigate_to_waypoint = AsyncMock(
            side_effect=mock_navigation
        )

        execution_task = asyncio.create_task(
            self.manager.execute_plan(plan)
        )

        await asyncio.wait_for(
            navigation_started.wait(),
            timeout=0.5,
        )

        cancellation_accepted = self.manager.cancel_mission()

        await asyncio.wait_for(
            execution_task,
            timeout=0.5,
        )

        self.assertTrue(cancellation_accepted)

        self.assertTrue(cancellation_received.is_set())

        self.assertEqual(
            plan.status,
            MissionStatus.CANCELLED,
        )

        self.assertEqual(
            plan.completed_waypoints,
            0,
        )

        self.manager.navigate_to_waypoint.assert_awaited_once()

    async def test_cancel_mission_returns_false_without_active_plan(self):
        cancellation_accepted = self.manager.cancel_mission()

        self.assertFalse(cancellation_accepted)

    async def test_waypoint_hold_stops_when_cancelled(self):
        plan = self.planner.create_plan(triangular_mission)

        plan.waypoints[0].hold_time_s = 10.0

        navigation_completed = asyncio.Event()

        async def mock_navigation(waypoint):
            navigation_completed.set()

        self.manager.navigate_to_waypoint = AsyncMock(
            side_effect=mock_navigation
        )

        execution_task = asyncio.create_task(
            self.manager.execute_plan(plan)
        )

        await asyncio.wait_for(
            navigation_completed.wait(),
            timeout=0.5,
        )

        await asyncio.sleep(0.05)

        cancellation_accepted = self.manager.cancel_mission()

        await asyncio.wait_for(
            execution_task,
            timeout=0.5,
        )

        self.assertTrue(cancellation_accepted)

        self.assertEqual(
            plan.status,
            MissionStatus.CANCELLED,
        )

        self.assertEqual(
            plan.completed_waypoints,
            0,
        )

        self.manager.navigate_to_waypoint.assert_awaited_once()

    async def test_manager_can_execute_multiple_plans_sequentially(self):
        first_plan = self.planner.create_plan(triangular_mission)
        second_plan = self.planner.create_plan(triangular_mission)

        self.manager.navigate_to_waypoint = AsyncMock()

        await self.manager.execute_plan(first_plan)

        self.assertEqual(
            first_plan.status,
            MissionStatus.COMPLETED,
        )

        self.assertIsNone(self.manager._active_plan)
        self.assertFalse(self.manager._cancellation_event.is_set())

        await self.manager.execute_plan(second_plan)

        self.assertEqual(
            second_plan.status,
            MissionStatus.COMPLETED,
        )

        self.assertEqual(
            first_plan.completed_waypoints,
            first_plan.total_waypoints,
        )

        self.assertEqual(
            second_plan.completed_waypoints,
            second_plan.total_waypoints,
        )

        self.assertEqual(
            self.manager.navigate_to_waypoint.await_count,
            first_plan.total_waypoints
            + second_plan.total_waypoints,
        )

        self.assertIsNone(self.manager._active_plan)
        self.assertFalse(self.manager._cancellation_event.is_set())

    async def test_external_task_cancellation_cancels_active_plan(self):
        plan = self.planner.create_plan(triangular_mission)

        navigation_started = asyncio.Event()

        async def mock_navigation(waypoint):
            navigation_started.set()
            await asyncio.Event().wait()

        self.manager.navigate_to_waypoint = AsyncMock(
            side_effect=mock_navigation
        )

        execution_task = asyncio.create_task(
            self.manager.execute_plan(plan)
        )

        await asyncio.wait_for(
            navigation_started.wait(),
            timeout=0.5,
        )

        execution_task.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await execution_task

        self.assertEqual(
            plan.status,
            MissionStatus.CANCELLED,
        )

        self.assertEqual(
            plan.completed_waypoints,
            0,
        )

        self.assertIsNone(self.manager._active_plan)

        self.manager.navigate_to_waypoint.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()

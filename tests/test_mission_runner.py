import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import mission_runner

from missions.examples.triangular_mission import triangular_mission
from missions.planner import MissionPlanner
from missions.models import MissionStatus


class TestMissionRunnerOrchestration(unittest.IsolatedAsyncioTestCase):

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


if __name__ == "__main__":
    unittest.main()

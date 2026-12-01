import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from mavsdk.plugins.telemetry import LandedState, FlightMode

from controllers.multi_waypoint_test import (
    monitor_connection,
    supervise_flight,
)

from mission_runner import postflight_safety_cleanup


class TestFlightSupervision(unittest.IsolatedAsyncioTestCase):

    # -----------------------------------------------
    # Connection monitor tests
    # -----------------------------------------------

    async def test_monitor_runs_while_connection_is_active(self):

        drone = AsyncMock()
        drone.is_connected = AsyncMock(return_value=True)

        stop_event = asyncio.Event()

        async def stop_monitor():
            await asyncio.sleep(0.03)
            stop_event.set()

        with patch(
            "controllers.multi_waypoint_test.CONNECTION_CHECK_INTERVAL",
            0.005,
        ):

            await asyncio.gather(
                monitor_connection(drone, stop_event),
                stop_monitor(),
            )

        self.assertGreaterEqual(
            drone.is_connected.await_count,
            2,
        )

    async def test_monitor_detects_connection_loss(self):

        drone = AsyncMock()

        drone.is_connected = AsyncMock(
            side_effect=[True, False]
        )

        stop_event = asyncio.Event()

        with patch(
            "controllers.multi_waypoint_test.CONNECTION_CHECK_INTERVAL",
            0.005,
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "PX4 connection lost",
            ):

                await monitor_connection(
                    drone,
                    stop_event,
                )

        self.assertEqual(
            drone.is_connected.await_count,
            2,
        )

    # -----------------------------------------------
    # Flight supervision tests
    # -----------------------------------------------

    async def test_supervisor_cancels_flight_after_connection_loss(self):

        drone = AsyncMock()

        drone.is_connected = AsyncMock(
            side_effect=[True, False]
        )

        flight_started = asyncio.Event()
        flight_cancelled = asyncio.Event()

        async def flight_operation():

            flight_started.set()

            try:

                await asyncio.Event().wait()

            except asyncio.CancelledError:

                flight_cancelled.set()
                raise

        with patch(
            "controllers.multi_waypoint_test.CONNECTION_CHECK_INTERVAL",
            0.005,
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "PX4 connection lost",
            ):

                await supervise_flight(
                    drone,
                    flight_operation(),
                )

        self.assertTrue(flight_started.is_set())
        self.assertTrue(flight_cancelled.is_set())

    # -----------------------------------------------
    # Post-flight cleanup tests
    # -----------------------------------------------

    async def test_disconnected_vehicle_receives_no_commands(self):

        drone = MagicMock()
        drone.is_connected = AsyncMock(return_value=False)

        action = MagicMock()
        action.land = AsyncMock()
        action.hold = AsyncMock()

        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
        ) as armed_mock, patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
        ) as landed_mock, patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertFalse(result)

        armed_mock.assert_not_awaited()
        landed_mock.assert_not_awaited()
        recovery_mock.assert_not_awaited()
        hold_mock.assert_not_awaited()

        action.land.assert_not_awaited()
        action.hold.assert_not_awaited()

    async def test_connection_check_failure_sends_no_commands(self):

        drone = MagicMock()
        drone.is_connected = AsyncMock(
            side_effect=RuntimeError("Connection check failed")
        )

        action = MagicMock()
        action.land = AsyncMock()
        action.hold = AsyncMock()

        telemetry = MagicMock()

        with patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertFalse(result)

        recovery_mock.assert_not_awaited()
        hold_mock.assert_not_awaited()

        action.land.assert_not_awaited()
        action.hold.assert_not_awaited()

    async def test_landed_vehicle_skips_recovery(self):

        drone = MagicMock()
        drone.is_connected = AsyncMock(return_value=True)

        action = MagicMock()
        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
            return_value=False,
        ), patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
            return_value=LandedState.ON_GROUND,
        ), patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
            return_value=True,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertTrue(result)

        recovery_mock.assert_not_awaited()
        hold_mock.assert_awaited_once_with(
            action,
            telemetry,
        )

    async def test_airborne_vehicle_triggers_recovery_and_verifies_landing(self):

        drone = MagicMock()
        drone.is_connected = AsyncMock(return_value=True)

        action = MagicMock()
        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
            side_effect=[True, False],
        ), patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
            side_effect=[
                LandedState.IN_AIR,
                LandedState.ON_GROUND,
            ],
        ), patch(
            "mission_runner.get_current_flight_mode",
            new_callable=AsyncMock,
            return_value=FlightMode.HOLD,
        ), patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
            return_value=True,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
            return_value=True,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertTrue(result)

        recovery_mock.assert_awaited_once_with(
            action,
            telemetry,
        )

        hold_mock.assert_awaited_once_with(
            action,
            telemetry,
        )

        self.assertEqual(
            drone.is_connected.await_count,
            3,
        )

    async def test_connection_loss_before_recovery_skips_landing(self):

        drone = MagicMock()

        drone.is_connected = AsyncMock(
            side_effect=[True, False]
        )

        action = MagicMock()
        action.land = AsyncMock()
        action.hold = AsyncMock()

        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
            return_value=True,
        ), patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
            return_value=LandedState.IN_AIR,
        ), patch(
            "mission_runner.get_current_flight_mode",
            new_callable=AsyncMock,
            return_value=FlightMode.HOLD,
        ), patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertFalse(result)

        self.assertEqual(
            drone.is_connected.await_count,
            2,
        )

        recovery_mock.assert_not_awaited()
        hold_mock.assert_not_awaited()

        action.land.assert_not_awaited()
        action.hold.assert_not_awaited()

    async def test_connection_loss_after_confirmed_landing_skips_hold(self):

        drone = MagicMock()

        drone.is_connected = AsyncMock(
            side_effect=[True, True, False]
        )

        action = MagicMock()
        action.land = AsyncMock()
        action.hold = AsyncMock()

        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
            side_effect=[True, False],
        ), patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
            side_effect=[
                LandedState.IN_AIR,
                LandedState.ON_GROUND,
            ],
        ), patch(
            "mission_runner.get_current_flight_mode",
            new_callable=AsyncMock,
            return_value=FlightMode.HOLD,
        ), patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
            return_value=True,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        # Landing remains confirmed even though the connection
        # is lost before the optional Hold cleanup.

        self.assertTrue(result)

        self.assertEqual(
            drone.is_connected.await_count,
            3,
        )

        recovery_mock.assert_awaited_once_with(
            action,
            telemetry,
        )

        hold_mock.assert_not_awaited()
        action.hold.assert_not_awaited()

    async def test_existing_land_mode_is_monitored_without_duplicate_land_command(self):

        drone = MagicMock()
        drone.is_connected = AsyncMock(return_value=True)

        action = MagicMock()
        action.land = AsyncMock()

        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
            side_effect=[True, False],
        ), patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
            side_effect=[
                LandedState.IN_AIR,
                LandedState.ON_GROUND,
            ],
        ), patch(
            "mission_runner.get_current_flight_mode",
            new_callable=AsyncMock,
            return_value=FlightMode.LAND,
        ), patch(
            "mission_runner.wait_for_landing_and_disarming",
            new_callable=AsyncMock,
            return_value=True,
        ) as landing_wait_mock, patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
            return_value=True,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertTrue(result)

        landing_wait_mock.assert_awaited_once_with(
            telemetry,
        )

        recovery_mock.assert_not_awaited()
        action.land.assert_not_awaited()

        hold_mock.assert_awaited_once_with(
            action,
            telemetry,
        )

    async def test_unconfirmed_landing_skips_hold_even_if_recovery_returns_true(self):

        drone = MagicMock()
        drone.is_connected = AsyncMock(return_value=True)

        action = MagicMock()
        action.hold = AsyncMock()

        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
            side_effect=[True, True],
        ), patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
            side_effect=[
                LandedState.IN_AIR,
                LandedState.IN_AIR,
            ],
        ), patch(
            "mission_runner.get_current_flight_mode",
            new_callable=AsyncMock,
            return_value=FlightMode.HOLD,
        ), patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
            return_value=True,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertFalse(result)

        recovery_mock.assert_awaited_once_with(
            action,
            telemetry,
        )

        hold_mock.assert_not_awaited()
        action.hold.assert_not_awaited()

    async def test_hold_failure_does_not_invalidate_confirmed_landing(self):

        drone = MagicMock()
        drone.is_connected = AsyncMock(return_value=True)

        action = MagicMock()
        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
            return_value=False,
        ), patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
            return_value=LandedState.ON_GROUND,
        ), patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
            return_value=False,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertTrue(result)

        hold_mock.assert_awaited_once_with(
            action,
            telemetry,
        )

    async def test_telemetry_failure_during_final_verification_is_unsafe(self):

        drone = MagicMock()
        drone.is_connected = AsyncMock(return_value=True)

        action = MagicMock()
        action.hold = AsyncMock()

        telemetry = MagicMock()

        with patch(
            "mission_runner.get_armed_state",
            new_callable=AsyncMock,
            side_effect=[
                True,
                RuntimeError("Telemetry unavailable"),
            ],
        ), patch(
            "mission_runner.get_landed_state",
            new_callable=AsyncMock,
            return_value=LandedState.IN_AIR,
        ), patch(
            "mission_runner.get_current_flight_mode",
            new_callable=AsyncMock,
            return_value=FlightMode.HOLD,
        ), patch(
            "mission_runner.recover_and_land",
            new_callable=AsyncMock,
            return_value=True,
        ) as recovery_mock, patch(
            "mission_runner.postflight_hold_cleanup",
            new_callable=AsyncMock,
        ) as hold_mock:

            result = await postflight_safety_cleanup(
                drone,
                action,
                telemetry,
            )

        self.assertFalse(result)

        recovery_mock.assert_awaited_once_with(
            action,
            telemetry,
        )

        hold_mock.assert_not_awaited()
        action.hold.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()

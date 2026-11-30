import unittest

from missions.examples.triangular_mission import triangular_mission
from missions.models import Mission, MissionStatus
from missions.planner import MissionPlanner


class TestMissionPlanner(unittest.TestCase):

    def setUp(self):
        self.planner = MissionPlanner()
        self.plan = self.planner.create_plan(triangular_mission)

    # -----------------------------------------------
    # Plan creation tests
    # -----------------------------------------------

    def test_plan_creation(self):
        self.assertEqual(self.plan.total_waypoints, 3)
        self.assertEqual(self.plan.completed_waypoints, 0)

    def test_waypoint_order_preserved(self):
        original = triangular_mission.waypoints

        for planned, expected in zip(self.plan.waypoints, original):
            self.assertEqual(
                planned.waypoint_id,
                expected.waypoint_id,
            )

    def test_current_waypoint(self):
        self.assertEqual(
            self.plan.current_waypoint.waypoint_id,
            triangular_mission.waypoints[0].waypoint_id,
        )

    # -----------------------------------------------
    # Progress tracking tests
    # -----------------------------------------------

    def test_progress_tracking(self):
        self.plan.start()

        self.plan.complete_current_waypoint()
        self.assertAlmostEqual(self.plan.progress, 100 / 3)

        self.plan.complete_current_waypoint()
        self.assertAlmostEqual(self.plan.progress, 200 / 3)

    def test_mission_completion(self):
        self.plan.start()

        for _ in range(3):
            self.plan.complete_current_waypoint()

        self.assertTrue(self.plan.is_complete)
        self.assertEqual(self.plan.progress, 100.0)
        self.assertIsNone(self.plan.current_waypoint)

    def test_cannot_complete_finished_mission(self):
        self.plan.start()

        for _ in range(3):
            self.plan.complete_current_waypoint()

        with self.assertRaises(RuntimeError):
            self.plan.complete_current_waypoint()

    # -----------------------------------------------
    # Mission lifecycle tests
    # -----------------------------------------------

    def test_initial_status_is_ready(self):
        self.assertEqual(
            self.plan.status,
            MissionStatus.READY,
        )

    def test_start_mission(self):
        self.plan.start()

        self.assertEqual(
            self.plan.status,
            MissionStatus.EXECUTING,
        )

    def test_pause_and_resume(self):
        self.plan.start()
        self.plan.pause()

        self.assertEqual(
            self.plan.status,
            MissionStatus.PAUSED,
        )

        self.plan.resume()

        self.assertEqual(
            self.plan.status,
            MissionStatus.EXECUTING,
        )

    def test_cannot_pause_non_executing_mission(self):
        with self.assertRaises(RuntimeError):
            self.plan.pause()

    def test_cannot_resume_non_paused_mission(self):
        with self.assertRaises(RuntimeError):
            self.plan.resume()

    def test_fail_mission(self):
        self.plan.start()
        self.plan.fail()

        self.assertEqual(
            self.plan.status,
            MissionStatus.FAILED,
        )

    def test_cancel_ready_mission(self):
        self.plan.cancel()

        self.assertEqual(
            self.plan.status,
            MissionStatus.CANCELLED,
        )

    def test_cancel_executing_mission(self):
        self.plan.start()
        self.plan.cancel()

        self.assertEqual(
            self.plan.status,
            MissionStatus.CANCELLED,
        )

    def test_cannot_fail_ready_mission(self):
        with self.assertRaises(RuntimeError):
            self.plan.fail()

    def test_cannot_cancel_completed_mission(self):
        self.plan.start()

        for _ in range(3):
            self.plan.complete_current_waypoint()

        with self.assertRaises(RuntimeError):
            self.plan.cancel()

    def test_cannot_complete_waypoint_before_start(self):
        with self.assertRaises(RuntimeError):
            self.plan.complete_current_waypoint()

    def test_cannot_complete_waypoint_while_paused(self):
        self.plan.start()
        self.plan.pause()

        with self.assertRaises(RuntimeError):
            self.plan.complete_current_waypoint()

    # -----------------------------------------------
    # Invalid mission tests
    # -----------------------------------------------

    def test_invalid_mission_rejected(self):
        invalid_mission = Mission(
            name="",
            waypoints=[],
        )

        with self.assertRaises(ValueError):
            self.planner.create_plan(invalid_mission)


if __name__ == "__main__":
    unittest.main()

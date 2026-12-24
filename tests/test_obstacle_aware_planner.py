import unittest

from missions.models import (
    Waypoint,
    MissionStatus,
)

from missions.planner import (
    ExecutionPlan,
)

from navigation.obstacle_avoidance import (
    GREEN_WALL,
    route_is_clear,
)

from navigation.obstacle_aware_planner import (
    ObstacleAwarePlanner,
)


class TestObstacleAwarePlanner(unittest.TestCase):

    def setUp(self):

        self.planner = ObstacleAwarePlanner()

        self.start = Waypoint(
            north_m=0.0,
            east_m=0.0,
            altitude_m=3.0,
        )

        self.destination = Waypoint(
            north_m=0.0,
            east_m=16.0,
            altitude_m=3.0,
        )

        self.execution_plan = ExecutionPlan(
            mission_id="test-mission",
            mission_name="Green Wall Test",
            waypoints=[
                self.destination,
            ],
        )

    def test_creates_obstacle_aware_plan(self):

        result = self.planner.create_plan(
            self.execution_plan,
            self.start,
            GREEN_WALL,
        )

        self.assertEqual(
            result.total_waypoints,
            3,
        )

        self.assertEqual(
            result.status,
            MissionStatus.READY,
        )

    def test_preserves_mission_identity(self):

        result = self.planner.create_plan(
            self.execution_plan,
            self.start,
            GREEN_WALL,
        )

        self.assertEqual(
            result.mission_id,
            self.execution_plan.mission_id,
        )

        self.assertEqual(
            result.mission_name,
            self.execution_plan.mission_name,
        )

    def test_preserves_original_destination(self):

        result = self.planner.create_plan(
            self.execution_plan,
            self.start,
            GREEN_WALL,
        )

        self.assertEqual(
            result.waypoints[-1].north_m,
            self.destination.north_m,
        )

        self.assertEqual(
            result.waypoints[-1].east_m,
            self.destination.east_m,
        )

        self.assertEqual(
            result.waypoints[-1].waypoint_id,
            self.destination.waypoint_id,
        )

    def test_generated_route_is_clear(self):

        result = self.planner.create_plan(
            self.execution_plan,
            self.start,
            GREEN_WALL,
            safety_margin_m=1.0,
        )

        points = [
            (
                self.start.north_m,
                self.start.east_m,
            )
        ]

        points.extend(
            (
                waypoint.north_m,
                waypoint.east_m,
            )
            for waypoint in result.waypoints
        )

        self.assertTrue(
            route_is_clear(
                points,
                [GREEN_WALL],
                safety_margin_m=1.0,
            )
        )

    def test_original_plan_remains_unchanged(self):

        original_count = (
            self.execution_plan.total_waypoints
        )

        self.planner.create_plan(
            self.execution_plan,
            self.start,
            GREEN_WALL,
        )

        self.assertEqual(
            self.execution_plan.total_waypoints,
            original_count,
        )

        self.assertEqual(
            self.execution_plan.status,
            MissionStatus.READY,
        )

    def test_direct_route_does_not_add_detour(self):

        destination = Waypoint(
            north_m=10.0,
            east_m=16.0,
            altitude_m=3.0,
        )

        original = ExecutionPlan(
            mission_id="clear-route",
            mission_name="Clear Route",
            waypoints=[destination],
        )

        result = self.planner.create_plan(
            original,
            self.start,
            GREEN_WALL,
        )

        self.assertEqual(
            result.total_waypoints,
            1,
        )

    def test_rejects_non_ready_plan(self):

        self.execution_plan.status = (
            MissionStatus.EXECUTING
        )

        with self.assertRaises(RuntimeError):

            self.planner.create_plan(
                self.execution_plan,
                self.start,
                GREEN_WALL,
            )

    def test_rejects_negative_safety_margin(self):

        with self.assertRaises(ValueError):

            self.planner.create_plan(
                self.execution_plan,
                self.start,
                GREEN_WALL,
                safety_margin_m=-1.0,
            )


if __name__ == "__main__":
    unittest.main()

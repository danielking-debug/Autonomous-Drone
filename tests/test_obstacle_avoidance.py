import unittest

from missions.models import Waypoint

from navigation.obstacle_avoidance import (
    GREEN_WALL,
    RectangularObstacle,
    segment_intersects_rectangle,
    route_is_clear,
    plan_detour,
)


class TestObstacleGeometry(unittest.TestCase):

    def test_detects_route_through_green_wall(self):

        start = (0.0, 0.0)
        destination = (0.0, 16.0)

        self.assertTrue(
            segment_intersects_rectangle(
                start,
                destination,
                GREEN_WALL,
            )
        )

    def test_detects_route_through_safety_margin(self):

        obstacle = GREEN_WALL

        # Outside the physical wall, but inside its expanded boundary.
        start = (2.5, 0.0)
        destination = (2.5, 16.0)

        self.assertTrue(
            segment_intersects_rectangle(
                start,
                destination,
                obstacle,
                safety_margin_m=1.0,
            )
        )

    def test_detects_clear_route(self):

        start = (5.0, 0.0)
        destination = (5.0, 16.0)

        self.assertFalse(
            segment_intersects_rectangle(
                start,
                destination,
                GREEN_WALL,
                safety_margin_m=1.0,
            )
        )

    def test_route_is_clear(self):

        points = [
            (5.0, 0.0),
            (5.0, 16.0),
        ]

        self.assertTrue(
            route_is_clear(
                points,
                [GREEN_WALL],
                safety_margin_m=1.0,
            )
        )

    def test_rejects_negative_safety_margin(self):

        with self.assertRaises(ValueError):
            GREEN_WALL.bounds(-1.0)


class TestObstacleDetourPlanner(unittest.TestCase):

    def setUp(self):

        self.start = Waypoint(
            north_m=0.0,
            east_m=0.0,
            altitude_m=2.0,
        )

        self.destination = Waypoint(
            north_m=0.0,
            east_m=16.0,
            altitude_m=2.0,
        )

    def test_generates_detour_around_green_wall(self):

        result = plan_detour(
            self.start,
            self.destination,
            GREEN_WALL,
            safety_margin_m=1.0,
        )

        self.assertEqual(len(result), 3)

        self.assertIs(
            result[-1],
            self.destination,
        )

        points = [
            (self.start.north_m, self.start.east_m),
        ]

        points.extend(
            (waypoint.north_m, waypoint.east_m)
            for waypoint in result
        )

        self.assertTrue(
            route_is_clear(
                points,
                [GREEN_WALL],
                safety_margin_m=1.0,
            )
        )

    def test_direct_route_returns_only_destination(self):

        start = Waypoint(
            north_m=5.0,
            east_m=0.0,
            altitude_m=2.0,
        )

        destination = Waypoint(
            north_m=5.0,
            east_m=16.0,
            altitude_m=2.0,
        )

        result = plan_detour(
            start,
            destination,
            GREEN_WALL,
            safety_margin_m=1.0,
        )

        self.assertEqual(len(result), 1)
        self.assertIs(result[0], destination)

    def test_detour_preserves_destination_altitude_when_higher(self):

        destination = Waypoint(
            north_m=0.0,
            east_m=16.0,
            altitude_m=3.0,
        )

        result = plan_detour(
            self.start,
            destination,
            GREEN_WALL,
        )

        for waypoint in result[:-1]:
            self.assertEqual(waypoint.altitude_m, 3.0)

    def test_rejects_invalid_start(self):

        with self.assertRaises(TypeError):
            plan_detour(
                "invalid",
                self.destination,
                GREEN_WALL,
            )

    def test_rejects_invalid_destination(self):

        with self.assertRaises(TypeError):
            plan_detour(
                self.start,
                "invalid",
                GREEN_WALL,
            )

    def test_rejects_negative_safety_margin(self):

        with self.assertRaises(ValueError):
            plan_detour(
                self.start,
                self.destination,
                GREEN_WALL,
                safety_margin_m=-1.0,
            )

    def test_rejects_start_inside_expanded_obstacle(self):

        start = Waypoint(
            north_m=0.0,
            east_m=8.0,
            altitude_m=2.0,
        )

        with self.assertRaises(ValueError):
            plan_detour(
                start,
                self.destination,
                GREEN_WALL,
            )


if __name__ == "__main__":
    unittest.main()

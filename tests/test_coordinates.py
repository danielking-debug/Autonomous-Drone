import unittest

from missions.models import Waypoint
from navigation.coordinates import (
    PositionNED,
    normalize_yaw,
    waypoint_to_ned,
)


class TestCoordinateConversion(unittest.TestCase):

    def test_ned_position_conversion(self):
        waypoint = Waypoint(
            north_m=2.0,
            east_m=1.0,
            altitude_m=3.0,
            yaw_deg=90.0,
        )

        result = waypoint_to_ned(
            waypoint,
            origin_north=10.0,
            origin_east=5.0,
            origin_down=-2.0,
        )

        self.assertEqual(
            result,
            PositionNED(
                north_m=12.0,
                east_m=6.0,
                down_m=-5.0,
                yaw_deg=90.0,
            ),
        )

    def test_origin_conversion(self):
        waypoint = Waypoint(
            north_m=0.0,
            east_m=0.0,
            altitude_m=0.0,
        )

        result = waypoint_to_ned(
            waypoint,
            origin_north=0.0,
            origin_east=0.0,
            origin_down=0.0,
        )

        self.assertEqual(result.north_m, 0.0)
        self.assertEqual(result.east_m, 0.0)
        self.assertEqual(result.down_m, 0.0)

    def test_negative_yaw_normalization(self):
        self.assertEqual(normalize_yaw(-270.0), 90.0)

    def test_positive_yaw_normalization(self):
        self.assertEqual(normalize_yaw(270.0), -90.0)

    def test_south_yaw_normalization(self):
        self.assertEqual(normalize_yaw(180.0), -180.0)

    def test_invalid_waypoint_rejected(self):
        with self.assertRaises(TypeError):
            waypoint_to_ned(
                "invalid",
                0.0,
                0.0,
                0.0,
            )


if __name__ == "__main__":
    unittest.main()

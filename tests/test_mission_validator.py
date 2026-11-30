import unittest

from missions.models import Mission, Waypoint, MissionStatus
from missions.validator import validate_mission


class TestMissionValidator(unittest.TestCase):

    def setUp(self):
        self.valid_mission = Mission(
            name="Test Mission",
            waypoints=[
                Waypoint(
                    north_m=2.0,
                    east_m=0.0,
                    altitude_m=2.0,
                )
            ],
        )

    def test_valid_mission(self):
        errors = validate_mission(self.valid_mission)
        self.assertEqual(errors, [])

    def test_empty_mission_name(self):
        self.valid_mission.name = ""
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("name" in error.lower() for error in errors))

    def test_empty_waypoint_list(self):
        self.valid_mission.waypoints = []
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("at least one" in error for error in errors))

    def test_negative_altitude(self):
        self.valid_mission.waypoints[0].altitude_m = -5.0
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("altitude" in error.lower() for error in errors))

    def test_invalid_yaw(self):
        self.valid_mission.waypoints[0].yaw_deg = 400.0
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("yaw" in error.lower() for error in errors))

    def test_negative_hold_duration(self):
        self.valid_mission.waypoints[0].hold_time_s = -2.0
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("hold duration" in error.lower() for error in errors))

    def test_invalid_acceptance_radius(self):
        self.valid_mission.waypoints[0].acceptance_radius_m = 0.0
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("acceptance radius" in error.lower() for error in errors))

    def test_invalid_mission_status(self):
        self.valid_mission.status = "flying"
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("status" in error.lower() for error in errors))

    def test_duplicate_waypoint_ids(self):
        first = Waypoint(north_m=1.0, east_m=0.0, altitude_m=2.0)
        second = Waypoint(north_m=2.0, east_m=0.0, altitude_m=2.0)

        second.waypoint_id = first.waypoint_id

        self.valid_mission.waypoints = [first, second]

        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("duplicate" in error.lower() for error in errors))
    def test_nan_coordinate(self):
        self.valid_mission.waypoints[0].north_m = float("nan")
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("finite number" in error for error in errors))

    def test_infinite_coordinate(self):
        self.valid_mission.waypoints[0].east_m = float("inf")
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("finite number" in error for error in errors))

    def test_boolean_coordinate(self):
        self.valid_mission.waypoints[0].altitude_m = True
        errors = validate_mission(self.valid_mission)
        self.assertTrue(any("finite number" in error for error in errors))

    def test_invalid_mission_input(self):
        errors = validate_mission(None)
        self.assertTrue(any("Mission instance" in error for error in errors))


if __name__ == "__main__":
    unittest.main()

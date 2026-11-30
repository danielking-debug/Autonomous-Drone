from missions.models import Mission, Waypoint


triangular_mission = Mission(
    name="M3 Triangular Navigation Route",
    waypoints=[
        Waypoint(
            north_m=2.0,
            east_m=0.0,
            altitude_m=2.0,
            yaw_deg=0.0,
        ),
        Waypoint(
            north_m=2.0,
            east_m=2.0,
            altitude_m=2.0,
            yaw_deg=0.0,
        ),
        Waypoint(
            north_m=0.0,
            east_m=0.0,
            altitude_m=2.0,
            yaw_deg=0.0,
        ),
    ],
)

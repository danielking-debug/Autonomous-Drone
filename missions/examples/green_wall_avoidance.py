from missions.models import Mission, Waypoint


green_wall_avoidance_mission = Mission(
    name="M7 Green Wall Obstacle Avoidance",
    waypoints=[
        Waypoint(
            north_m=0.0,
            east_m=12.0,
            altitude_m=2.0,
            yaw_deg=0.0,
        ),
    ],
)

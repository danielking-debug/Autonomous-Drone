from dataclasses import dataclass
import math

from missions.models import Waypoint


@dataclass(frozen=True)
class RectangularObstacle:
    """Axis-aligned rectangular obstacle in local North-East coordinates."""

    name: str
    center_north_m: float
    center_east_m: float
    half_width_north_m: float
    half_width_east_m: float

    def __post_init__(self):
        if self.half_width_north_m <= 0:
            raise ValueError("North half-width must be positive.")

        if self.half_width_east_m <= 0:
            raise ValueError("East half-width must be positive.")

    def bounds(self, safety_margin_m=0.0):
        if safety_margin_m < 0:
            raise ValueError("Safety margin cannot be negative.")

        return (
            self.center_north_m
            - self.half_width_north_m
            - safety_margin_m,
            self.center_north_m
            + self.half_width_north_m
            + safety_margin_m,
            self.center_east_m
            - self.half_width_east_m
            - safety_margin_m,
            self.center_east_m
            + self.half_width_east_m
            + safety_margin_m,
        )


# Green wall from automou_obstacles.sdf.
GREEN_WALL = RectangularObstacle(
    name="green_wall",
    center_north_m=0.0,
    center_east_m=8.0,
    half_width_north_m=2.0,
    half_width_east_m=0.15,
)


def segment_intersects_rectangle(
    start,
    end,
    obstacle,
    safety_margin_m=0.0,
):
    """
    Check whether a 2D line segment intersects an expanded rectangle.

    Coordinates are (north, east).
    Rectangle boundaries count as collisions.
    """

    min_n, max_n, min_e, max_e = obstacle.bounds(
        safety_margin_m
    )

    start_n, start_e = start
    end_n, end_e = end

    delta_n = end_n - start_n
    delta_e = end_e - start_e

    t_min = 0.0
    t_max = 1.0

    # Liang-Barsky line clipping.
    clipping_data = (
        (-delta_n, start_n - min_n),
        (delta_n, max_n - start_n),
        (-delta_e, start_e - min_e),
        (delta_e, max_e - start_e),
    )

    for p, q in clipping_data:

        if abs(p) < 1e-12:
            if q < 0:
                return False
            continue

        ratio = q / p

        if p < 0:
            t_min = max(t_min, ratio)
        else:
            t_max = min(t_max, ratio)

        if t_min > t_max:
            return False

    return True


def route_is_clear(
    points,
    obstacles,
    safety_margin_m=0.0,
):
    """Return True when every route segment avoids every obstacle."""

    if len(points) < 2:
        raise ValueError("A route needs at least two points.")

    for start, end in zip(points, points[1:]):

        for obstacle in obstacles:

            if segment_intersects_rectangle(
                start,
                end,
                obstacle,
                safety_margin_m,
            ):
                return False

    return True


def plan_detour(
    start: Waypoint,
    destination: Waypoint,
    obstacle: RectangularObstacle,
    safety_margin_m=1.0,
):
    """
    Return intermediate detour waypoint(s), followed by destination.

    The planner considers routes around the north and south sides
    of one rectangular obstacle.

    The returned list does not include the starting waypoint.
    """

    if not isinstance(start, Waypoint):
        raise TypeError("start must be a Waypoint.")

    if not isinstance(destination, Waypoint):
        raise TypeError("destination must be a Waypoint.")

    if safety_margin_m < 0:
        raise ValueError("Safety margin cannot be negative.")

    start_point = (
        start.north_m,
        start.east_m,
    )

    destination_point = (
        destination.north_m,
        destination.east_m,
    )

    # No detour is needed if the direct route is clear.
    if route_is_clear(
        [start_point, destination_point],
        [obstacle],
        safety_margin_m,
    ):
        return [destination]

    min_n, max_n, min_e, max_e = obstacle.bounds(
        safety_margin_m
    )

    # Keep detour points slightly outside the expanded boundary.
    epsilon = 0.05

    candidates = []

    for side_n in (
        min_n - epsilon,
        max_n + epsilon,
    ):

        first_point = (
            side_n,
            min_e - epsilon,
        )

        second_point = (
            side_n,
            max_e + epsilon,
        )

        candidate_points = [
            start_point,
            first_point,
            second_point,
            destination_point,
        ]

        if not route_is_clear(
            candidate_points,
            [obstacle],
            safety_margin_m,
        ):
            continue

        distance = sum(
            math.hypot(
                end[0] - beginning[0],
                end[1] - beginning[1],
            )
            for beginning, end in zip(
                candidate_points,
                candidate_points[1:],
            )
        )

        candidates.append(
            (
                distance,
                first_point,
                second_point,
            )
        )

    if not candidates:
        raise ValueError(
            f"No safe detour found around {obstacle.name}. "
            "The start or destination may be inside the "
            "expanded obstacle boundary."
        )

    # Select the shortest valid candidate.
    candidates.sort(key=lambda candidate: candidate[0])

    _, first_point, second_point = candidates[0]

    detour_altitude = max(
        start.altitude_m,
        destination.altitude_m,
    )

    return [
        Waypoint(
            north_m=first_point[0],
            east_m=first_point[1],
            altitude_m=detour_altitude,
            yaw_deg=destination.yaw_deg,
            acceptance_radius_m=destination.acceptance_radius_m,
        ),
        Waypoint(
            north_m=second_point[0],
            east_m=second_point[1],
            altitude_m=detour_altitude,
            yaw_deg=destination.yaw_deg,
            acceptance_radius_m=destination.acceptance_radius_m,
        ),
        destination,
    ]

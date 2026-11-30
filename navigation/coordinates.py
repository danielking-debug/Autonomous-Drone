from dataclasses import dataclass

from missions.models import Waypoint


@dataclass(frozen=True)
class PositionNED:
    """Represents a position in PX4 North-East-Down coordinates."""

    north_m: float
    east_m: float
    down_m: float
    yaw_deg: float


def normalize_yaw(yaw_deg: float) -> float:
    """
    Normalize yaw to the range [-180, 180).

    PX4 heading convention:
        0 degrees: North
        90 degrees: East
        -90 degrees: West
        -180 degrees: South
    """

    return ((yaw_deg + 180.0) % 360.0) - 180.0


def waypoint_to_ned(
    waypoint: Waypoint,
    origin_north: float,
    origin_east: float,
    origin_down: float,
) -> PositionNED:
    """
    Convert a local mission waypoint into a PX4 NED target.

    Mission coordinates:
        North: positive north
        East: positive east
        Altitude: positive upward

    PX4 coordinates:
        North: positive north
        East: positive east
        Down: positive downward
    """

    if not isinstance(waypoint, Waypoint):
        raise TypeError("waypoint must be a Waypoint instance.")

    return PositionNED(
        north_m=origin_north + waypoint.north_m,
        east_m=origin_east + waypoint.east_m,
        down_m=origin_down - waypoint.altitude_m,
        yaw_deg=normalize_yaw(waypoint.yaw_deg),
    )

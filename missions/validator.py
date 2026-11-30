import math

from datetime import datetime

from missions.models import Mission, Waypoint, MissionStatus


def validate_mission(mission: Mission) -> list[str]:
    """
    Validate mission data before it reaches the planning
    or flight-control layer.

    Returns:
        An empty list if valid.
        A list of validation errors otherwise.
    """

    errors = []

    if not isinstance(mission, Mission):
        return ["Input must be a Mission instance."]

    # Validate mission identity.
    if not isinstance(mission.name, str) or not mission.name.strip():
        errors.append("Mission name cannot be empty.")

    if not isinstance(mission.mission_id, str) or not mission.mission_id.strip():
        errors.append("Mission ID cannot be empty.")

    # Validate mission status.
    if not isinstance(mission.status, MissionStatus):
        errors.append("Mission status is invalid.")

    # Validate creation timestamp.
    if (
        not isinstance(mission.created_at, datetime)
        or mission.created_at.tzinfo is None
        or mission.created_at.utcoffset() is None
    ):
        errors.append("Mission timestamp must be timezone-aware.")

    # Validate waypoint collection.
    if not isinstance(mission.waypoints, list):
        errors.append("Mission waypoints must be a list.")
        return errors

    if not mission.waypoints:
        errors.append("Mission must contain at least one waypoint.")
        return errors

    waypoint_ids = set()

    for index, waypoint in enumerate(mission.waypoints, start=1):

        prefix = f"Waypoint {index}"

        if not isinstance(waypoint, Waypoint):
            errors.append(f"{prefix} must be a Waypoint instance.")
            continue

        # Validate waypoint ID.
        if not isinstance(waypoint.waypoint_id, str) or not waypoint.waypoint_id.strip():
            errors.append(f"{prefix}: ID cannot be empty.")

        elif waypoint.waypoint_id in waypoint_ids:
            errors.append(f"{prefix}: Duplicate waypoint ID.")

        else:
            waypoint_ids.add(waypoint.waypoint_id)

        # Validate numerical fields.
        numeric_fields = {
            "north_m": waypoint.north_m,
            "east_m": waypoint.east_m,
            "altitude_m": waypoint.altitude_m,
            "yaw_deg": waypoint.yaw_deg,
            "acceptance_radius_m": waypoint.acceptance_radius_m,
            "hold_time_s": waypoint.hold_time_s,
        }

        for field_name, value in numeric_fields.items():

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                errors.append(
                    f"{prefix}: {field_name} must be a finite number."
                )

        # Validate altitude.
        if (
            isinstance(waypoint.altitude_m, (int, float))
            and not isinstance(waypoint.altitude_m, bool)
            and math.isfinite(waypoint.altitude_m)
            and waypoint.altitude_m < 0
        ):
            errors.append(
                f"{prefix}: Relative altitude cannot be negative."
            )

        # Validate yaw.
        if (
            isinstance(waypoint.yaw_deg, (int, float))
            and not isinstance(waypoint.yaw_deg, bool)
            and math.isfinite(waypoint.yaw_deg)
            and not 0 <= waypoint.yaw_deg < 360
        ):
            errors.append(
                f"{prefix}: Yaw must be between 0 and 360 degrees."
            )

        # Validate acceptance radius.
        if (
            isinstance(waypoint.acceptance_radius_m, (int, float))
            and not isinstance(waypoint.acceptance_radius_m, bool)
            and math.isfinite(waypoint.acceptance_radius_m)
            and waypoint.acceptance_radius_m <= 0
        ):
            errors.append(
                f"{prefix}: Acceptance radius must be positive."
            )

        # Validate hold duration.
        if (
            isinstance(waypoint.hold_time_s, (int, float))
            and not isinstance(waypoint.hold_time_s, bool)
            and math.isfinite(waypoint.hold_time_s)
            and waypoint.hold_time_s < 0
        ):
            errors.append(
                f"{prefix}: Hold duration cannot be negative."
            )

    return errors

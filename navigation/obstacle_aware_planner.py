from missions.models import Waypoint, MissionStatus
from missions.planner import ExecutionPlan

from navigation.obstacle_avoidance import (
    RectangularObstacle,
    plan_detour,
)


class ObstacleAwarePlanner:
    """
    Expands an existing execution plan with obstacle detours.

    This component does not execute flight commands.
    It produces a new ExecutionPlan for NavigationManager.
    """

    def create_plan(
        self,
        execution_plan: ExecutionPlan,
        start: Waypoint,
        obstacle: RectangularObstacle,
        safety_margin_m: float = 1.0,
    ) -> ExecutionPlan:

        if not isinstance(execution_plan, ExecutionPlan):
            raise TypeError(
                "execution_plan must be an ExecutionPlan."
            )

        if not isinstance(start, Waypoint):
            raise TypeError(
                "start must be a Waypoint."
            )

        if not isinstance(obstacle, RectangularObstacle):
            raise TypeError(
                "obstacle must be a RectangularObstacle."
            )

        if execution_plan.status != MissionStatus.READY:
            raise RuntimeError(
                "Execution plan must be READY."
            )

        if execution_plan.current_waypoint_index != 0:
            raise RuntimeError(
                "Cannot replan an execution plan that has "
                "already started progressing."
            )

        if safety_margin_m < 0:
            raise ValueError(
                "Safety margin cannot be negative."
            )

        if not execution_plan.waypoints:
            raise ValueError(
                "Execution plan contains no waypoints."
            )

        expanded_waypoints = []

        previous_waypoint = start

        for destination in execution_plan.waypoints:

            segment_waypoints = plan_detour(
                previous_waypoint,
                destination,
                obstacle,
                safety_margin_m,
            )

            expanded_waypoints.extend(
                segment_waypoints
            )

            previous_waypoint = destination

        return ExecutionPlan(
            mission_id=execution_plan.mission_id,
            mission_name=execution_plan.mission_name,
            waypoints=expanded_waypoints,
        )

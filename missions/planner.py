from dataclasses import dataclass, field
from datetime import datetime, timezone

from missions.models import Mission, Waypoint, MissionStatus
from missions.validator import validate_mission


@dataclass
class ExecutionPlan:
    """Represents an ordered plan generated from a mission."""

    mission_id: str
    mission_name: str
    waypoints: list[Waypoint]

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    current_waypoint_index: int = 0
    status: MissionStatus = MissionStatus.READY

    @property
    def total_waypoints(self) -> int:
        return len(self.waypoints)

    @property
    def completed_waypoints(self) -> int:
        return self.current_waypoint_index

    @property
    def is_complete(self) -> bool:
        return self.status == MissionStatus.COMPLETED

    @property
    def progress(self) -> float:
        if self.total_waypoints == 0:
            return 100.0

        return (
            self.completed_waypoints / self.total_waypoints
        ) * 100.0

    @property
    def current_waypoint(self) -> Waypoint | None:
        """Return the next waypoint to execute."""

        if self.current_waypoint_index >= self.total_waypoints:
            return None

        return self.waypoints[self.current_waypoint_index]

    def start(self) -> None:
        """Start a mission that is ready for execution."""

        if self.status != MissionStatus.READY:
            raise RuntimeError(
                "Only a ready mission can be started."
            )

        self.status = MissionStatus.EXECUTING

    def pause(self) -> None:
        """Pause an executing mission."""

        if self.status != MissionStatus.EXECUTING:
            raise RuntimeError(
                "Only an executing mission can be paused."
            )

        self.status = MissionStatus.PAUSED

    def resume(self) -> None:
        """Resume a paused mission."""

        if self.status != MissionStatus.PAUSED:
            raise RuntimeError(
                "Only a paused mission can be resumed."
            )

        self.status = MissionStatus.EXECUTING

    def fail(self) -> None:
        """Mark an executing or paused mission as failed."""

        if self.status not in (
            MissionStatus.EXECUTING,
            MissionStatus.PAUSED,
        ):
            raise RuntimeError(
                "Only an executing or paused mission can fail."
            )

        self.status = MissionStatus.FAILED

    def cancel(self) -> None:
        """Cancel a mission that has not reached a terminal state."""

        if self.status not in (
            MissionStatus.READY,
            MissionStatus.EXECUTING,
            MissionStatus.PAUSED,
        ):
            raise RuntimeError(
                "This mission cannot be cancelled."
            )

        self.status = MissionStatus.CANCELLED

    def complete_current_waypoint(self) -> None:
        """Mark the current waypoint as completed."""

        if self.status != MissionStatus.EXECUTING:
            raise RuntimeError(
                "Mission must be executing to complete a waypoint."
            )

        if self.current_waypoint_index >= self.total_waypoints:
            raise RuntimeError(
                "No remaining waypoints to complete."
            )

        self.current_waypoint_index += 1

        if self.current_waypoint_index == self.total_waypoints:
            self.status = MissionStatus.COMPLETED


class MissionPlanner:
    """Converts validated missions into sequential execution plans."""

    def create_plan(self, mission: Mission) -> ExecutionPlan:
        """
        Validate a mission and generate its execution plan.

        Waypoint ordering is preserved exactly as defined
        in the original mission.
        """

        errors = validate_mission(mission)

        if errors:
            raise ValueError(
                "Cannot create execution plan: "
                + "; ".join(errors)
            )

        return ExecutionPlan(
            mission_id=mission.mission_id,
            mission_name=mission.name,
            waypoints=list(mission.waypoints),
        )

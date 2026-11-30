from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


class MissionStatus(Enum):
    """Possible states of a mission."""

    PENDING = "pending"
    VALIDATING = "validating"
    READY = "ready"
    EXECUTING = "executing"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Waypoint:
    """Represents a local navigation destination."""

    north_m: float
    east_m: float
    altitude_m: float

    waypoint_id: str = field(default_factory=lambda: str(uuid4()))
    yaw_deg: float = 0.0
    acceptance_radius_m: float = 0.3
    hold_time_s: float = 0.0


@dataclass
class Mission:
    """Represents an ordered collection of navigation waypoints."""

    name: str
    waypoints: list[Waypoint]

    mission_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    status: MissionStatus = MissionStatus.PENDING

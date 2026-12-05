"""Task-level settings independent of a particular local optimizer."""
from dataclasses import dataclass
from pyrobo.core.geometry import positive


@dataclass(frozen=True)
class NavigationConfig:
    lookahead: float = 1.3
    goal_tolerance: float = .18
    yaw_tolerance: float = .1
    goal_heading_required: bool = True

    def __post_init__(self):
        for name in ("lookahead", "goal_tolerance", "yaw_tolerance"):
            positive(getattr(self,name), name)
        if type(self.goal_heading_required) is not bool: raise ValueError("goal_heading_required must be boolean")

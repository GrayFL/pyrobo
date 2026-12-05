"""Bounded bidirectional RRT-Connect in continuous XY space."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from graphmap.pose import Pose

from ..common import PlanResult, densify_path
from ..clearance import ClearanceObjective, prefer_clearance, sparse_polyline
from pyrobo.geometry.collision import PointObstacles
from pyrobo.core.obstacles import Bounds2D
from pyrobo.core.footprint import Footprint
from pyrobo.core.geometry import path_poses, planar_state, positive


@dataclass(frozen=True)
class RRTConnectConfig:
    goal_heading_required: bool = True
    step_size: float = 0.65
    max_extensions: int = 1800
    time_budget: float = 0.045
    goal_bias: float = 0.15
    shortcut_attempts: int = 60
    path_spacing: float | None = 0.15
    clearance: float = 0.12
    safety_distance: float = 0.
    safety_weight: float = 0.
    seed: int = 7

    def __post_init__(self):
        if type(self.goal_heading_required) is not bool: raise ValueError("goal_heading_required must be boolean")
        for name in ("step_size", "time_budget"):
            positive(getattr(self, name), name)
        if self.path_spacing is not None: positive(self.path_spacing, 'path_spacing')
        positive(self.safety_distance, 'safety_distance', zero=True)
        positive(self.safety_weight, 'safety_weight', zero=True)
        positive(self.clearance, "clearance", zero=True)
        if not np.isfinite(self.goal_bias) or not 0 <= self.goal_bias <= 1:
            raise ValueError("goal_bias must be in [0, 1]")
        for name, lower in (("max_extensions", 1), ("shortcut_attempts", 0)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")


class _Tree:
    def __init__(self, root, capacity, yaw, reverse=False):
        self.nodes = np.empty((capacity + 1, 2))
        self.parent = np.full(capacity + 1, -1, dtype=int)
        self.nodes[0] = root
        self.heading = np.empty(capacity + 1)
        self.heading[0] = yaw
        self.reverse = reverse
        self.size = 1

    def branch(self, index):
        result = []
        while index >= 0:
            result.append(self.nodes[index])
            index = self.parent[index]
        return np.array(result[::-1])


class RRTConnect:
    """Each call builds fresh trees. The RNG advances between calls; reset replays it."""
    def __init__(self, config: RRTConnectConfig | None = None, footprint: Footprint | None = None):
        self.config = config or RRTConnectConfig()
        self.footprint = footprint or Footprint()
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.config.seed)

    @property
    def radius(self):
        """Broad-phase bound only; collision checks use safety_footprint."""
        return self.footprint.radius + self.config.clearance

    @property
    def safety_footprint(self):
        return replace(self.footprint, margin=self.footprint.margin + self.config.clearance)

    def plan(self, start: Pose, goal: Pose, obstacles: PointObstacles, bounds: Bounds2D) -> PlanResult:
        started = perf_counter()
        initial, final = planar_state(start), planar_state(goal)
        a, b = initial[:2], final[:2]
        frame = obstacles.cloud.frame
        if start.wrd_frame != frame or goal.wrd_frame != frame:
            raise ValueError("start, goal and obstacle frames must agree and be explicit")
        cfg = self.config
        extensions = 0
        goal_yaw = final[2] if cfg.goal_heading_required else None
        objective = ClearanceObjective(obstacles, self.safety_footprint, bounds, cfg.safety_distance, cfg.safety_weight)

        def finish(xy, status):
            if status == 'success':
                xy = prefer_clearance(xy, obstacles, self.safety_footprint, bounds, initial[2], goal_yaw,
                                      cfg.safety_distance, cfg.safety_weight, started+cfg.time_budget)
                xy = self._densify(xy)
            return PlanResult(path_poses(xy, frame, start.ego_frame), status, extensions, perf_counter() - started)

        def free(p, q):
            return obstacles.rectangle_segment_free(p, q, self.safety_footprint, bounds)

        def path_free(xy):
            return obstacles.path_free(xy, self.safety_footprint, bounds,
                                       start_yaw=initial[2], goal_yaw=goal_yaw)

        if obstacles.clearances([initial], self.safety_footprint, bounds)[0] <= 0:
            return finish([], "invalid_start")
        if cfg.goal_heading_required and obstacles.clearances([final], self.safety_footprint, bounds)[0] <= 0:
            return finish([], "invalid_goal")
        if path_free([a, b]):
            return finish(np.array([a, b]), "success")
        trees = [_Tree(a, cfg.max_extensions, initial[2]), _Tree(b, cfg.max_extensions, final[2], True)]
        deadline = started + cfg.time_budget - min(.15, cfg.time_budget*.15)

        def available():
            return extensions < cfg.max_extensions and perf_counter() < deadline

        def extend(tree, target):
            nonlocal extensions
            extensions += 1
            nodes = tree.nodes[:tree.size]
            squared = np.sum((nodes-target)**2,axis=1)
            # An XY-nearest node can face into a wall. A few nearby headings
            # keep it from monopolizing a passage that another branch can enter.
            nearest_ids=np.argsort(squared)[:6]
            for nearest in nearest_ids:
                diff=target-nodes[nearest]
                distance=float(np.linalg.norm(diff))
                if distance<1e-10: return int(nearest),True
                new=nodes[nearest]+diff*min(1.,cfg.step_size/distance)
                if not (free(new,nodes[nearest]) if tree.reverse else free(nodes[nearest],new)): continue
                direction=-diff if tree.reverse else diff
                heading=float(np.arctan2(direction[1],direction[0]))
                free_goal_heading=tree.reverse and nearest==0 and not cfg.goal_heading_required
                if not free_goal_heading and not obstacles.rotation_free(nodes[nearest],tree.heading[nearest],heading,self.safety_footprint,bounds): continue
                break
            else: return None,False
            index = tree.size
            tree.nodes[index] = new
            tree.heading[index] = heading
            tree.parent[index] = nearest
            tree.size += 1
            return index, distance <= cfg.step_size

        active = 0
        while available():
            first, second = trees[active], trees[1 - active]
            if self.rng.random() < cfg.goal_bias:
                target = second.nodes[0]
            else:
                lower,upper=np.array([bounds.xmin,bounds.ymin]),np.array([bounds.xmax,bounds.ymax])
                if self.rng.random()<.8:
                    padding=max(2.,float(np.linalg.norm(b-a))*.6)
                    lower=np.maximum(lower,np.minimum(a,b)-padding)
                    upper=np.minimum(upper,np.maximum(a,b)+padding)
                target=self.rng.uniform(lower,upper)
            i, _ = extend(first, target)
            if i is not None:
                while available():
                    j, reached = extend(second, first.nodes[i])
                    if j is None:
                        break
                    if reached:
                        left, right = first.branch(i), second.branch(j)
                        if active == 1:
                            left, right = right, left
                        xy = np.concatenate((left, right[-2::-1]))
                        if not path_free(xy):
                            break
                        for _ in range(cfg.shortcut_attempts):
                            if len(xy) <= 2 or perf_counter() >= deadline:
                                break
                            lo, hi = np.sort(self.rng.choice(len(xy), 2, replace=False))
                            candidate = np.concatenate((xy[:lo + 1], xy[hi:]))
                            if (hi > lo + 1 and objective.edge(xy[lo], xy[hi]) <= objective.path(xy[lo:hi+1])+1e-9
                                    and path_free(candidate)):
                                xy = candidate
                        return finish(xy, "success")
            active = 1 - active
        return finish([], "budget_exhausted")

    def _densify(self, xy):
        return sparse_polyline(xy) if self.config.path_spacing is None else densify_path(xy, self.config.path_spacing)

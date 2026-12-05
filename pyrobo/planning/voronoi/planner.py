"""Point-cloud Voronoi roadmap and bounded D* Lite search; no occupancy grid."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from graphmap.pose import Pose
from scipy.spatial import QhullError, Voronoi, cKDTree

from ..common import PlanResult, densify_path
from ..clearance import ClearanceObjective
from pyrobo.geometry.collision import PointObstacles
from pyrobo.core.obstacles import Bounds2D
from pyrobo.core.footprint import Footprint
from pyrobo.core.geometry import path_poses, planar_state, positive
from .dstar_lite import DStarLiteGraph


@dataclass(frozen=True)
class VoronoiConfig:
    goal_heading_required: bool = True
    boundary_step: float = 0.5
    max_edge_length: float = 15.0
    connection_neighbors: int = 32
    path_spacing: float = 0.15
    clearance: float = 0.12
    safety_distance: float = 0.5
    safety_weight: float = 1.0
    time_budget: float = 0.2
    max_sites: int = 20000
    max_edge_checks: int = 50000
    max_expansions: int = 10000

    def __post_init__(self):
        if type(self.goal_heading_required) is not bool: raise ValueError("goal_heading_required must be boolean")
        for name in ("boundary_step", "max_edge_length", "path_spacing", "safety_distance", "time_budget"):
            positive(getattr(self, name), name)
        for name in ("clearance", "safety_weight"):
            positive(getattr(self, name), name, zero=True)
        for name, lower in (("connection_neighbors", 1), ("max_sites", 4),
                            ("max_edge_checks", 1), ("max_expansions", 1)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")


class _BudgetExhausted(Exception):
    pass


class VoronoiPlanner:
    """Cache one roadmap; rebuild on obstacle/goal/bounds/frame changes.

    Same-map replans reconnect the measured start and reuse D* Lite's costs.
    Point-cloud snapshots replace the map; points are never accumulated or
    implicitly downsampled. Qhull is one non-interruptible, size-limited call.
    """
    def __init__(self, config: VoronoiConfig | None = None, footprint: Footprint | None = None):
        self.config = config or VoronoiConfig()
        self.footprint = footprint or Footprint()
        self.reset()

    def reset(self):
        self._signature = None
        self._points = None
        self._nodes = np.empty((0, 2))
        self._dstar = None
        self._turn_rejections = {}
        self._roadmap_key = None
        self._roadmap = None

    def reuse_roadmap(self, other):
        """Share immutable geometry for a heading-only retry; D* stays separate."""
        if other._roadmap is not None:
            self._roadmap_key, self._roadmap = other._roadmap_key, other._roadmap

    @property
    def radius(self):
        """Broad-phase bound; not the collision shape."""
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
        cfg, footprint = self.config, self.safety_footprint
        goal_yaw = final[2] if cfg.goal_heading_required else None
        deadline = started + cfg.time_budget
        diagnostics = {"roadmap_only": True, "reused_graph": False, "sites": 0, "vertices": 0, "edges": 0, "edge_checks": 0}
        expansions = 0
        objective = ClearanceObjective(obstacles, footprint, bounds, cfg.safety_distance, cfg.safety_weight)

        def finish(xy, status):
            return PlanResult(path_poses(xy, frame, start.ego_frame), status, expansions,
                              perf_counter() - started, diagnostics)

        def check_budget():
            if perf_counter() >= deadline:
                raise _BudgetExhausted

        def edge_cost(p, q, both=True):
            check_budget()
            if diagnostics["edge_checks"] >= cfg.max_edge_checks:
                raise _BudgetExhausted
            diagnostics["edge_checks"] += 1
            length = float(np.linalg.norm(q - p))
            if (length > cfg.max_edge_length
                    or not obstacles.rectangle_segment_free(p, q, footprint, bounds)
                    or (both and not obstacles.rectangle_segment_free(q, p, footprint, bounds))):
                return np.inf
            # Samples influence preference only. Safety uses the exact whole edge above.
            return max(objective.edge(p, q), 1e-12)

        if obstacles.clearances([initial], footprint, bounds)[0] <= 0:
            return finish([], "invalid_start")
        if cfg.goal_heading_required and obstacles.clearances([final], footprint, bounds)[0] <= 0:
            return finish([], "invalid_goal")
        # Terminal heading and wall-clock budget do not change graph geometry.
        roadmap_cfg = replace(cfg, time_budget=1., goal_heading_required=True)
        roadmap_key = (bounds, frame, obstacles.point_radius, roadmap_cfg, self.footprint, getattr(obstacles, 'cache_key', None))
        cached_roadmap = (self._roadmap_key == roadmap_key and self._roadmap is not None
                          and np.array_equal(self._roadmap[0], obstacles.xy))
        signature = (*roadmap_key, cfg.goal_heading_required, tuple(final))
        reuse = self._signature == signature and np.array_equal(self._points, obstacles.xy)
        diagnostics["reused_graph"] = reuse
        try:
            check_budget()
            if reuse:
                nodes = self._nodes.copy()
                graph = self._dstar
                # A turn rejected for one incoming heading can be reachable
                # after relocation/reconnection. Restore before a fresh repair.
                for (u, v), cost in self._turn_rejections.items():
                    graph.update_edge(u, v, cost)
                self._turn_rejections.clear()
            elif cached_roadmap:
                _, vertices, base_edges = self._roadmap
                nodes = np.vstack((vertices, a, b))
                edges = {i: row.copy() for i, row in base_edges.items()}
                edges[len(vertices)], edges[len(vertices)+1] = {}, {}
                graph = DStarLiteGraph()
                graph.init_graph(len(nodes)-2, len(nodes)-1, dict(enumerate(map(tuple, nodes))), edges)
                self._turn_rejections.clear()
                diagnostics['reused_roadmap'] = True
            else:
                self.reset()
                sites = self._sites(obstacles.xy, bounds)
                diagnostics["sites"] = len(sites)
                check_budget()
                vor = Voronoi(sites)
                check_budget()
                # Orientation is unknown here. Keep vertices for rectangular
                # edge checks instead of rejecting narrow passages with a disk.
                valid = np.isfinite(vor.vertices).all(axis=1) & bounds.contains(vor.vertices)
                indices = np.flatnonzero(valid)
                inner = max(0., min(footprint.length / 2 - abs(footprint.offset_x), footprint.width / 2))
                valid[indices] &= obstacles.tree.query(vor.vertices[indices])[0] > inner + footprint.margin + obstacles.point_radius
                vertices = vor.vertices[valid]
                mapping = np.full(len(valid), -1, dtype=int)
                mapping[valid] = np.arange(len(vertices))
                nodes = np.vstack((vertices, a, b))
                edges = {i: {} for i in range(len(nodes))}
                for ridge, generators in zip(vor.ridge_vertices, vor.ridge_points):
                    check_budget()
                    # -1 means an infinite ridge, never an index into the final vertex.
                    if len(ridge) != 2 or min(ridge) < 0:
                        continue
                    u, v = mapping[ridge]
                    if u < 0 or v < 0 or u == v:
                        continue
                    # Adjacent samples of the same wall create spurious outward
                    # branches. Retain ridges supported by separated surfaces.
                    middle = (nodes[u]+nodes[v])/2
                    rays = sites[generators]-middle
                    norm = np.linalg.norm(rays, axis=1)
                    if rays[0]@rays[1] > .5*norm.prod():
                        diagnostics['same_surface_ridges_removed'] = diagnostics.get('same_surface_ridges_removed', 0)+1
                        continue
                    cost = edge_cost(nodes[u], nodes[v])
                    if np.isfinite(cost):
                        edges[u][v] = edges[v][u] = cost
                self._roadmap_key = roadmap_key
                self._roadmap = (obstacles.xy.copy(), vertices.copy(),
                                 {i: edges[i].copy() for i in range(len(vertices))})
                graph = DStarLiteGraph()
                graph.init_graph(len(nodes) - 2, len(nodes) - 1,
                                 dict(enumerate(map(tuple, nodes))), edges)

            diagnostics["vertices"] = len(nodes) - 2
            start_id, goal_id = len(nodes) - 2, len(nodes) - 1
            tree = cKDTree(nodes[:start_id])

            def connections(position, goal_endpoint=False):
                if start_id == 0:
                    return {}
                ids = np.atleast_1d(tree.query(position, k=min(max(128,cfg.connection_neighbors), start_id))[1])
                result = {}
                for node_id in ids:
                    check_budget()
                    p,q=(nodes[node_id],position) if goal_endpoint else (position,nodes[node_id])
                    yaw=goal_yaw if goal_endpoint else initial[2]
                    heading=np.arctan2(q[1]-p[1],q[0]-p[0])
                    if yaw is not None and not obstacles.rotation_free(position,yaw,heading,footprint,bounds): continue
                    cost=edge_cost(p,q,both=False)
                    if np.isfinite(cost):
                        result[int(node_id)] = cost
                return result

            # Prepare both sets before mutating an existing incremental search.
            start_edges = connections(a)
            goal_edges = None if reuse else connections(b,goal_endpoint=True)
            check_budget()
            nodes[start_id] = a
            graph.move_start(start_id, a)
            for node_id in set(graph.edges[start_id]) | start_edges.keys():
                graph.update_edge(start_id, node_id, start_edges.get(node_id, np.inf))
            if goal_edges is not None:
                for node_id, cost in goal_edges.items():
                    graph.update_edge(goal_id, node_id, cost)
            self._nodes, self._dstar = nodes, graph
            self._signature, self._points = signature, obstacles.xy.copy()
            diagnostics["edges"] = sum(bool(np.isfinite(cost)) for row in graph.edges.values() for cost in row.values()) // 2
            # XY roadmaps do not encode turn history. If an extracted corner
            # cannot rotate its rectangle, remove that outgoing edge and repair
            # D* Lite under the same budget. This is conservative, not SE(2).
            while True:
                status = graph.compute_shortest_path(max_expansions=cfg.max_expansions - expansions, deadline=deadline)
                expansions += graph.expansions
                if status != "success":
                    return finish([], status)
                path_ids = graph.get_path()
                if not path_ids:
                    return finish([], "no_path")
                check_budget()
                previous = initial[2]
                rejected = None
                for u, v in zip(path_ids[:-1], path_ids[1:]):
                    check_budget()
                    heading = np.arctan2(*(nodes[v] - nodes[u])[::-1])
                    if not obstacles.rotation_free(nodes[u], previous, heading, footprint, bounds):
                        rejected = (u, v)
                        break
                    previous = heading
                if rejected is None and goal_yaw is not None and not obstacles.rotation_free(b,previous,goal_yaw,footprint,bounds):
                    rejected = tuple(path_ids[-2:])
                if rejected is None:
                    return finish(densify_path(nodes[path_ids], cfg.path_spacing), "success")
                self._turn_rejections[rejected] = graph.edges[rejected[0]][rejected[1]]
                graph.update_edge(*rejected, np.inf)
        except _BudgetExhausted:
            return finish([], "budget_exhausted")
        except QhullError:
            self.reset()
            return finish([], "degenerate_geometry")

    def _sites(self, xy, bounds):
        cfg = self.config
        # A physical rectangular workspace replaces the old inferred convex hull.
        # Its samples close the diagram; boundary collision checks remain analytic.
        corners = np.array([[bounds.xmin, bounds.ymin], [bounds.xmax, bounds.ymin],
                            [bounds.xmax, bounds.ymax], [bounds.xmin, bounds.ymax]])
        lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        counts = np.maximum(2, np.ceil(lengths / cfg.boundary_step))
        if len(xy) + counts.sum() > cfg.max_sites:
            raise _BudgetExhausted
        boundary = [np.linspace(a, b, int(n), endpoint=False)
                    for a, b, n in zip(corners, np.roll(corners, -1, axis=0), counts)]
        # Exact duplicates have identical geometry; all original points stay in the collision index.
        return np.unique(np.vstack((xy, *boundary)), axis=0)

"""Point index and oriented rectangular collision queries; no map rasterization."""
import numpy as np
from scipy.spatial import cKDTree
from ..core.obstacles import Bounds2D, PointCloud
from ..core.footprint import Footprint
from ..core.geometry import positive, wrap_angle

class PointObstacles:
    """KD-tree index of a cloud's XY projection; the source XYZ cloud is retained."""
    def __init__(self, cloud: PointCloud, *, point_radius: float = 0.03,
                 z_range: tuple[float, float] | None = None):
        positive(point_radius, "point_radius", zero=True)
        self.cloud = cloud
        self.point_radius = point_radius
        mask = np.ones(len(cloud.points), dtype=bool)
        if z_range is not None:
            if len(z_range) != 2 or not np.isfinite(z_range).all() or z_range[0] > z_range[1]:
                raise ValueError("z_range must be a finite ordered pair")
            mask = (cloud.points[:, 2] >= z_range[0]) & (cloud.points[:, 2] <= z_range[1])
        self.xy = np.array(cloud.points[mask, :2], copy=True)
        self.xy.setflags(write=False)
        self.tree = cKDTree(self.xy)

    def segment_free(self, a, b, radius: float, bounds: Bounds2D) -> bool:
        """Exact segment-to-point distances for a swept disk (no edge sampling gaps)."""
        a, b = np.asarray(a), np.asarray(b)
        if not bounds.contains(a, radius) or not bounds.contains(b, radius):
            return False
        radius = radius + self.point_radius
        d = b - a
        length2 = float(d @ d)
        ids = self.tree.query_ball_point((a + b) / 2, np.sqrt(length2) / 2 + radius)
        if not ids:
            return True
        q = self.xy[ids] - a
        t = np.clip(q @ d / length2, 0, 1) if length2 > 1e-20 else np.zeros(len(q))
        return bool(np.all(np.linalg.norm(q - t[:, None] * d, axis=1) > radius))

    def clearances(self, states: np.ndarray, footprint: Footprint, bounds: Bounds2D) -> np.ndarray:
        """Signed distance from every oriented rectangle to points and workspace edges.

        Query a circumscribed neighborhood only where the nearest-point lower bound
        is small. Farther-away values are conservative lower bounds, sufficient for
        both collision rejection and the clearance cost.
        """
        states = np.asarray(states, dtype=float)
        shape = states.shape[:-1]
        s = states.reshape(-1, 3)
        yaw = s[:, 2]
        c, sn = np.cos(yaw), np.sin(yaw)
        xy = s[:, :2] + footprint.offset_x * np.column_stack((c, sn))
        hx, hy = footprint.length / 2, footprint.width / 2
        ex, ey = np.abs(c) * hx + np.abs(sn) * hy, np.abs(sn) * hx + np.abs(c) * hy
        bound = np.minimum.reduce([xy[:, 0] - bounds.xmin - ex, bounds.xmax - xy[:, 0] - ex,
                                   xy[:, 1] - bounds.ymin - ey, bounds.ymax - xy[:, 1] - ey])
        radius = np.hypot(hx, hy)
        nearest = self.tree.query(xy)[0]
        clearance = nearest - radius - self.point_radius
        near = np.flatnonzero(clearance < 0.25 + footprint.margin)
        if len(near):
            reach = radius + self.point_radius + footprint.margin + .25
            groups = []
            if len(near) >= 24:
                center = xy[near].mean(axis=0)
                spread = np.linalg.norm(xy[near]-center, axis=1).max()
                if spread <= .25:
                    groups = [near]
                    near = np.empty(0, dtype=int)
                else:
                    # Long/braking trajectories need several shared neighborhoods.
                    # Group only the queries, never the obstacle points or poses.
                    cells = np.floor(xy[near]/.25).astype(np.int64)
                    _, labels, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
                    groups = [near[labels == key] for key in np.flatnonzero(counts >= 24)]
                    near = near[counts[labels] < 24]
            for group in groups:
                center = xy[group].mean(axis=0)
                spread = np.linalg.norm(xy[group]-center, axis=1).max()
                # The enclosing query contains every original query ball.
                ids = self.tree.query_ball_point(center, reach+spread)
                clearance[group] = footprint.margin+.25
                if ids:
                    points = self.xy[ids]
                    chunk = max(1, 250_000//len(points))
                    for start in range(0, len(group), chunk):
                        rows = group[start:start+chunk]
                        qx = points[None, :, 0]-xy[rows, None, 0]
                        qy = points[None, :, 1]-xy[rows, None, 1]
                        dx = abs(c[rows, None]*qx+sn[rows, None]*qy)-hx
                        dy = abs(-sn[rows, None]*qx+c[rows, None]*qy)-hy
                        # Reduce squared exterior distance before taking its root.
                        # If any point is inside, its exterior distance is zero;
                        # otherwise all interior distances are zero. Thus these
                        # two minima give the exact minimum signed distance.
                        outside2 = np.maximum(dx, 0)**2 + np.maximum(dy, 0)**2
                        inside = np.minimum(np.maximum(dx, dy).min(axis=1), 0)
                        signed = np.sqrt(outside2.min(axis=1)) + inside
                        clearance[rows] = np.minimum(footprint.margin+.25, signed-self.point_radius)
            if not len(near):
                return (np.minimum(clearance, bound)-footprint.margin).reshape(shape)
            neighbors = self.tree.query_ball_point(xy[near], reach, return_sorted=False)
            lengths = np.fromiter(map(len, neighbors), dtype=int, count=len(near))
            if lengths.sum():
                rows = np.repeat(near, lengths)
                ids = np.concatenate(neighbors).astype(int)
                q = self.xy[ids] - xy[rows]
                dx = abs(c[rows]*q[:, 0]+sn[rows]*q[:, 1])-hx
                dy = abs(-sn[rows]*q[:, 0]+c[rows]*q[:, 1])-hy
                signed = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
                # Each neighborhood is contiguous. A segmented reduction gives
                # the same minimum without a scatter for every obstacle pair.
                clearance[near] = footprint.margin + 0.25
                present = lengths > 0
                starts = np.r_[0, np.cumsum(lengths)[:-1]][present]
                clearance[near[present]] = np.minimum(footprint.margin+.25,
                    np.minimum.reduceat(signed-self.point_radius, starts))
        return (np.minimum(clearance, bound) - footprint.margin).reshape(shape)

    def rectangle_segment_free(self, a, b, footprint: Footprint, bounds: Bounds2D) -> bool:
        """Exact translation sweep of a rectangle aligned with the segment.

        A translating rectangle sweeps one longer rectangle. KD-tree circles only
        select points; the final collision predicate always uses the rectangle.
        """
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        delta = b - a
        length = float(np.linalg.norm(delta))
        yaw = float(np.arctan2(delta[1], delta[0])) if length else 0.0
        sweep = Footprint(footprint.length + length, footprint.width,
                          footprint.margin, footprint.offset_x)
        return bool(self.clearances([[*((a + b) / 2), yaw]], sweep, bounds)[0] > 0)

    def rotation_free(self, xy, first: float, last: float, footprint: Footprint,
                      bounds: Bounds2D) -> bool:
        """Conservative continuous rectangle rotation, including between samples."""
        angle = float(wrap_angle(last - first))
        if abs(angle) < 1e-12:
            return bool(self.clearances([[*xy, first]], footprint, bounds)[0] > 0)
        # Half-interval corner travel bounds cover every orientation. Refine only
        # ambiguous intervals; unresolved contact is rejected, never skipped.
        intervals = [(first, first + angle)]
        for _ in range(12):
            states = np.array([[*xy, yaw] for pair in intervals for yaw in pair])
            clear = self.clearances(states, footprint, bounds).reshape(-1, 2)
            if np.any(clear <= 0):
                return False
            pending = []
            for (lo, hi), values in zip(intervals, clear):
                if min(values) <= footprint.radius * abs(hi - lo) / 2:
                    mid = (lo + hi) / 2
                    pending.extend(((lo, mid), (mid, hi)))
            if not pending:
                return True
            intervals = pending
        return False

    def rotations_free(self, xy, first, last, footprint: Footprint, bounds: Bounds2D):
        """The same adaptive rotation proof, batched across independent centers."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        lo = np.broadcast_to(first, (len(xy),)).copy()
        hi = lo + wrap_angle(np.broadcast_to(last, lo.shape)-lo)
        ids = np.arange(len(xy))
        safe = np.ones(len(xy), dtype=bool)
        for _ in range(12):
            if not len(ids): return safe
            states = np.column_stack((np.repeat(xy[ids], 2, axis=0), np.column_stack((lo, hi)).ravel()))
            clear = self.clearances(states, footprint, bounds).reshape(-1, 2)
            failed = np.any(clear <= 0, axis=1)
            safe[ids[failed]] = False
            pending = (~failed) & (clear.min(axis=1) <= footprint.radius*abs(hi-lo)/2)
            ids, lo, hi = ids[pending], lo[pending], hi[pending]
            mid = (lo+hi)/2
            ids = np.repeat(ids, 2)
            lo, hi = np.column_stack((lo, mid)).ravel(), np.column_stack((mid, hi)).ravel()
        safe[ids] = False
        return safe

    def path_free(self, xy, footprint: Footprint, bounds: Bounds2D, *,
                  start_yaw: float | None = None, goal_yaw: float | None = None) -> bool:
        """Check straight sweeps and the rotation envelope at every corner."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not len(xy):
            return False
        xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]
        if len(xy) > 2:
            directions = np.diff(xy, axis=0)
            directions /= np.linalg.norm(directions, axis=1)[:, None]
            corners = np.linalg.norm(np.diff(directions, axis=0), axis=1) > 1e-9
            xy = xy[np.r_[True, corners, True]]
        delta = np.diff(xy, axis=0)
        headings = np.arctan2(delta[:, 1], delta[:, 0])
        previous = start_yaw if start_yaw is not None else (headings[0] if len(headings) else 0.)
        if (type(self).rotation_free is not PointObstacles.rotation_free
                or type(self).rectangle_segment_free is not PointObstacles.rectangle_segment_free):
            for i, heading in enumerate(headings):
                if not self.rotation_free(xy[i], previous, heading, footprint, bounds): return False
                if not self.rectangle_segment_free(xy[i], xy[i+1], footprint, bounds): return False
                previous = heading
            return self.rotation_free(xy[-1], previous, goal_yaw if goal_yaw is not None else previous,
                                      footprint, bounds)
        if not len(headings):
            return self.rotation_free(xy[0], previous, goal_yaw if goal_yaw is not None else previous,
                                      footprint, bounds)
        first = np.r_[previous, headings]
        last = np.r_[headings, goal_yaw if goal_yaw is not None else headings[-1]]
        lo, hi, centers = first, first + wrap_angle(last-first), xy
        # All corners share one rectangle. Batch the same adaptive rotation
        # proof instead of dispatching many tiny KD-tree/NumPy queries.
        for _ in range(12):
            states = np.column_stack((np.repeat(centers, 2, axis=0), np.column_stack((lo, hi)).ravel()))
            clear = self.clearances(states, footprint, bounds).reshape(-1, 2)
            if np.any(clear <= 0): return False
            pending = clear.min(axis=1) <= footprint.radius * abs(hi-lo) / 2
            if not pending.any(): break
            mid = (lo[pending]+hi[pending])/2
            lo, hi = np.column_stack((lo[pending], mid)).ravel(), np.column_stack((mid, hi[pending])).ravel()
            centers = np.repeat(centers[pending], 2, axis=0)
        else:
            return False
        lengths = np.linalg.norm(delta, axis=1)
        # An enlarged common shape proves most translations in one query.
        # Ambiguous edges retain the original exact individual sweep check.
        shape = Footprint(footprint.length+float(lengths.max()), footprint.width,
                          footprint.margin, footprint.offset_x)
        states = np.column_stack(((xy[:-1]+xy[1:])/2, headings))
        proven = self.clearances(states, shape, bounds) > 0
        return all(self.rectangle_segment_free(xy[i], xy[i+1], footprint, bounds)
                   for i in np.flatnonzero(~proven))


"""Continuous rectangular sweep reduction, independent of a control policy."""
import numpy as np
from ..core.footprint import Footprint
from .collision import PointObstacles


def swept_clearances(poses, sweep, world, footprint, bounds, valid_time_mask=None):
    count = len(poses)
    if not count:
        return np.empty(0)
    # Latency prefixes and stopped tails contain exactly repeated poses across
    # candidates. Keep every time/sweep entry, but query each pose only once.
    if poses.size >= 48:
        unique, inverse = np.unique(poses.reshape(-1, 3), axis=0, return_inverse=True)
        clear = world.clearances(unique, footprint, bounds)[inverse].reshape(poses.shape[:-1])
    else:
        clear = world.clearances(poses, footprint, bounds)
    valid = np.ones_like(clear, dtype=bool) if valid_time_mask is None else valid_time_mask
    # The first stopped endpoint stays valid; only repeated padding is ignored.
    intervals = np.minimum(clear[:, :-1], clear[:, 1:]) - sweep[:, 1:]
    ambiguous = (intervals <= 0) & (clear[:, :-1] > 0) & (clear[:, 1:] > 0) & valid[:, 1:]
    indices = np.argwhere(ambiguous)
    if len(indices) and isinstance(world, PointObstacles) and type(world).rotation_free is PointObstacles.rotation_free:
        rows, columns = indices.T
        first, last = poses[rows, columns], poses[rows, columns+1]
        distance = np.linalg.norm(last[:, :2]-first[:, :2], axis=1)
        angle = abs(last[:, 2]-first[:, 2])
        pure = (distance < 1e-10) & np.isclose(2*sweep[rows, columns+1], footprint.radius*angle, atol=1e-10, rtol=1e-8)
        # All candidates keep their individual centers and angles. Batch only
        # the equivalent rotation proof; custom rotation predicates still run.
        proven = world.rotations_free(first[pure, :2], first[pure, 2], last[pure, 2], footprint, bounds)
        intervals[rows[pure][proven], columns[pure][proven]] = 1e-12
        indices = indices[~pure]
    if len(indices) > 1:
        rows, columns = indices.T
        first, last = poses[rows, columns], poses[rows, columns+1]
        distance = np.linalg.norm(last[:, :2]-first[:, :2], axis=1)
        straight = (abs(last[:, 2]-first[:, 2]) < 1e-10) & np.isclose(
            2*sweep[rows, columns+1], distance, atol=1e-10, rtol=1e-8)
        selected = np.flatnonzero(straight)
        if len(selected) > 1:
            # A shared enclosing rectangle proves most parallel translations
            # in one query. Keep its conservative clearance; refine every
            # unresolved interval with its own exact length below.
            shape = Footprint(footprint.length+float(distance[straight].max()), footprint.width,
                              footprint.margin, footprint.offset_x)
            centers = np.column_stack(((first[straight, :2]+last[straight, :2])/2, first[straight, 2]))
            proof = world.clearances(centers, shape, bounds)
            proven = selected[proof > 0]
            intervals[rows[proven], columns[proven]] = proof[proof > 0]
            keep = np.ones(len(indices), dtype=bool)
            keep[proven] = False
            indices = indices[keep]
    for row, column in indices:
        first, last = poses[row, column], poses[row, column+1]
        distance = float(np.linalg.norm(last[:2]-first[:2]))
        angle = abs(float(last[2]-first[2]))
        travel = 2*sweep[row, column+1]
        # Equality of endpoint displacement and integrated travel guarantees
        # monotonicity; mixed curves retain the general conservative bound.
        if distance < 1e-10 and np.isclose(travel, footprint.radius*angle, atol=1e-10, rtol=1e-8):
            if world.rotation_free(first[:2], first[2], last[2], footprint, bounds):
                intervals[row, column] = 1e-12
        elif angle < 1e-10 and np.isclose(travel, distance, atol=1e-10, rtol=1e-8):
            shape = Footprint(footprint.length+distance, footprint.width, footprint.margin, footprint.offset_x)
            center = [[*((first[:2]+last[:2])/2), first[2]]]
            intervals[row, column] = world.clearances(center, shape, bounds)[0]
    intervals = np.where(valid[:, 1:], intervals, np.inf)
    return np.minimum(np.where(valid, clear, np.inf).min(axis=1), intervals.min(axis=1, initial=np.inf))

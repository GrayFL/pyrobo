"""Bounded soft-clearance improvement of an already collision-checked polyline."""
from time import perf_counter
import numpy as np


class ClearanceObjective:
    """Integrated body clearance cost shared by search and simplification."""
    def __init__(self, obstacles, footprint, bounds, distance, weight):
        self.obstacles, self.footprint, self.bounds = obstacles, footprint, bounds
        self.distance, self.weight, self.cache = distance, weight, {}

    def edge(self, a, b):
        key = (*a, *b)
        if key not in self.cache:
            delta = b-a
            length = float(np.linalg.norm(delta))
            cost = length
            if self.distance > 0 and self.weight > 0:
                count = max(2, min(512, int(np.ceil(length/max(.03, min(.15, self.distance/2))))+1))
                sample = np.column_stack((np.linspace(a, b, count), np.full(count, np.arctan2(delta[1], delta[0]))))
                clear = self.obstacles.clearances(sample, self.footprint, self.bounds)
                # Near-contact routes must not win by shaving a few centimetres
                # off the length. The preference stays finite in narrow gaps.
                penalty = np.maximum(0., (self.distance+.05)/(.05+np.maximum(clear, 0.))-1.)
                cost *= 1.+self.weight*(float(np.mean(penalty))+.5*float(np.max(penalty)))
            self.cache[key] = cost
        return self.cache[key]

    def path(self, xy):
        return sum(self.edge(a, b) for a, b in zip(xy[:-1], xy[1:]))


def sparse_polyline(xy):
    points = []
    for p in np.asarray(xy, float).reshape(-1, 2):
        if points and np.linalg.norm(p-points[-1]) < 1e-9: continue
        while len(points) > 1:
            a, b = points[-1]-points[-2], p-points[-1]
            if abs(a[0]*b[1]-a[1]*b[0]) > 1e-9*np.linalg.norm(a)*np.linalg.norm(b) or a@b < 0: break
            points.pop()
        points.append(p)
    return np.asarray(points).reshape(-1, 2)


def prefer_clearance(xy, obstacles, footprint, bounds, start_yaw, goal_yaw,
                     distance, weight, deadline):
    """Preference only: fixed endpoints and full-body safety remain hard checks.

    Samples measure edge cost; they never become output waypoints. New corners
    are retained only when a lateral detour improves length + clearance cost.
    Narrow passages and endpoints near obstacles remain feasible.
    """
    route = sparse_polyline(xy)
    if len(route) < 2 or distance <= 0 or weight <= 0: return route
    deadline = min(deadline, perf_counter()+.25)
    if len(route)>64 or perf_counter()>=deadline: return route
    objective = ClearanceObjective(obstacles, footprint, bounds, distance, weight)
    def edge(a, b):
        cost = objective.edge(a, b)
        return cost, cost-float(np.linalg.norm(b-a))
    def cost(path):
        result=0.
        for a,b in zip(path[:-1],path[1:]):
            if perf_counter()>=deadline: return np.inf
            result+=edge(a,b)[0]
        return result
    best_cost = cost(route)
    for _ in range(4):
        if perf_counter() >= deadline: break
        proposals = []
        # Move existing corners first. In a short optimization budget, adding
        # mid-edge points must not starve adjustment of the actual waypoints.
        corners = sorted(range(1, len(route)-1),
                         key=lambda i: edge(route[i-1],route[i])[1]+edge(route[i],route[i+1])[1], reverse=True)[:8]
        for i in corners:
            proposals.append(np.delete(route, i, axis=0))
            for scale in (1., .5, .25):
                for direction in ([1,0],[-1,0],[0,1],[0,-1]):
                    candidate = route.copy()
                    candidate[i] += scale*distance*np.asarray(direction)
                    proposals.append(candidate)
        # Only edges with unmet preference need a detour candidate.
        edges = sorted(range(len(route)-1), key=lambda i: edge(route[i],route[i+1])[1], reverse=True)[:8]
        for i in edges:
            a, b = route[i:i+2]
            length = np.linalg.norm(b-a)
            if edge(a,b)[1] < 1e-6 or length < .15: continue
            normal = np.array([a[1]-b[1], b[0]-a[0]])/length
            for scale in (1., 2., .5):
                for side in (1., -1.):
                    point = (a+b)/2 + side*scale*distance*normal
                    proposals.append(np.insert(route, i+1, point, axis=0))
        best = None
        for candidate in proposals:
            if perf_counter() >= deadline: break
            candidate_cost = cost(candidate)
            if candidate_cost >= best_cost-1e-7: continue
            if obstacles.path_free(candidate, footprint, bounds, start_yaw=start_yaw, goal_yaw=goal_yaw):
                best, best_cost = candidate, candidate_cost
        if best is None: break
        route = best
    return sparse_polyline(route)


def simplify_clearance(xy, obstacles, footprint, bounds, start_yaw, goal_yaw,
                       distance, weight, deadline):
    """Remove longest visible detours first without increasing clearance cost.

    Unlike random shortcut attempts, one bounded sweep also visits a zigzag's
    long spans. Every accepted route retains continuous rectangle/turn checks;
    cost samples are never added as output waypoints.
    """
    route = sparse_polyline(xy)
    objective = ClearanceObjective(obstacles, footprint, bounds, distance, weight)
    i = 0
    while i+2 < len(route) and perf_counter() < deadline:
        costs = [0.]
        for a, b in zip(route[i:-1], route[i+1:]):
            if perf_counter() >= deadline:
                return route
            costs.append(costs[-1]+objective.edge(a, b))
        for j in range(len(route)-1, i+1, -1):
            if perf_counter() >= deadline:
                return route
            if objective.edge(route[i], route[j]) > costs[j-i]+1e-9:
                continue
            candidate = np.concatenate((route[:i+1], route[j:]))
            if obstacles.path_free(candidate, footprint, bounds,
                                   start_yaw=start_yaw, goal_yaw=goal_yaw):
                route = candidate
                break
        i += 1
    return sparse_polyline(route)

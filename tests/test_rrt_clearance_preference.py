import numpy as np
import pytest
from pyrobo import Bounds2D, Footprint, PointCloud, PointObstacles, pose2d
from pyrobo.planning import RRTConnect, RRTConnectConfig


def plan(points, *, weight=2., distance=.3, bounds=None):
    world=PointObstacles(PointCloud(points),point_radius=.01)
    planner=RRTConnect(RRTConnectConfig(path_spacing=None,clearance=0,time_budget=2.,
        safety_distance=distance,safety_weight=weight),Footprint(.2,.2,.01))
    bounds=bounds or Bounds2D(-2,2,-2,2)
    result=planner.plan(pose2d(-1,0,0),pose2d(1,0,0),world,bounds)
    assert result.success
    xy=result.path.position[:,:2]
    assert world.path_free(xy,planner.safety_footprint,bounds,start_yaw=0,goal_yaw=0)
    np.testing.assert_allclose(xy[[0,-1]],[[-1,0],[1,0]])
    return xy


def test_sparse_straight_route_has_no_interpolation():
    assert len(plan(np.empty((0,2))))==2


def test_soft_preference_moves_route_away_from_wall_without_changing_endpoints():
    points=np.column_stack((np.linspace(-1.8,1.8,160),np.full(160,-.16)))
    plain=plan(points,weight=0)
    preferred=plan(points)
    assert len(plain)==2
    assert preferred[:,1].max()>.15
    assert len(preferred)<=6


def test_narrow_corridor_stays_feasible_when_preference_cannot_fit():
    x=np.linspace(-1.8,1.8,160)
    points=np.vstack((np.column_stack((x,np.full(len(x),-.16))),np.column_stack((x,np.full(len(x),.16)))))
    xy=plan(points)
    assert np.max(abs(xy[:,1]))<.05


@pytest.mark.parametrize('values',[dict(safety_distance=-1),dict(safety_weight=float('nan')),dict(path_spacing=0)])
def test_invalid_preference(values):
    with pytest.raises(ValueError):RRTConnectConfig(**values)


def test_deterministic_shortcut_removes_long_zigzags_without_losing_clearance():
    from time import perf_counter
    from pyrobo.planning.clearance import simplify_clearance, ClearanceObjective
    x = np.linspace(-2, 2, 100)
    world = PointObstacles(PointCloud(np.vstack([np.column_stack((x, np.full(len(x), y)))
                                                 for y in [-.65, .65]])), point_radius=.01)
    footprint, bounds = Footprint(.2, .2, .01), Bounds2D(-2, 2, -1, 1)
    route = np.column_stack((np.linspace(-1.5, 1.5, 13), [.0]+[.15, -.15]*5+[.15, .0]))
    result = simplify_clearance(route, world, footprint, bounds, 0., 0., .3, 2., perf_counter()+1.)
    assert len(result) == 2
    np.testing.assert_allclose(result[[0, -1]], route[[0, -1]])
    objective = ClearanceObjective(world, footprint, bounds, .3, 2.)
    assert objective.path(result) <= objective.path(route)
    assert world.path_free(result, footprint, bounds, start_yaw=0., goal_yaw=0.)


def test_shortcut_keeps_clearance_detour_and_hard_obstacles():
    from time import perf_counter
    from pyrobo.planning.clearance import simplify_clearance, ClearanceObjective
    world = PointObstacles(PointCloud(np.column_stack((np.linspace(-.5, .5, 100), np.full(100, -.16)))), point_radius=.01)
    footprint, bounds = Footprint(.2, .2, .01), Bounds2D(-2, 2, -1, 1)
    route = np.array([[-1., 0.], [-.7, .4], [.7, .4], [1., 0.]])
    result = simplify_clearance(route, world, footprint, bounds, 0., 0., .3, 2., perf_counter()+1.)
    assert len(result) > 2 and result[:, 1].max() > .15
    objective = ClearanceObjective(world, footprint, bounds, .3, 2.)
    assert objective.path(result) <= objective.path(route)+1e-9
    assert world.path_free(result, footprint, bounds, start_yaw=0., goal_yaw=0.)

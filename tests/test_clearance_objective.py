from dataclasses import replace
import numpy as np

from pyrobo import Bounds2D, ChassisState, Footprint, PointCloud, PointObstacles, pose2d
from pyrobo.core import MotionRequest, MotionPolicy, RobotObservation
from pyrobo.core.paths import Path
from pyrobo.core.geometry import path_poses
from pyrobo.control.dwa import DWAConfig, DWAEngine
from pyrobo.planning import VoronoiPlanner, VoronoiConfig


def test_dwa_distinguishes_escaping_trajectories_with_the_same_start_clearance():
    cloud = PointCloud(np.column_stack((np.linspace(-4, 4, 161), np.full(161, -.22))))
    world = PointObstacles(cloud, point_radius=.01)
    engine = DWAEngine(DWAConfig(prediction_time=1.2, clearance_distance=.3), Footprint(.02, .02, .01))
    o = RobotObservation(ChassisState(pose2d(0, 0)), cloud, Bounds2D(-5, 5, -5, 5))
    req = MotionRequest(MotionPolicy.NAVIGATION, 0., path=Path(path_poses([[0, 0], [3, 0]])), goal=pose2d(3, 0))
    search = np.array([[.3, 0.], [.3, .4]])
    batch = engine.evaluate_candidates(o, req, search, world=world)
    assert batch.feasible.all()
    np.testing.assert_allclose(batch.clearance[0], batch.clearance[1], atol=.005)
    assert batch.cost_terms['clearance'][1] < .95*batch.cost_terms['clearance'][0]
    engine.config = replace(engine.config, clearance_distance=.1)
    small = engine.evaluate_candidates(o, req, search, world=world)
    np.testing.assert_array_equal(small.cost_terms['clearance'], [0., 0.])


def test_voronoi_open_corridor_still_searches_the_roadmap():
    x = np.linspace(-3, 3, 101)
    cloud = PointCloud(np.vstack([np.column_stack((x, np.full(len(x), y))) for y in [-1., 1.]]))
    world = PointObstacles(cloud, point_radius=.02)
    planner = VoronoiPlanner(VoronoiConfig(time_budget=2, clearance=0, safety_distance=.3), Footprint(.3, .3, .01))
    start, goal = pose2d(-2, -.6), pose2d(2, -.6)
    result = planner.plan(start, goal, world, Bounds2D(-3, 3, -1.5, 1.5))
    assert result.success and result.diagnostics['roadmap_only']
    assert result.diagnostics['vertices'] > 0
    # Direct visibility must not skip the corridor centre.
    assert result.path.position[:, 1].max() > -.1
    assert world.path_free(result.path.position[:, :2], planner.safety_footprint, Bounds2D(-3, 3, -1.5, 1.5), start_yaw=0, goal_yaw=0)


def test_initial_collision_rejects_batch_without_weakening_stop_checks():
    from unittest.mock import Mock
    cloud = PointCloud([[0., 0.]])
    world = PointObstacles(cloud)
    engine = DWAEngine(DWAConfig(), Footprint(.5, .5))
    observation = RobotObservation(ChassisState(pose2d(0, 0)), cloud, Bounds2D(-3, 3, -3, 3))
    request = MotionRequest(MotionPolicy.NAVIGATION, 0., path=Path(path_poses([[0, 0], [2, 0]])), goal=pose2d(2, 0))
    engine.evaluate_candidates = Mock(side_effect=AssertionError('infeasible batch should not be expanded'))
    result = engine.optimize(observation, request, collision_world=world)
    assert not result.safe
    assert result.diagnostics.reason == 'current_footprint_collision'
    engine.evaluate_candidates.assert_not_called()


def test_clustered_rectangle_queries_match_unbatched_clearances():
    rng = np.random.default_rng(21)
    for offset in [-.3, 0., .3]:
        world = PointObstacles(PointCloud(rng.uniform(-1.3,1.3,(1800,2))),point_radius=.035)
        footprint = Footprint(.8,.54,.015,offset)
        yaw = rng.uniform(-.25,.25,150)
        centers = rng.uniform(-.08,.08,(150,2))
        xy = centers-offset*np.column_stack((np.cos(yaw),np.sin(yaw)))
        states = np.column_stack((xy,yaw))
        bounds = Bounds2D(-2,2,-2,2)
        reference = np.array([world.clearances([state],footprint,bounds)[0] for state in states])
        np.testing.assert_allclose(world.clearances(states,footprint,bounds),reference,atol=1e-12,rtol=0.)
    # Empty neighborhoods and positive clearances must use the same clip/bounds.
    world = PointObstacles(PointCloud([[.7,.7],[.8,-.7],[-.8,.6]]),point_radius=.035)
    reference = np.array([world.clearances([state],footprint,bounds)[0] for state in states])
    np.testing.assert_allclose(world.clearances(states,footprint,bounds),reference,atol=1e-12,rtol=0.)


def test_spread_rectangle_batches_match_individual_queries():
    rng = np.random.default_rng(124)
    # Dense pose clusters plus sparse poses exercise both neighborhood paths.
    centers = np.vstack([rng.normal(center,.04,(100,2)) for center in [(-1,-1),(0,0),(1,1)]] +
                        [rng.uniform(-2,2,(40,2))])
    states = np.column_stack((centers,rng.uniform(-np.pi,np.pi,len(centers))))
    bounds = Bounds2D(-2.5,2.5,-2.5,2.5)
    for points in [rng.uniform(-3,3,(2500,2)),np.array([[.7,.7],[1.8,-.7],[-1.8,.6]]),np.empty((0,2))]:
        world = PointObstacles(PointCloud(points),point_radius=.035)
        for offset in [-.3,0.,.3]:
            footprint = Footprint(.8,.54,.01,offset)
            expected = [world.clearances([state],footprint,bounds)[0] for state in states]
            np.testing.assert_allclose(world.clearances(states,footprint,bounds),expected,atol=1e-12,rtol=0)

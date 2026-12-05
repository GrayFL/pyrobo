"""External planning and transport delay keep library safety contracts."""
import numpy as np
import pytest
from pyrobo import (Navigator, RobotObservation, ChassisState, PointCloud, Bounds2D,
                    DifferentialDrive, ChassisDynamics, Footprint, DynamicsConfig, Twist2D, VoronoiConfig)
from pyrobo.core.geometry import pose2d, path_poses
from pyrobo.models.dynamics.prediction import BatchPredictor
from pyrobo.planning import VoronoiPlanner
from pyrobo.geometry.collision import PointObstacles


def observation(x=0., timestamp=1.):
    return RobotObservation(ChassisState(pose2d(x, 0), timestamp=timestamp),
        PointCloud(np.empty((0, 2))), Bounds2D(-5,5,-5,5), .1)


def test_external_route_progress_and_no_hidden_global_solve():
    n=Navigator()
    o=observation()
    n.planner.plan=lambda *args: pytest.fail('external local loop invoked global planner')
    request=n.make_motion_request(o, goal=pose2d(3,0), allow_planning=False)
    assert request.policy=='stop'
    path=path_poses([[0,0],[1,0],[3,0]])
    n.install_path(path,o)
    request=n.make_motion_request(observation(.7,2),allow_planning=False)
    assert request.policy=='navigation' and n.progress.distance>.6
    n.install_path(path,observation(.8,3))
    assert n.progress.distance>.7
    assert n.planning_diagnostics['status']=='cached'


def test_delayed_previous_command_and_reaction_are_integrated_by_shared_predictor():
    model=DifferentialDrive()
    plant=ChassisDynamics(model)
    predictor=BatchPredictor(plant,Footprint())
    s=plant.pack(ChassisState(pose2d(0,0),Twist2D(.5,0)))
    native=model.encode_command(model.command(0,0))[None]
    plain=predictor.predict(s,native,.1,stop_only=True)
    predictor.command_context(.3,model.encode_command(model.command(.7,0)),.25)
    delayed=predictor.predict(s,native,.1,stop_only=True)
    early=predictor.predict(s,native,.1,stop_only=True,delayed=False)
    assert delayed.states[0,-1,0]>early.states[0,-1,0]>plain.states[0,-1,0]
    assert delayed.stopped.all() and early.stopped.all()
    with pytest.raises(ValueError): predictor.command_context(float('nan'),[0,0])


def test_roadmap_reuses_geometry_for_a_different_goal():
    world=PointObstacles(PointCloud(np.c_[np.zeros(81),np.linspace(-1,1,81)]))
    planner=VoronoiPlanner(VoronoiConfig(time_budget=2,clearance=0),Footprint(.5,.54,.03,-.15))
    bounds=Bounds2D(-4,4,-4,4)
    first=planner.plan(pose2d(-2,0),pose2d(2,0),world,bounds)
    second=planner.plan(pose2d(-2,0),pose2d(2,.3),world,bounds)
    assert first.success and second.success
    assert second.diagnostics['reused_roadmap'] and second.diagnostics['edge_checks']<first.diagnostics['edge_checks']
    assert world.path_free(second.path.position[:,:2],planner.footprint,bounds,start_yaw=0,goal_yaw=0)


def test_yaw_slowing_uses_separate_deceleration_bound():
    model=DifferentialDrive()
    plant=ChassisDynamics(model,DynamicsConfig(yaw_acceleration=.4,yaw_deceleration=1.2,yaw_jerk=200))
    state=ChassisState(pose2d(0,0),Twist2D(0,.6))
    slower=plant.step(state,model.command(0,0),.1).state.velocity.angular
    faster=plant.step(state,model.command(0,1.0),.1).state.velocity.angular
    assert .07<.6-slower<=.12+1e-9
    assert 0<faster-.6<=.04+1e-9


def test_goal_tolerance_does_not_force_an_obstructed_alignment():
    from pyrobo import NavigationConfig
    shape=Footprint(.6,.4,0.)
    n=Navigator(footprint=shape,point_radius=0.,settings=NavigationConfig(goal_tolerance=.1))
    cloud=PointCloud(np.array([[.24,.22]]))
    def obs(x,t):
        return RobotObservation(ChassisState(pose2d(x,0),timestamp=t),cloud,Bounds2D(-2,2,-2,2),.1)
    first=obs(0.,1.)
    n.install_path(path_poses([[0,0],[-.08,0]]),first,goal=pose2d(-.08,0,np.pi/2))
    request=n.make_motion_request(first,allow_planning=False)
    assert request.policy=='navigation' and not request.allow_alignment
    assert n.status=='navigating'
    second=obs(-.08,2.)
    request=n.make_motion_request(second,allow_planning=False)
    assert request.allow_alignment and n.status=='aligning'
    n.install_path(path_poses([]),obs(-.08,3.))
    assert n.progress is None and not len(n.path)


def test_velocity_reference_servo_does_not_reverse_after_a_zero_target():
    model=DifferentialDrive()
    plant=ChassisDynamics(model,DynamicsConfig(clamp_velocity_reference=True))
    state=ChassisState(pose2d(0,0),Twist2D(),acceleration=-.7,yaw_acceleration=-1.)
    stopped=plant.step(state,model.command(0,0),.1).state
    assert stopped.velocity==Twist2D()
    positive=plant.step(state,model.command(.3,.4),.1).state
    assert positive.velocity.linear>=0 and positive.velocity.angular>=0


def test_immutable_path_validation_cache_invalidates_on_new_obstacles():
    n=Navigator()
    cloud=PointCloud(np.empty((0,2)))
    def obs(t,cloud):
        return RobotObservation(ChassisState(pose2d(.2,0),timestamp=t),cloud,Bounds2D(-5,5,-5,5),.1)
    n.install_path(path_poses([[0,0],[2,0]]),obs(1.,cloud),goal=pose2d(2,0))
    world=n.index.get(cloud)
    world.path_free=lambda *args,**kw: pytest.fail('unchanged immutable route checked again')
    n.observe(obs(2.,cloud))
    assert len(n.path)
    n.observe(obs(3.,PointCloud(np.array([[1.,0.]]))))
    assert not len(n.path) and n.progress is None


def test_adapted_duplicate_candidates_predict_the_exact_issued_commands():
    from pyrobo import DWAConfig, DWAEngine
    from pyrobo.core import MotionRequest,MotionPolicy
    n=DWAEngine(DWAConfig(prediction_time=.3),command_adapter=lambda o,u:np.full_like(u,.1))
    o=observation()
    request=MotionRequest(MotionPolicy.TELEOP_STOP,o.timestamp,desired=Twist2D(.4,0))
    search=np.array([[.2,0],[.3,0],[.4,0]])
    batch=n.evaluate_candidates(o,request,search)
    np.testing.assert_array_equal(batch.native_commands,np.full((3,2),.1))
    np.testing.assert_array_equal(batch.prediction.states[0],batch.prediction.states[2])
    expected=n.predictor.predict(n.plant.pack(o.chassis),np.array([[.1,.1]]),o.dt)
    np.testing.assert_allclose(batch.prediction.states[0],expected.states[0])
    assert batch.feasible.all()

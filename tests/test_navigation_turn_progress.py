"""Slow deliberate alignment is progress; yaw noise cannot renew a stalled path."""
import numpy as np
import pytest
from pyrobo import Bounds2D, ChassisState, MotionPolicy, Navigator, PointCloud, RobotObservation, Twist2D
from pyrobo.core.geometry import path_poses, pose2d


@pytest.mark.parametrize('turning', [True,False])
def test_slow_rotation_preserves_route_only_when_heading_error_improves(turning):
    nav=Navigator(stall_timeout=4.)
    cloud=PointCloud(np.empty((0,2)),frame='map')
    bounds=Bounds2D(-5,5,-5,5)
    goal=pose2d(0,3,np.pi/2,frame='map')
    def observation(t,yaw):
        return RobotObservation(ChassisState(pose2d(0,0,yaw,frame='map'),Twist2D(0,.2 if turning else 0),timestamp=t),cloud,bounds,.1,t)
    o=observation(0.,0.)
    nav.install_path(path_poses([[0,0],[0,3]],'map'),o,goal=goal)
    for tick in range(1,7):
        yaw=tick*.2 if turning else .01*(-1)**tick
        result=nav.make_motion_request(observation(float(tick),yaw),goal=goal,allow_planning=False)
    assert (result.policy==MotionPolicy.NAVIGATION) is turning
    assert bool(len(nav.path.xy)) is turning

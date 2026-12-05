"""Rejected candidates may stop checking; executable candidates keep every proof."""
import numpy as np
import pytest

from pyrobo import Bounds2D, ChassisState, Footprint, PointCloud, PointObstacles, Twist2D, pose2d
from pyrobo.control.dwa import DWAEngine
from pyrobo.control.dwa.rollout import evaluate_safety


@pytest.mark.parametrize('latency', [0., .45])
@pytest.mark.parametrize('velocity', [0., .15, -.2])
def test_short_circuit_matches_full_brake_checks(latency, velocity):
    engine = DWAEngine(footprint=Footprint(.8,.54,.01,-.3))
    predictor = engine.predictor
    predictor.command_context(latency,previous=np.array([velocity,velocity]),reaction=.45)
    state = engine.plant.codec.pack(ChassisState(pose2d(0,0),Twist2D(velocity,0)))
    search = np.array([[v,w] for v in [-.3,-.1,0.,.1,.3] for w in [-.4,0.,.4]])
    native,_ = engine.command_space.to_native_batch(search)
    # Close side walls and a front barrier give both accepted and rejected rows.
    x = np.linspace(-3,3,100)
    cloud = PointCloud(np.vstack([np.column_stack((x,np.full(len(x),y))) for y in [-.42,.42]] +
        [np.column_stack((np.full(30,.6),np.linspace(-.4,.4,30)))]))
    world = PointObstacles(cloud,point_radius=.025)
    bounds = Bounds2D(-4,4,-2,2)
    fast,clear,masks = evaluate_safety(predictor,state,native,.25,world,bounds,diagnostics=True)
    full,exact,reference = evaluate_safety(predictor,state,native,.25,world,bounds,diagnostics=True,full_clearance=True)
    np.testing.assert_array_equal(fast.states,full.states)
    for key in reference:
        np.testing.assert_array_equal(masks[key],reference[key])
    for key in full.constraint_flags:
        np.testing.assert_array_equal(fast.constraint_flags[key],full.constraint_flags[key])
    viable = masks['collision_free']
    np.testing.assert_allclose(clear[viable],exact[viable],atol=1e-12,rtol=0)
    assert np.all(clear[~viable] <= 0)

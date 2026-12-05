"""Batching preserves the individual continuous rotation collision proof."""
import numpy as np
from pyrobo import Bounds2D, Footprint, PointCloud
from pyrobo.geometry.collision import PointObstacles
from pyrobo.geometry.sweep import swept_clearances


def test_batched_rotation_matches_individual_proof_with_offsets_and_contacts():
    rng=np.random.default_rng(531)
    world=PointObstacles(PointCloud(rng.uniform(-2,2,(180,2)),frame='map'),point_radius=.025)
    bounds=Bounds2D(-2.5,2.5,-2.5,2.5)
    centers=rng.uniform(-2.3,2.3,(240,2))
    first=rng.uniform(-np.pi,np.pi,240);last=first+rng.uniform(-2.5,2.5,240)
    for shape in (Footprint(.5,.54,.03,-.15),Footprint(.25,.18,0.,.09)):
        expected=[world.rotation_free(x,a,b,shape,bounds) for x,a,b in zip(centers,first,last)]
        np.testing.assert_array_equal(world.rotations_free(centers,first,last,shape,bounds),expected)


def test_sweep_batch_preserves_custom_rotation_predicate():
    class RejectTurns(PointObstacles):
        def rotation_free(self,*args):return False
    body=Footprint(.5,.54,.03,-.15);bounds=Bounds2D(-5,5,-5,5)
    world=RejectTurns(PointCloud([[.145,.28]],frame='map'),point_radius=.01)
    poses=np.array([[[0.,0.,-.02],[0.,0.,.02]]])
    sweep=np.array([[0.,body.radius*.04/2]])
    # The custom predicate must remain authoritative on ambiguous intervals.
    clear=world.clearances(poses,body,bounds)
    assert (clear>0).all() and min(clear[0])<sweep[0,1]
    assert swept_clearances(poses,sweep,world,body,bounds)[0]<=0


def test_zero_length_and_empty_rotation_batches():
    world=PointObstacles(PointCloud([[2.,2.]],frame='map'))
    shape=Footprint(.5,.54,.03,-.15);bounds=Bounds2D(-5,5,-5,5)
    assert world.rotations_free([],[],[],shape,bounds).size==0
    assert world.rotations_free([[0.,0.]],0.,0.,shape,bounds)[0]


def test_clearance_reduction_matches_brute_force_rectangle_distance():
    rng=np.random.default_rng(975)
    points=rng.uniform(-3,3,(300,2)); poses=rng.uniform(-3,3,(180,3))
    world=PointObstacles(PointCloud(points,frame='map'),point_radius=.035)
    shape=Footprint(.5,.54,.03,-.15);bounds=Bounds2D(-4,4,-4,4)
    actual=world.clearances(poses,shape,bounds)
    expected=[]
    for x,y,yaw in poses:
        c,s=np.cos(yaw),np.sin(yaw)
        center=np.array([x,y])+shape.offset_x*np.array([c,s])
        local=(points-center) @ np.array([[c,-s],[s,c]])
        delta=abs(local)-[shape.length/2,shape.width/2]
        distance=np.linalg.norm(np.maximum(delta,0),axis=1)+np.minimum(delta.max(axis=1),0)
        ex=abs(c)*shape.length/2+abs(s)*shape.width/2
        ey=abs(s)*shape.length/2+abs(c)*shape.width/2
        edge=min(center[0]+4-ex,4-center[0]-ex,center[1]+4-ey,4-center[1]-ey)
        expected.append(min(distance.min()-.035,edge)-shape.margin)
    np.testing.assert_allclose(np.minimum(actual,.25),np.minimum(expected,.25),atol=1e-12)


def test_batched_straight_sweeps_preserve_collision_and_lower_bound_clearance():
    body=Footprint(.5,.54,.03,-.15);bounds=Bounds2D(-5,5,-5,5)
    wall=np.column_stack((np.linspace(-2,2,101),np.full(101,.34)))
    world=PointObstacles(PointCloud(np.vstack((wall,[[.7,0.]])),frame='map'),point_radius=.025)
    distances=np.linspace(-.3,.3,41)
    poses=np.zeros((len(distances),2,3));poses[:,1,0]=distances
    sweep=np.column_stack((np.zeros(len(distances)),abs(distances)/2))
    result=swept_clearances(poses,sweep,world,body,bounds)
    exact=[]
    for distance in distances:
        shape=Footprint(body.length+abs(distance),body.width,body.margin,body.offset_x)
        exact.append(world.clearances([[distance/2,0.,0.]],shape,bounds)[0])
    np.testing.assert_array_equal(result>0,np.asarray(exact)>0)
    assert np.all(result<=np.asarray(exact)+1e-10)

import numpy as np
from pyrobo import Footprint, PointCloud, Bounds2D
from pyrobo.geometry.collision import PointObstacles


def original_path_check(world, xy, footprint, bounds, start, goal):
    xy = np.asarray(xy, float)
    xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1)>1e-10]]
    if len(xy)>2:
        directions = np.diff(xy,axis=0)
        directions /= np.linalg.norm(directions,axis=1)[:,None]
        corners = np.linalg.norm(np.diff(directions,axis=0),axis=1)>1e-9
        xy = xy[np.r_[True,corners,True]]
    headings = np.arctan2(*np.diff(xy,axis=0)[:,::-1].T)
    previous = start
    for i, heading in enumerate(headings):
        if not world.rotation_free(xy[i],previous,heading,footprint,bounds):return False
        if not world.rectangle_segment_free(xy[i],xy[i+1],footprint,bounds):return False
        previous=heading
    return world.rotation_free(xy[-1],previous,goal,footprint,bounds)


def test_batched_path_matches_individual_sweeps_with_offset_and_close_obstacles():
    rng=np.random.default_rng(711)
    bounds=Bounds2D(-6,6,-6,6)
    passed=blocked=0
    for _ in range(100):
        xy=np.cumsum(rng.uniform(-.3,.3,(12,2)),axis=0)
        shape=Footprint(.5,.54,.03,-.15)
        points=rng.uniform(-4,4,(80,2))
        world=PointObstacles(PointCloud(points,frame='map'))
        start,goal=rng.uniform(-np.pi,np.pi,2)
        expected=original_path_check(world,xy,shape,bounds,start,goal)
        assert world.path_free(xy,shape,bounds,start_yaw=start,goal_yaw=goal)==expected
        passed+=expected;blocked+=not expected
    assert passed and blocked


def test_short_edge_refines_the_longest_edge_envelope():
    world=PointObstacles(PointCloud([[.5,2.]],frame='map'),point_radius=.01)
    path=np.array([[0,0],[0,2],[0,2.1],[.1,2.1]])
    shape=Footprint(.3,.2,.01)
    bounds=Bounds2D(-4,4,-4,4)
    assert original_path_check(world,path,shape,bounds,0,0)
    assert world.path_free(path,shape,bounds,start_yaw=0,goal_yaw=0)


def test_custom_rotation_constraint_is_not_bypassed_by_batching():
    class NoRotation(PointObstacles):
        def rotation_free(self, xy, first, last, footprint, bounds):
            return abs(last-first)<1e-9
    world=NoRotation(PointCloud(np.empty((0,2)),frame='map'))
    assert not world.path_free([[0,0],[1,0],[1,1]],Footprint(),Bounds2D(-4,4,-4,4))

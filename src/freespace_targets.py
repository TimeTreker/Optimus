"""Build conservative offline free-space labels from measured LiDAR endpoints."""

import math

import numpy as np
from shapely import contains_xy, union_all
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

from bev_policy import X_RANGE, Y_RANGE
from export_road_context import physical_lane_segments
from export_town15_training_camera_viewer import RoadElevation
from freespace_head import FREE, OCCUPIED, OUTSIDE_ROAD, SIZE, UNKNOWN
from project_road_camera import mount_matrix, transform


ORIGIN = np.array([X_RANGE[0],Y_RANGE[0]])
STEP = np.array([X_RANGE[1]-X_RANGE[0],Y_RANGE[1]-Y_RANGE[0]]) / SIZE
GRID = ORIGIN + STEP * (np.stack(np.mgrid[:SIZE,:SIZE],axis=-1) + .5)


class FreespaceTargets:
    def __init__(self, context, coverage):
        regions, heights = [], []
        for _, lane, _, _ in physical_lane_segments(context, coverage):
            # Elevation checks use short spans to distinguish roads on different levels.
            for start in range(0,len(lane.left)-1,6):
                end = start + 7
                span = np.concatenate((lane.left[start:end],lane.right[start:end][::-1]))
                region = Polygon(span[:,:2]).buffer(0)
                if not region.is_empty:
                    point = region.centroid
                    heights.append((point.x,point.y,float(np.median(span[:,2]))))
                    regions.append(region)
        self.road = STRtree(regions)
        self.heights = np.asarray(heights)

    def lane_surface(self, pose, elevation):
        x,y,z = pose['xyz_m']
        c,s = math.cos(pose['yaw_rad']),math.sin(pose['yaw_rad'])
        rotation = np.array([[c,-s],[s,c]])
        grid_world = GRID @ rotation.T + [x,y]
        bounds = (*grid_world.min((0,1)),*grid_world.max((0,1)))
        indices = self.road.query(box(*bounds))
        if not len(indices):
            return np.zeros((SIZE,SIZE),dtype=bool)
        heights = self.heights[indices]
        close = np.abs(heights[:,2] - z - elevation((heights[:,:2]-[x,y]) @ rotation)) < 1.8
        nearby = indices[close]
        if not len(nearby):
            return np.zeros((SIZE,SIZE),dtype=bool)
        area = union_all(self.road.geometries[nearby])
        return contains_xy(area,grid_world[...,0],grid_world[...,1])

    def label(self, pose, cloud, lidar):
        heading = transform([0,0,0],pitch_deg=pose.get('pitch_deg',0.),roll_deg=pose.get('roll_deg',0.))
        elevation = RoadElevation(cloud,lidar,heading)
        road = self.lane_surface(pose,elevation)
        state = np.full((SIZE,SIZE),UNKNOWN,dtype=np.uint8)
        if elevation.fallback:
            return state,road,False
        matrix = heading @ mount_matrix(lidar)
        points = cloud[:,:3] @ matrix[:3,:3].T + matrix[:3,3]
        cells = np.floor((points[:,:2] - ORIGIN) / STEP).astype(int)
        keep = ((cells >= 0) & (cells < SIZE)).all(axis=1)
        points,cells = points[keep],cells[keep]
        if not len(points):
            return state,road,False
        heights = points[:,2] - elevation(points[:,:2])
        row,col = cells.T
        observed_surface = np.zeros_like(road)
        ground = np.abs(heights) <= .20
        observed_surface[row[ground],col[ground]] = True
        state[observed_surface & road] = FREE
        state[observed_surface & ~road] = OUTSIDE_ROAD
        raised = (heights >= .30) & (heights <= 2.9)
        blockers = np.bincount(row[raised]*SIZE + col[raised],minlength=SIZE**2).reshape(SIZE,SIZE) >= 2
        state[blockers] = OCCUPIED
        # A lone or ambiguous elevated return with surface support is still uncertain.
        uncertain = (heights > .20) & (heights <= 2.9)
        rr,cc = row[uncertain],col[uncertain]
        has_blocker = blockers[rr,cc]
        state[rr[~has_blocker],cc[~has_blocker]] = UNKNOWN
        return state,road,True

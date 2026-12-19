"""Export synchronized sensors, road priors and causal display transforms for joint replay."""
from pathlib import Path
import hashlib
import math
import json

from bev_policy import relative_pose
from export_metis_horizon_sd import anchor_fix, integrate

import numpy as np
from scipy.spatial import cKDTree

from metis_joint_data import CAMERAS, Clip, RIG, Sensors, splits
from project_road_camera import ground_plane, mount_matrix
from town15_fit_cache import atomic_json
from town15_scene_targets import outside_vehicle

WEB = Path('/joint/viewer')


def optics(camera):
    a = camera['attributes']
    w, h = (int(a['image_size_'+k]) for k in ('x', 'y'))
    f = w*.5/math.tan(math.radians(float(a['fov']))*.5)
    # CARLA axes x forward, y right, z up. Rows return u*depth, v*depth, depth.
    intrinsic = np.array([[w*.5, f, 0.], [h*.5, 0., -f], [1., 0., 0.]])
    return dict(w=w, h=h, matrix=(intrinsic@np.linalg.inv(mount_matrix(camera))[:3]).tolist())


def ground(points):
    # All four azimuths, no global pose, labels, prior or later frames.
    x, y, z = points.T
    near = points[(abs(x)<14) & (abs(y)<5) & (abs(z)<1.2)]
    plane = ground_plane(near, minimum=20)
    residual = z - (points[:, :2]@plane[:2] + plane[2])
    ok = ((x>=-10)&(x<=31)&(abs(y)<18)&(residual>-.45)&(residual<.27))
    order = np.flatnonzero(ok)[np.argsort(residual[ok])]
    _, first = np.unique(np.floor(points[order, :2]/.65), axis=0, return_index=True)
    keep = order[first]
    xy = np.stack(np.meshgrid(np.linspace(-8, 28, 65), np.linspace(-16, 16, 65),
                              indexing='ij'), -1).reshape(-1, 2)
    tree = cKDTree(points[keep, :2])
    dist, idx = tree.query(xy, k=6)
    weight = np.maximum(0., 1-dist/3.)**2
    elevation = xy@plane[:2] + plane[2] + (weight*residual[keep][idx]).sum(1)/(.45+weight.sum(1))
    return elevation, plane, int(len(keep))


def map_context(rows, first, end, path=Path('/horizon/viewer/full/sd-town15.json')):
    """Display original road polylines in the same body frame. Keep input cells separate."""
    source = json.loads(path.read_text())
    assert source['source'] == 'Town15-navigation.osm'
    assert source['sha'] == hashlib.sha256((Path('/maps')/source['source']).read_bytes()).hexdigest()
    roads = [(v['id'], v['link'], np.asarray(v['p'], dtype='f8')*.01) for v in source['ways']]
    lo = np.stack([p.min(0) for _, _, p in roads])
    hi = np.stack([p.max(0) for _, _, p in roads])
    pose = None
    for i, r in enumerate(rows[:end]):
        stamp, g = r['sim_time_s'], r['gnss']
        fix = anchor_fix([stamp, g['latitude'], g['longitude'], r['imu']['compass_rad']])
        old = rows[max(i-1, 0)]
        step = relative_pose(old, r)
        pose = integrate(pose, step, stamp-old['sim_time_s'], fix)
        if i < first:
            continue
        ways = []
        if pose is not None:
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rot = np.array([[c, -s], [s, c]])
            nearby = ((hi >= pose[:2]-64) & (lo <= pose[:2]+64)).all(1)
            for ix in np.flatnonzero(nearby):
                uid, link, points = roads[ix]
                q = (points-pose[:2])@rot
                if (q.max(0) >= [-32, -32]).all() and (q.min(0) <= [55, 32]).all():
                    ways.append(dict(id=uid, link=link, p=q.round(3).tolist()))
        previous = None if i == first else dict(frame=old['frame'], motion=step.tolist(),
                                                 dt=round(stamp-old['sim_time_s'], 4))
        yield dict(roads=ways, previous=previous, time=stamp, located=pose is not None,
                   sdPose=pose.tolist() if pose is not None else None)


def export():
    _, dev = splits()
    e = next(v for v in dev if v['tag'] == 'dev-308')
    clip = Clip(e, Sensors())
    rows = clip.rows[clip.size//2-16:clip.size//2+16]
    m = mount_matrix(RIG['lidar'])
    data = dict(views={k:optics(RIG[k]) for k in CAMERAS}, frames={}, clip=e['tag'])
    context = map_context(clip.rows, clip.size//2-16, clip.size//2+16)
    for r, meta in zip(rows, context, strict=True):
        tag = e['tag']+'-'+str(r['frame'])
        for name in CAMERAS:
            src = (clip.folder/r['files'][name]).read_bytes()
            assert hashlib.sha256(src).digest() == hashlib.sha256((WEB/(tag+'-'+name+'.jpg')).read_bytes()).digest()
        raw = outside_vehicle(np.load(clip.folder/r['files']['lidar'], allow_pickle=False))
        xyz = raw[:, :3]@m[:3, :3].T + m[:3, 3]
        heights, plane, count = ground(xyz)
        vectors = np.column_stack([xyz, raw[:, 3]])
        fixed = np.rint(vectors*[100.,100.,100.,1000.])
        assert abs(fixed).max() < 32768
        # 65x65 ground heights in mm, followed by ego xyz in cm, intensity in thousandths.
        blob = np.rint(heights*1000).astype('<i2').tobytes()+fixed.astype('<i2').tobytes()
        path = WEB/(tag+'-lidar.bin')
        tmp = path.with_suffix('.part')
        tmp.write_bytes(blob)
        tmp.replace(path)
        data['frames'][tag] = dict(frame=r['frame'], points=len(xyz), ground=count, plane=plane.tolist(), **meta)
    atomic_json(WEB/'projection-rig.json', data)
    print('checked', len(rows)*4, 'images,', sum(v['points'] for v in data['frames'].values()), 'returns')


if __name__ == '__main__':
    export()

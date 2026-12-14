"""Project recorded Town15 OpenDRIVE geometry into a calibrated front camera."""

import math

import carla
import numpy as np


NEAR_M = .5


def transform(position, *, yaw_deg=0, pitch_deg=0, roll_deg=0):
    location = carla.Location(*(float(value) for value in position))
    rotation = carla.Rotation(yaw=float(yaw_deg), pitch=float(pitch_deg), roll=float(roll_deg))
    return np.asarray(carla.Transform(location, rotation).get_matrix())


def mount_matrix(calibration):
    mount = calibration['mount']
    return transform(mount['xyz_m'], yaw_deg=mount['yaw_deg'], pitch_deg=mount['pitch_deg'],
                     roll_deg=mount.get('roll_deg', 0))


def ground_plane(points, minimum):
    """Fit z = ax + by + c, rejecting returns from obstacles and curbs."""
    if len(points) < minimum:
        raise ValueError('Too few nearby road points to estimate the recorded ground plane')
    design = np.column_stack((points[:, :2], np.ones(len(points))))
    height = points[:, 2]
    rng = np.random.default_rng(0)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(80):
        triangle = rng.choice(len(points), 3, replace=False)
        if abs(np.linalg.det(design[triangle])) < .1:
            continue
        plane = np.linalg.solve(design[triangle], height[triangle])
        on_plane = abs(design @ plane - height) < .045
        if on_plane.sum() > best.sum():
            best = on_plane
    if best.sum() < minimum or np.ptp(points[best, :2], axis=0).min() < 1:
        raise ValueError('Nearby road points do not span a usable ground plane')
    return np.linalg.lstsq(design[best], height[best], rcond=None)[0]


def fixes_and_odom(road, window):
    fixes = []
    for sample in window:
        fix = sample['gnss']
        point = road.geolocation_to_transform(carla.GeoLocation(fix['latitude'], fix['longitude'], fix['altitude']))
        fixes.append([point.x, point.y, point.z])
    odom = np.array([[sample['odom'][key] for key in ('x_m', 'y_m', 'yaw_rad')] for sample in window])
    return np.array(fixes), odom


def odom_alignment(road, rows, index):
    long_window = rows[max(0, index - 50):index + 51]
    gnss, odom = fixes_and_odom(road, long_window)
    world = gnss[:, :2] - np.mean(gnss[:, :2], axis=0)
    local = odom[:, :2] - np.mean(odom[:, :2], axis=0)
    if np.ptp(odom[:, :2], axis=0).max() < 2:
        raise ValueError('Insufficient recorded motion for coarse heading alignment')
    return math.atan2(float(np.sum(local[:, 0] * world[:, 1] - local[:, 1] * world[:, 0])),
                      float(np.sum(local * world)))


def recorded_planar_pose(road, rows, index):
    """Smooth absolute position using short-term recorded odometry."""
    row = rows[index]
    window = rows[max(0, index - 6):index + 7]
    fixes, odom = fixes_and_odom(road, window)
    if 'compass_rad' in row['imu']:
        yaw = row['imu']['compass_rad'] - math.pi / 2
        headings = np.unwrap([sample['imu']['compass_rad'] - row['imu']['compass_rad'] for sample in window]) + yaw
        odom_heading = np.median(headings - odom[:, 2])
    else:
        odom_heading = odom_alignment(road, rows, index)
        yaw = odom_heading + row['odom']['yaw_rad']
    c, s = math.cos(odom_heading), math.sin(odom_heading)
    displacement = (odom[:, :2] - [row['odom']['x_m'], row['odom']['y_m']]) @ [[c, s], [-s, c]]
    position = np.r_[np.median(fixes[:, :2] - displacement, axis=0), np.median(fixes[:, 2])]
    return position, yaw


def recorded_camera_pose(road, positions, rows, index, cloud, lidar):
    """Estimate ego pose without fitting any vector to pixels in the RGB image."""
    position, yaw = recorded_planar_pose(road, rows, index)
    xy, altitude = position[:2], position[2]
    c, s = math.cos(yaw), math.sin(yaw)
    world_to_heading = np.array([[c, -s], [s, c]])
    map_surface = np.column_stack(((positions[:, :2] - xy) @ world_to_heading, positions[:, 2] - altitude))
    lidar_mount = mount_matrix(lidar)
    lidar_surface = cloud[:, :3] @ lidar_mount[:3, :3].T + lidar_mount[:3, 3]
    # Use one approach to the intersection to avoid mixing grade changes on intersecting roads.
    def approach(points, start, width):
        x, y, z = points.T
        return points[(x >= start) & (x <= 11) & (abs(y) < width) & (abs(z) < 1.5)]

    map_x, map_y, map_z = ground_plane(approach(map_surface, -2, 4.5), minimum=12)
    scan_x, scan_y, scan_z = ground_plane(approach(lidar_surface, 2.5, 3), minimum=25)
    pitch = math.degrees(math.atan(map_x) - math.atan(scan_x))
    roll = math.degrees(math.atan(scan_y) - math.atan(map_y))
    yaw_deg = math.degrees(yaw)
    ego = transform([*xy, 0], pitch_deg=pitch, yaw_deg=yaw_deg, roll_deg=roll)
    foot = ego[:3, 2] * scan_z
    ego[2, 3] = altitude + map_z + np.dot([map_x, map_y], foot[:2] @ world_to_heading) - foot[2]
    return ego, {'source': 'GNSS, odometry, compass, and LiDAR road plane',
                 'xyz_m': np.round(ego[:3, 3], 3).tolist(),
                 'pitch_yaw_roll_deg': np.round([pitch, yaw_deg, roll], 3).tolist()}


def near_intersection(a, b):
    return a + (b - a) * ((NEAR_M - a[0]) / (b[0] - a[0]))


def clip_near(points, polygon):
    if polygon:
        ring = []
        for a, b in zip(np.roll(points, 1, axis=0), points):
            if (a[0] >= NEAR_M) != (b[0] >= NEAR_M):
                ring.append(near_intersection(a, b))
            if b[0] >= NEAR_M:
                ring.append(b)
        if len(ring) >= 3:
            yield np.asarray(ring)
        return

    front = points[:, 0] >= NEAR_M
    spans = np.flatnonzero(np.diff(np.r_[False, front, False])).reshape(-1, 2)
    for first, end in spans:
        trace = list(points[first:end])
        if first:
            trace.insert(0, near_intersection(points[first - 1], trace[0]))
        if end < len(points):
            trace.append(near_intersection(trace[-1], points[end]))
        if len(trace) >= 2:
            yield np.asarray(trace)


def camera_projection(ego, pose, calibration, features):
    attributes = calibration['attributes']
    width, height = (int(attributes[f'image_size_{axis}']) for axis in 'xy')
    size = np.array([width, height])
    focal = width / (2 * math.tan(math.radians(float(attributes['fov'])) / 2))
    world_to_camera = np.linalg.inv(ego @ mount_matrix(calibration))
    projected = []
    for world, properties in features:
        geometry = properties['geometry']
        points = world @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        traces = points[points[:, 0] >= NEAR_M, None, :] if geometry == 'Point' else clip_near(points, geometry == 'Polygon')
        for trace in traces:
            # CARLA forward/right/up becomes optical right/down/depth.
            pixels = trace[:, 1:] * [1, -1] * (focal / trace[:, :1]) + size / 2
            if np.all(pixels.max(0) >= 0) and np.all(pixels.min(0) <= size):
                projected.append({**properties, 'points_px': np.round(pixels, 2).tolist()})
    return {'image_size_px': size.tolist(), 'pose': pose, 'features': projected}

"""Offline image-space marking targets checked against simulated depth and RGB."""

import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import MultiPoint, Polygon

from audit_traffic_supervision import sample_trace
from project_road_camera import clip_near, mount_matrix, transform


KINDS = ('stop_line', 'crosswalk')


def draw_mask(shape, points, *, polygon=False, width=3):
    mask = Image.new('L', shape[::-1])
    draw = ImageDraw.Draw(mask)
    path = list(map(tuple, np.asarray(points).round().astype(int)))
    if polygon:
        draw.polygon(path, fill=1)
    else:
        draw.line(path, fill=1, width=width)
    return np.asarray(mask).astype(bool)


def projection(points, focal, centre):
    return points[:, 1:] * [1, -1] * (focal / points[:, :1]) + centre


def visible_depth(points, pixels, depth):
    cols, rows = pixels.T
    measured = depth[rows, cols]
    radial = np.linalg.norm(points, axis=-1)
    slack = .40 + .018 * radial
    # A sparse scan may flag an occluder but never certifies an unobserved ray.
    return (~np.isfinite(measured) | ((measured > .25) & (measured >= points[:, 0] - slack)
                                     & (measured <= radial + slack)))


def camera_lidar_depth(cloud, lidar, camera, shape):
    h, w = shape
    optics = camera['attributes']
    focal = w / (2 * math.tan(math.radians(float(optics['fov'])) / 2))
    lidar_to_camera = np.linalg.inv(mount_matrix(camera)) @ mount_matrix(lidar)
    points = cloud[:, :3] @ lidar_to_camera[:3, :3].T + lidar_to_camera[:3, 3]
    points = points[points[:, 0] > .5]
    xy = projection(points, focal, (w/2,h/2)).round().astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    depth = np.full(shape, np.inf, dtype=np.float32)
    ix, iy = xy[inside].T
    np.minimum.at(depth,(iy,ix),np.linalg.norm(points[inside],axis=-1))
    depth = ndimage.minimum_filter(depth, size=3)
    depth[np.isinf(depth)] = np.nan
    return depth


def road_image_rendered(rgb, depth):
    lower = rgb[3*len(rgb)//5:, rgb.shape[1]//4:3*rgb.shape[1]//4].mean(axis=-1)
    return (np.std(lower)>6.0 and np.mean(np.abs(np.diff(lower,axis=1))>3)>.035
            and (not np.isfinite(depth).all() or np.mean(depth[3*len(depth)//5:] < 55.) > .32))


def stop_line(points, pixels, paint, depth):
    if np.linalg.norm(pixels[-1] - pixels[0]) < 17:
        return None
    normal = pixels[-1] - pixels[0]
    normal = np.array([-normal[1], normal[0]]) / np.linalg.norm(normal)
    h, w = depth.shape
    score, best = .0, None
    for shift in range(-12, 13):
        moved = pixels + shift * normal
        xy = moved.round().astype(int)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        if inside.sum() < max(6, .55 * len(moved)):
            continue
        valid = visible_depth(points[inside], xy[inside], depth)
        ix, iy = xy[inside].T
        supported = paint[iy, ix] & valid
        confidence = supported.mean() - abs(shift) * .008
        if confidence > score and valid.mean() >= .65:
            score, best = confidence, moved[inside][supported]
    if score < .49 or np.linalg.norm(best[-1] - best[0]) < 14:
        return None
    return draw_mask(depth.shape, best[[0, -1]], width=4)


def crosswalk(outline, samples, unit_pixels, paint, depth):
    polygon = Polygon(outline)
    if not polygon.is_valid or polygon.area < 110.:
        return None
    h, w = depth.shape
    xy = unit_pixels.round().astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    if inside.sum() < max(8, .75 * len(xy)):
        return None
    allowed = ndimage.binary_dilation(draw_mask(depth.shape, outline, polygon=True), iterations=5)
    near = samples[:, 0].min() - .8
    far = np.linalg.norm(samples, axis=-1).max() + .8
    painted = allowed & paint
    supported = painted & (~np.isfinite(depth) | ((depth >= near) & (depth <= far)))
    if supported.sum() < .72 * painted.sum():
        return None
    groups, _ = ndimage.label(supported)
    areas = np.bincount(groups.astype(int).ravel())
    kept = np.flatnonzero(areas[1:] >= max(5, int(.008 * polygon.area)))+1
    if len(kept) < 2:
        return None
    pixels = np.column_stack(np.nonzero(np.isin(groups, kept)))[:, ::-1]
    hull = MultiPoint(pixels).convex_hull
    if (hull.geom_type != 'Polygon' or hull.area < .40 * polygon.area
            or hull.intersection(polygon).area < .55 * hull.area):
        return None
    return draw_mask(depth.shape, np.asarray(hull.exterior.coords), width=4)


def image_marking_targets(row, calibration, rgb, depth, objects):
    """Return marking strokes and an ignore mask for unsupported authored regions."""
    h, w = depth.shape
    roll, pitch, yaw = row['ego_rpy_deg']
    origin = np.asarray(row['ego_xyz_m'])
    ego = transform(origin, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
    world_to_camera = np.linalg.inv(ego @ mount_matrix(calibration))
    focal = w / (2 * math.tan(math.radians(float(calibration['attributes']['fov'])) / 2))
    centre = (w / 2, h / 2)
    grey = np.asarray(rgb, dtype=np.float32).mean(axis=-1)
    contrast = grey - ndimage.uniform_filter(grey, size=17)
    paint = (grey > 66) & (contrast > 8) & (np.ptp(rgb, axis=-1) < 54)
    stop_paint = ndimage.maximum_filter(paint, size=3)
    positive = np.zeros((len(KINDS), h, w), dtype=bool)
    ignore = np.zeros_like(positive)
    accepted, rejected = [], []
    for item in objects:
        world, kind = item['world'], item['kind']
        if np.linalg.norm(world - origin, axis=-1).min() > 32.:
            continue
        polygon = kind == 'crosswalk'
        category = KINDS.index(kind)
        draw_points = world @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        for trace in clip_near(draw_points, polygon):
            outline = projection(trace, focal, centre)
            if (np.any(outline.max(0) < 0) or np.any(outline.min(0) >= (w, h))
                    or trace[:, 0].min() > 32.):
                continue
            points = sample_trace(trace, polygon)
            pixel_points = projection(points, focal, centre)
            if polygon:
                marked = crosswalk(outline, points, pixel_points, paint, depth)
            else:
                count = min(480, max(20, int(np.ceil(np.linalg.norm(outline[-1] - outline[0])))))
                points = np.linspace(trace[0],trace[-1],count)
                marked = stop_line(points, projection(points,focal,centre), stop_paint, depth)
            if marked is None:
                region = draw_mask(depth.shape, outline, polygon=polygon, width=24)
                ignore[category] |= ndimage.binary_dilation(region, iterations=6)
                rejected.append(item['id'])
            else:
                positive[category] |= marked
                accepted.append(item['id'])
    return positive, ~(ignore & ~positive), accepted, rejected

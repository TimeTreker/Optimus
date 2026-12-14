"""Reconstruct observed ground connectivity in an ego-aligned LiDAR window."""

import numpy as np


CELL_M = 0.5
SLICE_ROWS = 4
MIN_WIDTH_CELLS = 4


def ground_residuals(xyz, heights, x_range, y_range):
    rows, columns = heights.shape
    grid_x = x_range[0] + (np.arange(rows) + 0.5) * CELL_M
    grid_y = y_range[0] + (np.arange(columns) + 0.5) * CELL_M
    row, col = np.where((grid_x[:, None] >= 3.5) & (grid_x[:, None] <= 15) &
                        (abs(grid_y[None, :]) <= 2.5) & (abs(heights) < 1.4))
    if len(row) < 12 or np.ptp(grid_x[row]) < 3 or np.ptp(grid_y[col]) < 1.5:
        return None
    surface = np.column_stack((grid_x[row], grid_y[col], np.ones(len(row))))
    z = heights[row, col]
    plane = np.linalg.lstsq(surface, z, rcond=None)[0]
    error = z - surface @ plane
    inliers = abs(error - np.median(error)) < 0.3
    if inliers.sum() < 10 or np.ptp(grid_x[row[inliers]]) < 3 or np.ptp(grid_y[col[inliers]]) < 1.5:
        return None
    slope_x, slope_y, origin_z = np.linalg.lstsq(surface[inliers], z[inliers], rcond=None)[0]
    if np.hypot(slope_x, slope_y) > 0.22:
        return None
    return xyz[:, 2] - (xyz[:, 0] * slope_x + xyz[:, 1] * slope_y + origin_z)


def corridor_graph(ground, blocked, x_range, y_range):
    nodes, edges = [], []
    previous = []
    for row in range(0, ground.shape[0], SLICE_ROWS):
        observed = ground[row:row + SLICE_ROWS].sum(0)
        barrier = blocked[row:row + SLICE_ROWS].any(0)
        available = (observed >= 2) & ~barrier
        # Bridge a single sparsely sampled column only when it contains a ground return.
        gap = (~available[1:-1] & (observed[1:-1] == 1) & ~barrier[1:-1] & available[:-2] & available[2:])
        available[1:-1] |= gap
        bounds = np.flatnonzero(np.diff(np.r_[False, available, False]))
        current = []
        for left, right in bounds.reshape(-1, 2):
            if right - left < MIN_WIDTH_CELLS:
                continue
            index = len(nodes)
            nodes.append([x_range[0] + (row + SLICE_ROWS / 2) * CELL_M,
                          y_range[0] + (left + right) * CELL_M / 2,
                          (int(right) - int(left)) * CELL_M])
            current.append((index, left, right))
            for earlier, old_left, old_right in previous:
                if min(right, old_right) - max(left, old_left) >= MIN_WIDTH_CELLS:
                    edges.append([earlier, index])
        previous = current
    return nodes, edges


def reconstruct(cloud, mount, x_range, y_range):
    rows = round((x_range[1] - x_range[0]) / CELL_M)
    columns = round((y_range[1] - y_range[0]) / CELL_M)
    xyz = cloud[:, :3] + np.asarray(mount, dtype=np.float32)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    ix = np.floor((xyz[:, 0] - x_range[0]) / CELL_M).astype(int)
    iy = np.floor((xyz[:, 1] - y_range[0]) / CELL_M).astype(int)
    inside = (ix >= 0) & (ix < rows) & (iy >= 0) & (iy < columns)
    indices = ix[inside] * columns + iy[inside]
    xyz = xyz[inside]
    highest = np.full(rows * columns, -np.inf, dtype=np.float32)
    lowest = np.full(rows * columns, np.inf, dtype=np.float32)
    np.maximum.at(highest, indices, xyz[:, 2])
    np.minimum.at(lowest, indices, xyz[:, 2])
    seen = np.flatnonzero(np.isfinite(highest))
    heights_cm = np.rint(highest[seen] * 100).astype(int)

    residuals = ground_residuals(xyz, lowest.reshape(rows, columns), x_range, y_range)
    ground = np.zeros(rows * columns, dtype=bool)
    blocked = ground.copy()
    if residuals is not None:
        ground[indices[abs(residuals) <= 0.25]] = True
        blocked[indices[(residuals >= 0.35) & (residuals <= 2.8)]] = True
    ground &= ~blocked
    nodes, edges = corridor_graph(ground.reshape(rows, columns), blocked.reshape(rows, columns), x_range, y_range)
    return {'cell_m': CELL_M, 'rows': rows, 'columns': columns,
            'height_cells_cm': np.column_stack((seen, heights_cm)).tolist(),
            'ground_cells': np.flatnonzero(ground).tolist(), 'blocked_cells': np.flatnonzero(blocked).tolist(),
            'ground_estimated': residuals is not None, 'nodes_xyw_m': nodes, 'edges': edges}

"""Causal confirmation of predicted stop lines using local odometry."""

from collections import deque

import numpy as np


TIME_EPSILON_S = 1e-6


class StopLineFilter:
    def __init__(self, *, history_s, min_observations, match_distance_m, min_length_m):
        if not (history_s > 0 and min_observations >= 1 and match_distance_m > 0 and min_length_m >= 0):
            raise ValueError('Invalid stop-line confirmation settings')
        self.history_s = history_s
        self.min_observations = min_observations
        self.match_distance_m = match_distance_m
        self.min_length_m = min_length_m
        self.history = deque()

    def update(self, timestamp, odom, features):
        """Keep model coordinates and order, removing only unsupported stop lines."""
        if self.history and timestamp <= self.history[-1][0]:
            raise ValueError('Stop-line history requires increasing timestamps')
        while self.history and timestamp - self.history[0][0] > self.history_s + TIME_EPSILON_S:
            self.history.popleft()
        indices = [i for i, feature in enumerate(features) if feature['kind'] == 'stop_line']
        points = np.asarray([features[i]['points'] for i in indices], dtype=float).reshape(-1, 2, 2)
        c, s = np.cos(odom['yaw_rad']), np.sin(odom['yaw_rad'])
        aligned = points @ [[c, s], [-s, c]] + [odom['x_m'], odom['y_m']]
        support = np.zeros(len(points), dtype=int)
        for _, prior in self.history:
            forward = np.linalg.norm(aligned[:, None] - prior[None], axis=-1).mean(-1)
            reverse = np.linalg.norm(aligned[:, None] - prior[None, :, ::-1], axis=-1).mean(-1)
            support += ((forward <= self.match_distance_m) | (reverse <= self.match_distance_m)).any(axis=1)
        self.history.append((timestamp, aligned))
        long_enough = np.linalg.norm(points[:, 1] - points[:, 0], axis=1) >= self.min_length_m
        rejected = {i for i, keep in zip(indices, long_enough & (support >= self.min_observations)) if not keep}
        return [feature for i, feature in enumerate(features) if i not in rejected]

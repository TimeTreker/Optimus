"""Road-level route cues from ordered GNSS anchors. No simulator dependency."""

from bisect import bisect_right
import math


def offset_xy(lat_a, lon_a, lat_b, lon_b):
    radius = 6_371_000.0
    east = math.radians(lon_b - lon_a) * math.cos(math.radians((lat_a + lat_b) / 2))
    north = math.radians(lat_b - lat_a)
    return radius * east, radius * north


def distance_xy(lat_a, lon_a, lat_b, lon_b):
    return math.hypot(*offset_xy(lat_a, lon_a, lat_b, lon_b))


class SDRouteProgress:
    def __init__(self, route):
        self.origin = route['points'][0]
        self.points = [offset_xy(*self.origin, *point) for point in route['points']]
        self.distances = [0.]
        for (ax, ay), (bx, by) in zip(self.points, self.points[1:]):
            self.distances.append(self.distances[-1] + math.hypot(bx - ax, by - ay))
        if self.distances[-1] == 0:
            raise ValueError('An SD route requires a nonzero path')
        self.anchor_distances = [self.distances[index] for index in route['anchor_indices']]
        self.turns = [(self.distances[start], self.distances[end], command)
                      for start, end, command in route['turns']]
        self.distance = 0.

    def point_at(self, distance):
        if distance >= self.distances[-1]:
            return self.points[-1]
        index = bisect_right(self.distances, distance) - 1
        start, end = self.distances[index:index + 2]
        fraction = (distance - start) / (end - start)
        a, b = self.points[index:index + 2]
        return a[0] + fraction * (b[0] - a[0]), a[1] + fraction * (b[1] - a[1])

    def observe(self, latitude, longitude):
        east, north = offset_xy(*self.origin, latitude, longitude)
        # Keep matching near the previous position where a winding route passes close to itself.
        begin = max(0., self.distance - 3.)
        end = min(self.distance + 22., self.distances[-1])
        best = (12., self.distance)
        first = bisect_right(self.distances, begin) - 1
        last = min(len(self.points) - 2, bisect_right(self.distances, end) - 1)
        for index in range(first, last + 1):
            span = self.distances[index + 1] - self.distances[index]
            if span < 1e-6:
                continue
            ax, ay = self.points[index]
            bx, by = self.points[index + 1]
            along = ((east - ax) * (bx - ax) + (north - ay) * (by - ay)) / span
            progress = min(end, max(begin, self.distances[index] + min(span, max(0., along))))
            px, py = self.point_at(progress)
            error = math.hypot(east - px, north - py)
            best = min(best, (error, progress))
        self.distance = max(self.distance, best[1])
        early = max(0., min(self.distance, self.distances[-1] - 2.))
        ax, ay = self.point_at(early)
        bx, by = self.point_at(self.distance + 8.)
        command = next((command for start, stop, command in self.turns
                        if start - 22. <= self.distance <= stop), 'follow')
        return command, math.atan2(bx - ax, by - ay)


class SparseNavigator:
    def __init__(self, anchors, sd_route=None):
        if len(anchors) < 2:
            raise ValueError('A route requires at least a departure and a destination anchor')
        self.anchors = anchors
        self.index = 1
        self.sd = SDRouteProgress(sd_route) if sd_route is not None else None

    def update(self, latitude, longitude):
        if self.sd is not None:
            maneuver, bearing = self.sd.observe(latitude, longitude)
        anchor = self.anchors[self.index]
        distance = distance_xy(latitude, longitude, anchor['latitude'], anchor['longitude'])
        threshold = 8 if anchor['name'] == 'junction_exit' else 10
        reached = (distance < threshold if self.sd is None else
                   self.sd.distance >= self.sd.anchor_distances[self.index] - threshold)
        if self.index < len(self.anchors) - 1 and reached:
            self.index += 1
            anchor = self.anchors[self.index]
            distance = distance_xy(latitude, longitude, anchor['latitude'], anchor['longitude'])
        command = 'follow' if anchor['command'] == 'stop' and distance > 15 else anchor['command']
        cue = {'target_anchor': self.index, 'maneuver': command, 'target_distance_m': distance}
        if self.sd is not None:
            cue.update(maneuver='stop' if command == 'stop' else maneuver,
                       sd_bearing_rad=bearing, sd_progress_m=self.sd.distance)
        return cue

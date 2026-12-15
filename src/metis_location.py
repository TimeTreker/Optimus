"""Split-phase localization: predict a crop, then accept an independent fix for a later frame."""
from dataclasses import replace
import numpy as np

from geometric_location import rotation
from location_service import LocationService, translated
from sd_local_map import metric


class MapLocation:
    """One ordered vehicle stream. Missing GNSS disables SD, never the local sensor path."""
    def __init__(self, navigation, version):
        self.navigation = navigation
        self.version = version
        self.matcher = LocationService(navigation)
        self.reset()

    def reset(self):
        self.last = self.correction = self.submitted = None
        self.matcher.reset()

    def predict(self, frame, pose, quality=1.):
        prior = self.last
        if prior and frame.stream == prior[0].stream:
            if frame.seq <= prior[0].seq or frame.stamp <= prior[0].stamp:
                raise ValueError('out-of-order crop')
            dt, dx, dy, yaw = frame.step
            if (not np.isfinite(frame.step).all() or not 0 < dt <= .35 or abs(yaw) > .6
                    or np.hypot(dx, dy) > 4 or abs(frame.stamp-prior[0].stamp-dt) > .02):
                self.reset()
        else:
            self.reset()
        if (pose is None or not np.isfinite(pose).all() or not 0 < quality <= 1.
                or not self.version or self.navigation is None):
            self.reset()
            self.last = (frame, None)
            return replace(frame, version=None, quality=0.), []
        lat, lon, compass = pose
        offset = np.zeros(2)
        if self.last and self.last[1] is not None:
            last_lat, last_lon, last_heading = self.last[1]
            expected = metric(last_lat, last_lon) + rotation(last_heading) @ np.asarray(frame.step[1:3])
            residual = expected - metric(lat, lon)
            if np.linalg.norm(residual) <= 4.:
                offset = .2 * residual
            else:
                self.reset()
        if self.correction is not None:
            seq, stamp, correction = self.correction
            if seq < frame.seq and 0 < frame.stamp - stamp <= 1.:
                offset += correction
        self.last = frame, pose
        predicted = (*translated(lat, lon, offset), compass)
        return replace(frame, version=self.version, quality=quality), self.navigation.local(*predicted)

    def correct(self, snapshot):
        """May run after publication. Results never alter a published crop or map."""
        f = snapshot.frame
        if not self.last or f.version != self.version or self.last[1] is None:
            return None
        current, pose = self.last
        if (current.stream, current.seq, current.stamp) != (f.stream, f.seq, f.stamp) or self.submitted == f.seq:
            return None
        self.submitted = f.seq
        report = self.matcher.observe(f.stream, f.seq, f.stamp, *pose, f.step, snapshot.sensor_view)
        if report['decision'] in ('move', 'hold'):
            east, north = report['correction_east_north_m']
            self.correction = (f.seq, f.stamp, np.array([east, -north]))
        else:
            self.correction = None
        return report

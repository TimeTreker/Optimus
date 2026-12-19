"""Opt-in, single-stream BEV + road-level SD localization. No model or label dependency.

Coordinates are east/south in the Town15 metric plane, and forward/right on the
vehicle. Compass is clockwise from north. Only direct (pre-prior) head data is
accepted. A fix is an estimate for the observation time, never a new BEV input
for the same frame.
"""
import argparse
import json
import math
from http.server import HTTPServer
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from location_service import Handler, translated
from sd_local_map import metric


GRID = np.stack(np.mgrid[-4:5, -4:5], -1).reshape(-1, 2)
RAD = np.pi/180


def rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-6)


def wrap(a):
    return (a+np.pi) % (2*np.pi)-np.pi


def from_joint(decode_graph, output, batch, frame, stamp):
    """Use net.scene.traffic.graph.decode without ever reading output['fused']."""
    graph = decode_graph(output['direct']['traffic']['lanes'], batch)
    return direct_packet(graph, frame, stamp)


def direct_packet(graph, frame, stamp):
    """Adapt graph.decode(out['direct']['traffic']['lanes'], i) at the sensor boundary."""
    if graph.get('coordinate_frame') != 'ego' or graph.get('units') != 'm':
        raise ValueError('expected ego geometry in metres')
    lanes = graph['lanes']
    if any(l.get('source', 'sensor') not in ('sensor', 'direct') or l.get('age', 0) for l in lanes):
        raise ValueError('not a fresh head output')
    idx = {l['id']: i for i, l in enumerate(lanes)}
    if len(idx) != len(lanes):
        raise ValueError('duplicate lane ID')
    return dict(source='direct', frame=frame, time=stamp, units='m',
                centers=[np.asarray(l['center']).tolist() for l in lanes],
                links=[[idx[e['from']], idx[e['to']]] for e in graph['successors']])


def decode(bev, frame, stamp):
    if bev is None:
        return np.empty((0, 12, 2)), np.empty((0, 2), int)
    if (set(bev) != {'source','units','frame','time','centers','links'} or
            bev['source'] != 'direct' or bev['units'] != 'm' or
            bev['frame'] != frame or not np.isfinite(bev['time']) or abs(bev['time']-stamp) > 1.e-4):
        raise ValueError('need contemporaneous, sensor-only BEV in metres')
    p, edges = bev['centers'], bev['links']
    if not isinstance(p, list) or len(p) > 256 or not isinstance(edges, list) or len(edges) > 4096:
        raise ValueError('invalid head size')
    p = np.asarray(p, float) if p else np.empty((0, 12, 2))
    if p.shape != (len(p), 12, 2) or not np.isfinite(p).all() or (np.abs(p) > 150).any():
        raise ValueError('invalid geometry')
    e = np.asarray(edges) if edges else np.empty((0, 2), int)
    if (e.shape != (len(e), 2) or e.dtype.kind not in 'iu' or (e < 0).any() or
            (e >= len(p)).any() or (e[:,0] == e[:,1]).any()):
        raise ValueError('invalid directed links')
    return p, np.unique(e, axis=0) if len(e) else e


def signatures(p, edges):
    """Directed samples plus independent ordered junction signatures.

    A connection is identified by its location AND ordered incoming and outgoing
    bearings. Reversing an edge changes both the point and the two bearings.
    """
    length = np.linalg.norm(np.diff(p, axis=1), axis=-1).sum(1)
    valid = length >= 2.5
    points = p[valid, 1:11:2]
    tangent = unit(p[valid, 2::2]-p[valid, :-2:2])
    samples = np.concatenate((points, 4*tangent), -1).reshape(-1, 4)
    weights = np.repeat(np.clip(length[valid]/13, .2, 1.), 5)
    a, b = edges.T
    ends = p[a, -1]
    starts = p[b, 0]
    gap = np.linalg.norm(ends-starts, axis=1)
    incoming = unit(ends-p[a, -4])
    outgoing = unit(p[b, 3]-starts)
    good = valid[a] & valid[b] & (gap < 2.0) & ((incoming*outgoing).sum(1) > .5)
    a, b = a[good], b[good]
    # Sample about 7 metres into each side, even for a short branch.
    i = np.clip(np.rint(77/np.maximum(length, .1)), 1, 11).astype(int)
    u = unit(p[a, -1]-p[a, 11-i[a]])
    v = unit(p[b, i[b]]-p[b, 0])
    joins = np.column_stack(((p[a, -1]+p[b, 0])*.5, 4*u, 4*v))
    if len(joins):
        # One vote for overlapping endpoint hypotheses with the same bearings.
        _, idx = np.unique(np.rint(joins/[2,2,1.5,1.5,1.5,1.5]), axis=0, return_index=True)
        joins = joins[idx]
    return samples, weights, joins


class RoadIndex:
    """Only center paths, counts and directed road links. No HD lane trajectories."""
    def __init__(self, data):
        if data['schema'] != 'Optimus.SD.roads/1' or not data['crs'].startswith('metres east,south'):
            raise ValueError('incompatible SD map')
        self.version = data['source']
        rows, endpoints, joins = [], {}, []
        for group in data['groups']:
            path = np.asarray(group['p'], float)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            if arc[-1] < .1:
                continue
            def along(s):
                return np.column_stack([np.interp(s, arc, d) for d in path.T])
            s = np.linspace(0, arc[-1], math.ceil(arc[-1]/.8)+1)
            u = unit(along(s+1.5)-along(s-1.5))
            normal = np.column_stack((-u[:,1], u[:,0]))
            # Marginalize unknown lane choice with nominal spacing hypotheses.
            # Never pull every measured lane to a multi-lane road's center.
            width = group['count']
            variants = []
            for offset in 3.5*(np.arange(width)-(width-1)*.5):
                q = along(s)+offset*normal
                rows.append(np.column_stack((q, 4*u)))
                j = min(len(q)-1, 9)
                variants.append((q[0], q[-1], unit(q[j]-q[0]), unit(q[-1]-q[-1-j])))
            endpoints[group['id']] = variants
        for a, b in data['links']:
            for _, end, _, u in endpoints.get(a, ()):
                for start, _, v, _ in endpoints.get(b, ()):
                    if np.linalg.norm(end-start) < 2.1:
                        joins.append(np.r_[.5*(end+start), 4*u, 4*v])
        self.lanes = cKDTree(np.vstack(rows))
        self.edges = cKDTree(np.array(joins).reshape(-1, 6)) if joins else None

    @classmethod
    def read(cls, path):
        return cls(json.loads(Path(path).read_bytes()))

    @staticmethod
    def score(tree, observed, weights, sigma, offsets):
        queries = np.broadcast_to(observed, (len(offsets), *observed.shape)).copy()
        queries[:, :, :2] += offsets[:, None]
        dist, _ = tree.query(queries, distance_upper_bound=4*sigma)
        return np.exp(-.5*(dist/sigma)**2) @ weights / weights.sum()


def posterior(logp, offsets):
    prob = np.exp(logp-logp.max())
    prob /= prob.sum()
    delta = prob @ offsets
    variance = prob @ np.square(offsets-delta)
    return delta, np.sqrt(variance)


class LinkMemory:
    """Short-lived submap of sensor endpoints in odom. No SD or posterior pose."""
    def __init__(self):
        self.frames = []

    def update(self, obs, t, local):
        self.frames = [(stamp, v) for stamp, v in self.frames if 0 < t-stamp <= .55]
        if not len(obs):
            return obs, 0
        r = rot(local[2])
        anchored = (obs.reshape(-1,2) @ r.T).reshape(-1,6)
        anchored[:, :2] += local[:2]
        support = np.ones(len(obs), dtype=int)
        avg = anchored.copy()
        for stamp, past in self.frames:
            # One nearest ordered transition per distinct past time.
            dist, hit = cKDTree(past).query(anchored)
            ok = (dist < 1.7) & (np.linalg.norm(anchored[:,:2]-past[hit,:2], axis=1) < 1.15)
            support[ok] += 1
            avg[ok] += past[hit[ok]]
        self.frames.append((t, anchored))
        keep = support >= 3
        if not keep.any():
            return obs[:0], 0
        stable = avg[keep]/support[keep,None]
        stable[:, :2] -= local[:2]
        stable = (stable.reshape(-1,2) @ r).reshape(-1,6)
        stable[:, 2:4] = 4*unit(stable[:, 2:4])
        stable[:, 4:] = 4*unit(stable[:, 4:])
        _, take = np.unique(np.rint(stable/[2,2,1.5,1.5,1.5,1.5]), axis=0, return_index=True)
        return stable[take], int(support[keep].max())


class TopologyLocation:
    """Independent vehicle filter. Estimate local motion and map alignment separately."""
    def __init__(self, navigation=None, mode='topology', *, experimental_v1=False, adaptive=True):
        self.v1 = experimental_v1
        self.adaptive = adaptive and not experimental_v1
        if mode not in ('motion','geometry','topology'):
            raise ValueError('unknown fusion mode')
        self.navigation, self.mode = navigation, mode
        self.reset()

    def reset(self):
        self.last = None
        self.local = np.zeros(3)
        self.samples = 0
        self.landmarks = LinkMemory()
        self.disagreements = []
        self.expanded_until = -math.inf
        self.link_offset = np.zeros(2)
        self.last_match = self.hist = self.links = None
        self.last_links = None
        self.yaw_adj = 0.
        self.offset = np.zeros(2)

    def observe(self, mission_id, frame, sim_time_s, latitude, longitude, compass_rad, step,
                bev=None, gnss_accuracy_m=.85, compass_std_deg=0., sd_available=True):
        if (not isinstance(mission_id, str) or not 1 <= len(mission_id) <= 80 or
                type(frame) is not int or frame < 0 or len(step) != 4 or
                not np.isfinite([sim_time_s,latitude,longitude,compass_rad,*step,gnss_accuracy_m,compass_std_deg]).all()
                or abs(latitude)>90 or abs(longitude)>180 or type(sd_available) is not bool or
                not .01 <= gnss_accuracy_m <= 100 or not 0 <= compass_std_deg <= 20):
            raise ValueError('invalid localization packet')
        points, edges = decode(bev, frame, sim_time_s)
        t = float(sim_time_s)
        dt, dx, dy, da = step
        if not 0 < dt <= 10:
            raise ValueError('invalid dt')
        if self.last and self.last[0] == mission_id:
            if frame <= self.last[1] or t <= self.last[2]:
                raise ValueError('non-monotonic packet')
            if abs(t-self.last[2]-dt) > .02 or not 0 < dt <= .35 or abs(da) > .6 or math.hypot(dx,dy)>6:
                self.reset()
        else:
            self.reset()
        yaw = wrap(compass_rad-np.pi/2)
        gps = metric(latitude, longitude)
        if self.last is None:
            forecast = gps
            self.position = gps
        else:
            body = np.array([dx,dy])
            self.local[:2] += rot(self.local[2]) @ body
            self.local[2] = wrap(self.local[2]+da)
            current = self.position + rot(self.last[3]) @ body
            # This prior contains no information from the current head.
            forecast = current+self.offset
            innovation = gps-current
            gain = max(1/(self.samples+1), min(.30, .055+.055*abs(dx)+.8*abs(da)))
            radius = max(2.5, 2.5*gnss_accuracy_m)
            self.position = current + gain*innovation*min(1., radius/max(1.e-6,np.linalg.norm(innovation)))
        self.samples += 1
        geometry = full = np.zeros(2)
        search_accuracy = gnss_accuracy_m
        map_yaw = 0.
        accepted = False
        matched = used = support = 0
        spread = np.full(2, gnss_accuracy_m)
        if self.navigation is not None and sd_available and self.mode != 'motion' and len(points):
            geo, weights, joins = signatures(points, edges)
            if not self.v1 and self.mode == 'topology':
                joins, support = self.landmarks.update(joins, t, self.local)
            if len(geo):
                if self.adaptive and gnss_accuracy_m < 2.:
                    if self.consistent_bias(geo, weights, t, yaw, compass_std_deg):
                        search_accuracy = 3.2
                geometry, full, map_yaw, spread, used, matched, accepted = self.match(
                    geo, weights, joins, t, yaw, search_accuracy, compass_std_deg)
        if not sd_available:
            self.disagreements = []
            self.expanded_until = -math.inf
            self.last_match = self.hist = self.links = self.last_links = None
            self.yaw_adj = 0.
        if not accepted:
            self.link_offset = np.zeros(2)
        self.last = (mission_id, frame, t, yaw)
        self.offset = full if self.mode == 'topology' else geometry
        estimate = self.position + self.offset
        local = self.local.copy()
        y = wrap(yaw+map_yaw)
        map_yaw_offset = wrap(y-local[2])
        origin = estimate-rot(map_yaw_offset) @ local[:2]
        delta = estimate-gps
        lat, lon = translated(latitude, longitude, delta)
        decision = 'topology' if accepted else 'geometry' if used else 'motion'
        fix = dict(mission_id=mission_id, frame=frame, sim_time_s=t,
                   latitude=lat, longitude=lon, position_source='bev_'+decision)
        return dict(navigation_fix=fix, correction_east_north_m=[float(delta[0]),float(-delta[1])],
                    decision=decision, map_version=self.navigation.version if sd_available and self.navigation else None,
                    predicted_xy_m=forecast.tolist(), motion_xy_m=self.position.tolist(),
                    geometry_xy_m=(self.position+geometry).tolist(), pose_xy_yaw=[*estimate, y],
                    odom_from_ego=local.tolist(), map_from_odom=[*origin,map_yaw_offset],
                    map_offset_spread_m=spread.tolist() if used else None,
                    sampled_lanes=used, supporting_frames=support, link_candidates=matched, head_links=len(edges),
                    expanded=bool(search_accuracy > gnss_accuracy_m), feedback_after_frame=frame)

    def consistent_bias(self, geo, weights, t, yaw, compass_std):
        """Test the trusted GNSS hypothesis against a coarse independent search.

        Compare to the whole inner neighbourhood, not just the origin. Require
        multi-frame support for the same displaced mode in the fixed map frame.
        No edge, selected navigation route, reference pose or reported bias used.
        """
        self.disagreements = [(stamp, v) for stamp, v in self.disagreements if 0 < t-stamp <= .85]
        if self.disagreements and t-self.disagreements[-1][0] < .18:
            return t < self.expanded_until
        sample = (geo.reshape(-1, 2) @ rot(yaw).T).reshape(-1, 4)
        sample[:, :2] += self.position
        score = self.navigation.score(self.navigation.lanes, sample, weights, 1.2, GRID)
        # Prefer the closest plausible translation along ambiguous straight roads.
        norm = np.square(GRID).sum(1)
        best = np.argmax(score-.004*norm)
        candidate = None
        if (norm[best] >= 4 and score[best] > .46 and score[best]-score[40] > .21
                and score[best]-score[norm <= 2].max() > .055):
            # A rotation about the vehicle can look like translation at range.
            # Test the angular uncertainty envelope before changing GPS trust.
            inner = GRID[norm <= 2]
            nearby = score[norm <= 2].max()
            if compass_std > 0:
                for ratio in (-2., -1., -.5, .5, 1., 2.):
                    q = (geo.reshape(-1,2) @ rot(yaw+ratio*compass_std*RAD).T).reshape(-1,4)
                    q[:, :2] += self.position
                    nearby = max(nearby, self.navigation.score(
                        self.navigation.lanes, q, weights, 1.2, inner).max())
            if score[best]-nearby > .055:
                candidate = GRID[best]
        self.disagreements.append((t, candidate))
        if candidate is not None:
            votes = sum(1 for _, v in self.disagreements if v is not None and np.linalg.norm(v-candidate) <= 1.5)
            if votes >= 4:
                self.expanded_until = t+1.
        return t < self.expanded_until

    def match(self, geo, weights, joins, t, yaw, accuracy, compass_std):
        # Offset lattice in the fixed metric frame, not in the turning vehicle frame.
        # Retain bounded support (normalised scores), not accumulating correlated votes.
        step = float(np.clip(accuracy*.34, .20, 1.4))
        offsets = GRID*step
        prior_std = max(.11, np.hypot(.20*accuracy, max(0.,accuracy-1.)))
        logprior = -.5*np.sum((offsets/prior_std)**2, axis=1)
        if self.last_match is None or t-self.last_match[0] > .35 or abs(step-self.last_match[1]) > 1.e-6:
            self.hist = self.links = self.last_links = None
            self.yaw_adj = 0.
            self.link_offset = np.zeros(2)
        phi = yaw + (self.yaw_adj if compass_std else 0.)
        r = rot(phi).T
        world = geo.reshape(-1, 2) @ r
        world = world.reshape(-1, 4)
        world[:, :2] += self.position
        idx = self.navigation
        score = idx.score(idx.lanes, world, weights, 1.2, offsets)
        if score.max() < .24:
            return np.zeros(2), np.zeros(2), 0., np.full(2, accuracy), 0, 0, False
        alpha = 1. if self.hist is None else 1.-math.exp(-(t-self.last_match[0])/.38)
        self.hist = score if self.hist is None else self.hist+alpha*(score-self.hist)
        self.last_match = t, step
        energy = logprior + 11.*self.hist
        geo_delta, spread = posterior(energy, offsets)
        delta = geo_delta
        accepted = False
        matches = 0
        if len(joins) and idx.edges is not None and self.mode == 'topology':
            obs = (joins.reshape(-1,2) @ r).reshape(-1,6)
            obs[:,:2] += self.position
            # Both the directed transition and its location must agree with SD.
            # No cost is assigned to an unseen road or missing successor.
            scores = idx.score(idx.edges, obs, np.ones(len(obs)), 1.7, offsets)
            if scores.max() > .18:
                matches = len(obs)
                if self.last_links is None or t-self.last_links > .25:
                    self.links = scores
                else:
                    self.links = .65*self.links+.35*scores
                    if self.links.max() > .20 and self.links.max()-self.links.min() > .09:
                        candidate, uncertainty = posterior(energy+6.*self.links, offsets)
                        # A disconnected or contradictory topology cannot override strong geometry.
                        if np.linalg.norm(candidate-geo_delta) < min(2.5, 2.5*prior_std):
                            if not self.v1:
                                # Bound extra displacement from topology relative to geometry.
                                desired = candidate-geo_delta
                                desired *= min(1., 1./max(1.e-8, np.linalg.norm(desired)))
                                change = desired-self.link_offset
                                self.link_offset += change*min(1., .30/max(1.e-8,np.linalg.norm(change)))
                                candidate = geo_delta+self.link_offset
                            delta, spread, accepted = candidate, uncertainty, True
                self.last_links = t
        if compass_std:
            # A good, calibrated compass is left untouched by default.
            # Keep the geometric control independent of topology.
            search_offset = delta if self.v1 else geo_delta
            distance, keys = idx.lanes.query(world+np.r_[search_offset,0,0])
            a, b = world[:,2:], idx.lanes.data[keys,2:]
            err = np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0], (a*b).sum(1))
            valid = (distance < 2.) & (np.abs(err) < .16)
            if valid.sum() >= 5:
                target = self.yaw_adj+np.median(err[valid])
                weight = compass_std**2/(compass_std**2+2.5**2)
                self.yaw_adj = .75*self.yaw_adj+.25*np.clip(target*weight, -.08, .08)
            else:
                self.yaw_adj *= .8
        else:
            self.yaw_adj = 0.
        return geo_delta, delta, self.yaw_adj, spread, len(geo)//5, matches, accepted


def server(host, port, roads, mode='topology'):
    service = HTTPServer((host, port), Handler)
    service.node = TopologyLocation(RoadIndex.read(roads), mode)
    return service


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roads', default='/roads.json')
    parser.add_argument('--port', type=int, default=8081)
    parser.add_argument('--mode', choices=['topology','geometry','motion'], default='topology')
    options = parser.parse_args()
    with server('0.0.0.0', options.port, options.roads, options.mode) as app:
        app.serve_forever()

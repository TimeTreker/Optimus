"""Local, causal MetisMap. The location view never comes from the fused decoder."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from local_map_memory import LocalMap, match, links_for
from sd_local_map import RoadGuard

TTL = 1.5
EMPTY = dict(lanes=[], successors=[])
ORIGIN = np.array([-8., -16.])
PITCH = np.array([36., 32.]) / 64


def sample(mask, points):
    ij = np.floor((np.asarray(points) - ORIGIN) / PITCH).astype(int)
    inside = ((ij >= 0) & (ij < 64)).all(-1)
    return inside & mask[tuple(ij.clip(0, 63).T)]


def observe(graph, field, occluded=None):
    """A confidence-qualified, single-frame proxy for visibility, not ground truth."""
    field = np.asarray(field, 'f4').copy()
    if field.shape != (5, 64, 64) or not np.isfinite(field).all() or field.min() < 0 or field.max() > 1.001:
        raise ValueError('invalid current surface')
    visible = (field[2] < .5) & ((field[1] + field[3] > .5) | (field[4] > .55))
    if occluded is not None:
        if np.shape(occluded) != visible.shape:
            raise ValueError('expected 64x64 occlusion mask')
        visible &= ~np.asarray(occluded, bool)
    # Neutralize unobserved cells for the SD verifier and geometric matcher.
    field[:, ~visible] = np.array([1., 0., 0., 0., .5])[:, None]
    selected = {}
    for v in graph['lanes']:
        if v.get('age', 0) != 0 or v.get('source', 'sensor') != 'sensor':
            raise ValueError('expected pre-fusion observations')
        p = np.asarray(v['center'], 'f4')
        if p.shape != (12, 2) or not np.isfinite(p).all() or not 0 <= v['confidence'] <= 1:
            raise ValueError('invalid centerline')
        points = sample(visible, p)
        if points.any():
            selected[v['id']] = dict(id=v['id'], center=p, valid=points,
                                     confidence=v['confidence'], source='sensor', age=0.)
    links = []
    for e in graph['successors']:
        a, b = selected.get(e['from']), selected.get(e['to'])
        if a is None or b is None or not (a['valid'][-2:].all() and b['valid'][:2].all()):
            continue
        p, q = a['center'][-1], b['center'][0]
        # A directed head prediction, both ends AND support along the connecting segment.
        if np.linalg.norm(p-q) <= 3. and sample(visible, np.linspace(p, q, 12)).all():
            links.append({k: e[k] for k in ('from', 'to', 'confidence')})
    return dict(lanes=list(selected.values()), successors=links, surface=field,
                coordinate_frame='ego', units='m')


def location_view(evidence):
    """The existing location API requires 12 points. Never fill gaps for this consumer."""
    lanes = [dict(id=v['id'], center=v['center'].tolist(), confidence=v['confidence'],
                  source='sensor', age=0.) for v in evidence['lanes'] if v['valid'].all()]
    return dict(lanes=lanes, successors=links_for(evidence['successors'], lanes),
                surface=evidence['surface'].copy(), coordinate_frame='ego', units='m')


def raster(graph, roads=False):
    """Strength, forward and lateral tangent, outgoing and incoming directed support."""
    out = np.zeros((5, 32, 32), 'f4')
    lanes = graph if roads else graph['lanes']
    if not lanes:
        return out
    if roads:
        ends = np.asarray([v['points'] for v in lanes], 'f4')
        p = np.linspace(ends[:, 0], ends[:, 1], 20, axis=1, dtype='f4')
        w = np.array([v['trust'] for v in lanes], 'f4')[:, None] * np.ones(p.shape[:2], 'f4')
        edges = [(v['id'], k, 1.) for v in lanes for k in v['successors']]
    else:
        p = np.asarray([v['center'] for v in lanes], 'f4')
        w = np.stack([v['valid'] * v['confidence'] * np.exp(-np.asarray(v['age'])) for v in lanes])
        edges = [(e['from'], e['to'], e['confidence']) for e in graph['successors']]
    ij = np.floor((p - ORIGIN) / (2 * PITCH)).astype(int)
    ok = ((ij >= 0) & (ij < 32)).all(-1) & (w > 0)
    d = np.gradient(p, axis=1)
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1.e-5)
    i, j = ij[ok].T
    np.add.at(out[0], (i, j), w[ok])
    np.add.at(out[1:3], (slice(None), i, j), (w[ok, None] * d[ok]).T)
    out[:3] /= np.maximum(1., out[:1])
    ids = {v['id']: k for k, v in enumerate(lanes)}
    for a, b, score in edges:
        for uid, idx, channel in ((a, -1, 3), (b, 0, 4)):
            k = ids.get(uid)
            if k is not None and ok[k, idx]:
                x, y = ij[k, idx]
                out[channel, x, y] = max(out[channel, x, y], score*w[k, idx])
    return out


@dataclass(frozen=True)
class Frame:
    stream: str
    seq: int
    stamp: float
    step: tuple   # dt, dx, dy, yaw since the previous map, not since the image pair
    version: Optional[str] = None
    quality: float = 0.


@dataclass(frozen=True)
class Read:
    frame: Frame
    parent: object
    evidence: dict
    sensor_view: dict
    history: dict
    roads: list
    trust: dict
    layers: np.ndarray
    sd_key: tuple


@dataclass(frozen=True)
class Snapshot:
    frame: Frame
    evidence: dict
    sensor_view: dict
    tracks: dict
    roads: list
    graph: dict
    trust: dict
    sd_key: tuple
    next_id: int
    scene: Optional[dict] = None  # current semantic, virtual and dynamic outputs; never propagated


def supported_pairs(fresh, candidates, historical=False):
    if not fresh or not candidates:
        return {}
    p = np.stack([v['center'] for v in fresh])
    q = np.asarray([v['direct' if historical else 'center'] for v in candidates])
    valid = np.stack([v['valid'] for v in fresh])[:, None]
    if historical:
        valid = valid & np.stack([v['valid'] for v in candidates])[None]
    count = valid.sum(-1)
    distance = np.linalg.norm(p[:, None] - q[None], axis=-1)
    cost = (distance * valid).sum(-1) / np.maximum(1, count)
    return dict(match(np.where(count >= 3, cost, 1000.), 1.2))


def projection_stable(snapshot, frame, crop):
    if not crop:
        return not snapshot.roads
    _, dx, dy, yaw = frame.step
    c, s = np.cos(yaw), np.sin(yaw)
    old = {r['id']: r for r in snapshot.roads}
    for r in crop:
        prev = old.get(r['id'])
        if prev is None or r['trust'] < prev['trust'] - 1.e-6:
            return False
        aligned_points = (np.asarray(prev['points']) - (dx, dy)) @ np.array([[c, -s], [s, c]])
        if np.linalg.norm(aligned_points-r['points'], axis=-1).max() > 1.:
            return False
    return True


def aligned(snapshot, frame, fused):
    dt, dx, dy, yaw = frame.step
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]], 'f4')
    lanes = []
    for lane in snapshot.tracks['lanes']:
        age = lane['age'] + dt
        direct = (lane['direct'] - (dx, dy)) @ rot
        center = (lane['center'] - (dx, dy)) @ rot if fused else direct
        valid = lane['valid'] & (age <= TTL + 1e-6)
        valid &= ((direct >= ORIGIN) & (direct < (28., 16.))).all(1)
        if valid.any():
            lanes.append(dict(lane, center=center, direct=direct, age=age, valid=valid, source='history'))
    edges = [dict(e, age=e['age'] + dt, confidence=e['confidence'] if fused else e['direct_score'])
             for e in links_for(snapshot.tracks['successors'], lanes)
             if e['age'] + dt <= TTL + 1e-6]
    return dict(lanes=lanes, successors=edges)


class MetisMap:
    """One writer per stream. Rejected/failed forwards never advance the published state."""
    def __init__(self, *, history=True, sd=True, feedback=True, edge_feedback=False):
        self.edge_feedback = edge_feedback
        self.history, self.sd, self.feedback = history, sd, feedback
        self.latest = None

    def reset(self):
        self.latest = None

    def read(self, frame, graph, field, roads=(), occluded=None):
        previous = self.latest
        if not frame.stream or not np.isfinite(frame.stamp) or not 0 <= frame.quality <= 1:
            raise ValueError('bad timestamp, stream or pose quality')
        if previous and previous.frame.stream == frame.stream:
            if frame.seq <= previous.frame.seq or frame.stamp <= previous.frame.stamp:
                raise ValueError('duplicate or late frame')
            dt, dx, dy, yaw = frame.step
            if (not np.isfinite(frame.step).all() or not 0 < dt <= .35 or abs(yaw) > .6
                    or np.hypot(dx, dy) > 4 or abs(frame.stamp - previous.frame.stamp - dt) > .02):
                previous = None
        else:
            previous = None
        evidence = observe(graph, field, occluded)
        sensor = location_view(evidence)
        guard = RoadGuard()
        crop = []
        if self.sd and frame.version and frame.quality > 0 and roads:
            if self.history and previous and frame.version == previous.frame.version:
                guard.state = previous.trust.copy()
            # A repeated SD object gets one vote, exclusively from this observation.
            unique = list({r['id']: r for r in roads}.values())
            crop = guard.read(LocalMap(time_s=1.), unique, evidence['surface'], sensor).roads
            crop = [dict(r, trust=r['trust']*frame.quality, version=frame.version) for r in crop]
        key = tuple((frame.version, r['id'], tuple(r['successors'])) for r in crop if r['trust'] > 0)
        history = EMPTY
        if previous and self.history:
            # Retract mixed coordinates whenever the source prior changes or loses quality.
            clean = (previous.sd_key == key and frame.quality >= previous.frame.quality
                     and projection_stable(previous, frame, crop))
            history = aligned(previous, frame, self.feedback and clean)
        layers = np.stack([raster(evidence), raster(history), raster(crop, roads=True)])
        return Read(frame, self.latest, evidence, sensor, history, crop, guard.state, layers, key)

    def coast(self, frame, roads=()):
        """No images or hidden temporal features during a blackout. Never promote an SD edge."""
        blank = np.zeros((5, 64, 64), 'f4')
        blank[0] = 1.
        read = self.read(frame, EMPTY, blank, roads)
        lanes = [dict(id=v['id'], center=v['center'].tolist(), confidence=float(v['confidence']),
                      age=float(v['age'].max()), source='history', track_id=v['id'])
                 for v in read.history['lanes'] if v['valid'].all()]
        graph = dict(lanes=lanes, successors=links_for(read.history['successors'], lanes))
        return self.publish(read, graph)

    def publish(self, read, prediction, *, scene=None):
        if read.parent is not self.latest:
            raise ValueError('stale map read')
        seq = read.frame.seq
        fresh = read.evidence['lanes']
        older = read.history['lanes']
        pairs = supported_pairs(fresh, older, historical=True)
        output = prediction['lanes']
        decoded = supported_pairs(fresh, output)
        uid = read.parent.next_id if read.parent and read.parent.frame.stream == read.frame.stream else 0
        tracks, ids, attached = [], {}, {}
        for j, v in enumerate(fresh):
            prev = older[pairs[j]] if j in pairs else None
            if prev is None:
                uid += 1
            tid = prev['id'] if prev else uid
            ids[v['id']] = tid
            valid = v['valid']
            direct = v['center'].copy()
            age = np.zeros(12, 'f4')
            support = valid.astype('i4')
            if prev:
                direct[~valid] = prev['direct'][~valid]
                age[~valid] = prev['age'][~valid]
                support += np.where(prev['valid'], prev['support'], 0)
            center = direct.copy()
            if j in decoded:
                candidate = output[decoded[j]]
                attached[candidate['id']] = tid
                center[valid] = np.asarray(candidate['center'])[valid]
            if prev:
                center[~valid] = prev['center'][~valid]
            tracks.append(dict(id=tid, center=center, direct=direct, confidence=v['confidence'],
                               age=age, support=support, valid=support > 0, source='fused', last_seq=seq))
        used = set(ids.values())
        tracks.extend(v for v in older if v['id'] not in used)
        tracks = tracks[:96]
        edges = {(e['from'], e['to']): e for e in read.history['successors']}
        scores = {}
        if self.edge_feedback and self.feedback:
            for output_edge in prediction['successors']:
                a, b = attached.get(output_edge['from']), attached.get(output_edge['to'])
                if a is not None and b is not None:
                    scores[a, b] = output_edge['confidence']
        for e in read.evidence['successors']:
            key = ids[e['from']], ids[e['to']]
            # Keep both scores. A fused prediction can adjust an observed edge, never create a vote.
            direct_score = e['confidence']
            conf = .5 * (direct_score + scores.get(key, direct_score))
            edges[key] = dict(e, **{'from': key[0], 'to': key[1]}, confidence=conf,
                              direct_score=direct_score, age=0., last_seq=seq,
                              support=edges.get(key, {}).get('support', 0) + 1)
        state = dict(lanes=tracks, successors=links_for(list(edges.values()), tracks))
        # Published guesses remain guesses. No unmatched prediction starts a sensor track.
        view = dict(prediction, lanes=[v if v.get('source') == 'history' else
                                      dict(v, track_id=attached.get(v['id']), source='fused')
                                      for v in output])
        self.latest = Snapshot(read.frame, read.evidence, read.sensor_view, state, read.roads,
                               view, read.trust, read.sd_key, uid, scene)
        return self.latest

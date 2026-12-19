"""Loopback recording player with isolated inference output. Only training/dev IDs and local rosbag2 directories."""
from bisect import bisect_right
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import re
import struct
import sys
from threading import BoundedSemaphore
from urllib.parse import urlsplit

sys.path.append('/e6-replay-deps' if Path('/e6-replay-deps').is_dir() else '/joint/replay-deps-v1')
import cv2
import numpy as np
from rosbags.rosbag2 import Reader, StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from metis_joint_data import RIG, splits
from metis_inference import Runner, frame_path
from export_joint_projection import map_context, mount_matrix, optics
from town15_scene_targets import outside_vehicle, sensor_motion

ROOT = Path('/joint')
BAGS = ROOT/'bags'
CAM = ('front', 'rear', 'left', 'right')
KEYS = CAM+('lidar', 'imu', 'gnss')
POSE = mount_matrix(RIG['lidar'])
TYPES = get_typestore(Stores.ROS2_HUMBLE)
cv2.setNumThreads(1)


@lru_cache(maxsize=1)
def inventory():
    train, dev = splits()
    return {e['tag']: e for e in train+dev}


def bag_paths():
    return {f'bag-{p.parent.name}': p.parent for p in BAGS.glob('*/metadata.yaml')
            if re.fullmatch('[a-zA-Z0-9_.-]+', p.parent.name) and not p.parent.is_symlink()}


def catalog():
    clips = [dict(id=k, group=e['name'], count=e['end']-e['begin'], title=e['route'])
             for k, e in inventory().items()]
    for tag, path in sorted(bag_paths().items()):
        try:
            rec = Reader(path)
            clips.append(dict(id=tag, group='bag', count=rec.message_count, title=path.name,
                              format=rec.metadata['storage_identifier']))
        except Exception as error:
            print(path.name, str(error), flush=True)
    return clips


def source(tag):
    e = inventory()[tag]
    path = Path(e['folder'])
    buf = (path/'samples.jsonl').read_bytes()
    if sha256(buf).hexdigest() != e['sha']:
        raise ValueError('Recording checksum')
    rows = [json.loads(b) for b in buf.splitlines()]
    if len(rows) != e['end']-e['begin']:
        raise ValueError('Recording length')
    meta = json.loads((path/'manifest.json').read_text())['calibration']
    if any(meta[k]['mount'] != RIG[k]['mount'] for k in (*CAM, 'lidar')):
        raise ValueError('Rig mismatch')
    for k in CAM:
        if optics(meta[k]) != optics(RIG[k]):
            raise ValueError('Intrinsics mismatch')
    sensor_motion(rows)
    return path, rows


def asset(folder, row, key):
    path = (folder/row['files'][key]).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError('Invalid recording path')
    return path


def local_cloud(folder, row, intensity=False):
    raw = outside_vehicle(np.load(asset(folder, row, 'lidar'), allow_pickle=False))
    xyz = (raw[:, :3]@POSE[:3, :3].T + POSE[:3, 3]).astype('<f4')
    return np.column_stack((xyz,raw[:,3])) if intensity else xyz


def pack(images, points, intensity=False):
    a = np.asarray(points, dtype='<f4').reshape(-1, 4 if intensity else 3)
    sizes = list(map(len, images))
    return struct.pack('<5I', *sizes, len(a))+b''.join(images)+a.tobytes()


class Recording:
    def __init__(self, tag):
        self.path, self.rows = source(tag)
        self.info = dict(id=tag, channels=KEYS, views={k: optics(RIG[k]) for k in CAM}, frames=[])
        context = map_context(self.rows, 0, len(self.rows))
        for row, meta in zip(self.rows, context, strict=True):
            t = row['sim_time_s']
            delays = [round((row['capture_times_s'][k]-t)*1000, 3) for k in KEYS]
            if any(abs(v) > 3 for v in delays):
                raise ValueError('Clock mismatch')
            imu = row['imu']
            self.info['frames'].append(dict(frame=row['frame'], t=t, delays=delays,
                                          speed=row['vehicle']['speed_mps'], gyro=imu['gyro_radps'][2],
                                          gps=[row['gnss'][k] for k in ('latitude','longitude')],
                                          roads=meta['roads'], sdPose=meta['sdPose'], odom=row['odom']))

    def packet(self, i, intensity=False):
        r = self.rows[i]
        return pack([asset(self.path, r, k).read_bytes() for k in CAM], local_cloud(self.path, r, intensity), intensity)


def image_bytes(m):
    if m.__msgtype__.endswith('/CompressedImage'):
        data = m.data.tobytes()
        if not data.startswith((b'\xff\xd8', b'\x89PNG')):
            raise ValueError('Unsupported compressed image')
        return data
    channels = {'mono8': 1, 'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}[m.encoding]
    a = m.data.reshape(m.height, m.step)[:, :m.width*channels].reshape(m.height, m.width, channels)
    if m.encoding.startswith('rgb'):
        a = a[:, :, 2::-1]
    return cv2.imencode('.png', a)[1].tobytes()


def cloud_points(m, intensity=False):
    # ROS body convention x forward, y left. Retain the message frame, no assumed extrinsics.
    fields = {f.name: f for f in m.fields}
    columns = []
    for k in 'xyz':
        f = fields[k]
        dtype = ('>' if m.is_bigendian else '<')+{7:'f4', 8:'f8'}[f.datatype]
        columns.append(np.ndarray((m.height, m.width), dtype=dtype, buffer=m.data, offset=f.offset,
                                  strides=(m.row_step, m.point_step)))
    xyz = np.stack(columns, axis=-1).reshape(-1, 3)
    valid = np.isfinite(xyz).all(1)
    xyz[:, 1] *= -1
    if intensity:
        # Preserve native PointCloud2 values. A missing measurement is not zero.
        f = fields.get('intensity')
        types = {1:'i1',2:'u1',3:'i2',4:'u2',5:'i4',6:'u4',7:'f4',8:'f8'}
        values = np.full(len(xyz),np.nan,'f4')
        if f and f.count==1 and f.datatype in types:
            dtype = ('>' if m.is_bigendian else '<')+types[f.datatype]
            values = np.ndarray((m.height,m.width),dtype=dtype,buffer=m.data,offset=f.offset,
                                strides=(m.row_step,m.point_step)).reshape(-1)
        xyz = np.column_stack((xyz,values))
    return xyz[valid]


class Bag:
    def __init__(self, tag):
        self.path = bag_paths()[tag]
        with Reader(self.path) as reader:
            channels = reader.connections
            def topics(names):
                return [c for c in channels if c.msgtype in {'sensor_msgs/msg/'+k for k in names}]
            cameras = topics(['Image', 'CompressedImage'])
            clouds = topics(['PointCloud2'])
            selection = cameras[:4]+clouds[:1]
            if not selection:
                raise ValueError('No supported camera or LiDAR topics')
            keys = [c.topic for c in cameras[:4]]+['']*(4-len(cameras[:4]))+[clouds[0].topic if clouds else '']
            topics_all = [dict(topic=c.topic, kind=c.msgtype, count=c.msgcount, shown=c in selection) for c in channels]
            self.topics = keys
            self.index = {k: [] for k in keys if k}
            for c, stamp, _ in reader.messages(connections=selection):
                self.index[c.topic].append(stamp)
            ticks = sorted(set(t for times in self.index.values() for t in times))
        if not ticks:
            raise ValueError('No playable messages')
        self.info = dict(id=tag, channels=keys, topics=topics_all, frames=[])
        self.packets = []
        for i, t in enumerate(ticks):
            wanted = {}
            for k, times in self.index.items():
                j = bisect_right(times, t)-1
                if j >= 0 and t-times[j] <= 150_000_000:
                    wanted[k] = times[j]
            self.packets.append(wanted)
            delays = [round((wanted[k]-t)/1e6, 3) if k in wanted else None for k in keys]
            self.info['frames'].append(dict(frame=i, t=t*1e-9, delays=delays))

    def packet(self, i, intensity=False):
        wanted = self.packets[i]
        images = [b'']*4
        p = []
        with Reader(self.path) as reader:
            selected = [c for c in reader.connections if c.topic in wanted]
            # Include the preceding nanosecond. An MCAP chunk can end at exactly the
            # requested time and contain part of a multi-topic sample. Filter exact stamps below.
            seen = set()
            for c, t, data in reader.messages(connections=selected, start=max(0, min(wanted.values())-1),
                                             stop=max(wanted.values())+1):
                if wanted[c.topic] != t:
                    continue
                seen.add(c.topic)
                msg = TYPES.deserialize_cdr(data, c.msgtype)
                k = self.topics.index(c.topic)
                if k == 4:
                    p = cloud_points(msg,intensity)
                else:
                    images[k] = image_bytes(msg)
        if seen != set(wanted):
            raise ValueError('Incomplete indexed rosbag sample')
        return pack(images, p, intensity)


@lru_cache(maxsize=4)
def recording(tag):
    return Bag(tag) if tag.startswith('bag-') else Recording(tag)


def demo():
    # Two real, time-matched round trips from one short training interval. No labels or commands.
    BAGS.mkdir(exist_ok=True)
    folder, rows = source('scale-0')
    types = TYPES.types
    image = 'sensor_msgs/msg/CompressedImage'
    cloud = 'sensor_msgs/msg/PointCloud2'
    field = types['sensor_msgs/msg/PointField']
    for plugin in (StoragePlugin.SQLITE3, StoragePlugin.MCAP):
        path = BAGS/('Town15-'+plugin.name.lower())
        if path.exists():
            continue
        with Writer(path, version=9, storage_plugin=plugin) as w:
            cams = [w.add_connection('/cam/'+k+'/compressed', image, typestore=TYPES) for k in CAM]
            lid = w.add_connection('/points', cloud, typestore=TYPES)
            for r in rows[len(rows)//2:len(rows)//2+32]:
                stamp = round(r['sim_time_s']*1e9)
                time = types['builtin_interfaces/msg/Time'](*divmod(stamp, 10**9))
                header = types['std_msgs/msg/Header']
                for c, k in zip(cams, CAM):
                    data = np.frombuffer(asset(folder, r, k).read_bytes(), 'u1')
                    msg = types[image](header(time,k), 'jpeg', data)
                    w.write(c, stamp, TYPES.serialize_cdr(msg, image))
                a = local_cloud(folder,r)
                a[:, 1] *= -1
                fields = [field(k, 4*i, 7, 1) for i, k in enumerate('xyz')]
                pc = types[cloud](header(time,'base_link'), 1, len(a), fields, False, 12, 12*len(a),
                                  a.view('u1').reshape(-1), True)
                w.write(lid, stamp, TYPES.serialize_cdr(pc, cloud))
        print('saved', path)


def check():
    clips = catalog()
    assert sum(c['count'] for c in clips if c['group'] in ('scale','expert')) == 444877
    original = Recording('scale-0')
    base = len(original.rows)//2
    for name in ('sqlite3','mcap'):
        b = Bag('bag-Town15-'+name)
        assert len(b.packets) == 32
        for i, m in enumerate(b.info['frames']):
            assert abs(m['t']-original.info['frames'][base+i]['t']) < 1.e-8
            assert b.packet(i) == original.packet(base+i), (name, i)
        print(name, '32 timestamps and 160 messages matched')
    for tag in ('expert-4','dev-308'):
        clip = Recording(tag)
        assert clip.packet(0) and clip.packet(-1)
        assert all(k not in json.dumps(clip.info) for k in ('label_pose','command','navigation'))
        print(tag, len(clip.rows), 'sensor-only frames')


class API(BaseHTTPRequestHandler):
    gate = BoundedSemaphore(5)

    def log_message(self, *_):
        pass

    def send(self, mime, value, *, compressed=False):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(value)))
        if compressed:
            self.send_header('Content-Encoding','gzip')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.end_headers()
        self.wfile.write(value)

    def output(self, obj):
        self.send('application/json',json.dumps(obj,separators=(',',':'),allow_nan=False).encode())

    def do_POST(self):
        # Only same-origin viewer actions. No upload, model path or arbitrary recording path.
        host = self.headers.get('Host','')
        if (not re.fullmatch(r'(127\.0\.0\.1|localhost)(:[0-9]+)?', host)
                or self.headers.get('Origin') != 'http://'+host
                or self.headers.get('X-Metis-Action') != 'replay'
                or self.headers.get('Content-Length','0') != '0' or 'Transfer-Encoding' in self.headers):
            return self.send_error(403)
        try:
            m = re.fullmatch(r'/api/infer/((?:scale|expert|dev)-[0-9]+)', self.path)
            if m:
                return self.output(self.server.runner.start(m[1]))
            m = re.fullmatch('/api/cancel/([0-9a-f]{32})', self.path)
            if m:
                return self.output(self.server.runner.cancel(m[1]))
            self.send_error(404)
        except KeyError:
            self.send_error(404)
        except OSError:
            self.send_error(503, 'Checkpoint or cache unavailable')

    def do_GET(self):
        if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:[0-9]+)?',self.headers.get('Host','')):
            return self.send_error(403)
        path = urlsplit(self.path).path
        with self.gate:
            try:
                if path == '/':
                    return self.send('text/html; charset=utf-8', Path('metis_recordings.html').read_bytes())
                if path in ('/maps/Town15-navigation.osm', '/maps/Town15.xodr'):
                    return self.send('application/xml', Path(path).read_bytes())
                if path == '/maps/Town15-sd-review.json':
                    folder = Path('/sd-shared') if (ROOT/'acs-full.json').exists() else ROOT/'sd-review-v1'
                    return self.send('application/json', (folder/path.split('/')[-1]).read_bytes())
                if path == '/sd-review.js':
                    return self.send('text/javascript', Path('metis_sd_review.js').read_bytes())
                if path in ('/reconstruction', '/reconstruction/'):
                    return self.send('text/html; charset=utf-8', Path('metis_reconstruction.html').read_bytes())
                if path == '/reconstruction.js':
                    return self.send('text/javascript', Path('metis_reconstruction.js').read_bytes())
                probe = ROOT/'reconstruction-v1'/'review'
                if path == '/api/reconstruction':
                    return self.send('application/json', (probe/'report.json').read_bytes())
                tile = re.fullmatch(r'/api/reconstruction/((?:scale|expert|dev)-[0-9]+)/([0-9]{1,6})\.png',path)
                if tile:
                    if tile[1] not in inventory():
                        return self.send_error(404)
                    return self.send('image/png',(probe/tile[1]/(tile[2]+'.png')).read_bytes())
                xyzi = re.fullmatch(r'/api/xyzi/([A-Za-z0-9_.-]+)/([0-9]{1,6})',path)
                if xyzi:
                    return self.send('application/octet-stream',recording(xyzi[1]).packet(int(xyzi[2]), True))
                if path == '/van.js':
                    return self.send('text/javascript', Path('metis_van.js').read_bytes())
                lookup = re.fullmatch(r'/api/infer/((?:scale|expert|dev)-[0-9]+)', path)
                if lookup:
                    return self.output(self.server.runner.lookup(lookup[1]))
                job = re.fullmatch(r'/api/runs/([0-9a-f]{32})(?:/([0-9]{1,6}))?', path)
                if job:
                    data = self.server.runner.status(job[1])
                    if job[2] is None:
                        return self.output(data)
                    i = int(job[2])
                    if i >= data['ready']:
                        return self.send_error(404)
                    return self.send('application/json', frame_path(job[1], i).read_bytes(), compressed=True)
                if path == '/recordings.js':
                    return self.send('text/javascript', Path('metis_recordings.js').read_bytes())
                if path in ('/junction.json', '/junction-51840.json', '/projection-rig.json'):
                    return self.send('application/json', (ROOT/'viewer'/path[1:]).read_bytes())
                if re.fullmatch('/dev-308-[0-9]+-lidar.bin', path):
                    return self.send('application/octet-stream', (ROOT/'viewer'/path[1:]).read_bytes())
                if path == '/projection.js':
                    return self.send('text/javascript', Path('metis_joint_projection.js').read_bytes())
                if path == '/api/clips':
                    return self.output(dict(clips=catalog(), viewer=(ROOT/'viewer-url.txt').read_text().strip(),
                                            fullACS=(ROOT/'acs-full.json').exists(),asyncACS=(ROOT/'acs-e7.enabled').exists()))
                match = re.fullmatch(r'/api/clip/([A-Za-z0-9_.-]+)(?:/([0-9]+))?', path)
                if match:
                    record = recording(match[1])
                    if match[2] is None:
                        return self.output(record.info)
                    return self.send('application/octet-stream',record.packet(int(match[2])))
                self.send_error(404)
            except (KeyError, IndexError, FileNotFoundError):
                self.send_error(404)
            except (ConnectionResetError, BrokenPipeError):
                pass
            except Exception as error:
                print(type(error).__name__, str(error), flush=True)
                self.send_error(422, 'Invalid recording or unsupported message')


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'bagdemo':
        demo()
    elif stage == 'bagtest':
        check()
    elif stage == 'library':
        print(len(catalog()), 'recordings')
        import torch
        torch.set_num_threads(7)
        server = ThreadingHTTPServer(('0.0.0.0',8000), API)
        server.runner = Runner(inventory())
        server.serve_forever()

"""Project fixed Town15 mission waypoints only. No trace or pose labels."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

TOWN_SHA = '4e0b0a75124548a64aefdf831d4940eb82718f229408ef49a839db2c9951a342'
PROTOCOL = 'town15-opendrive-v1'


@lru_cache(maxsize=1)
def town():
    import carla
    path = Path('/town.xodr')
    if not path.exists():
        path = Path('/job/nav-v1/Town15.xodr')
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != TOWN_SHA:
        raise ValueError('Town15 georeference does not match the recording')
    return carla.Map('Town15', blob.decode())


def mission(meta):
    """Provide geographic anchors for either recording format without mutating it."""
    if meta['route'].get('anchors'):
        return meta
    import carla
    path = meta['site']['path']
    if len(path) < 2:
        raise ValueError('Missing fixed mission waypoints')
    # Preserve the original sparsity, terminal point and commands.
    indices = sorted({*range(0, len(path), 9), len(path)-1})
    road = town()
    anchors = []
    for i in indices:
        location = carla.Location(*map(float, path[i][:3]))
        fix = road.transform_to_geolocation(location)
        anchors.append(dict(latitude=fix.latitude, longitude=fix.longitude, command='follow'))
    return {'route': {**meta['route'], 'anchors': anchors}}

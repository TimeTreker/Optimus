"""Export the replay page with normal browser-readable image files."""

import argparse
from base64 import b64decode
from html import escape
import json
from pathlib import Path
import re
from shutil import copyfile
from urllib.parse import quote


IMAGE_FIELDS = ('rgb', 'reference', 'before', 'after', 'before_mask', 'after_mask')
JPEG_PREFIX = 'data:image/jpeg;base64,'
REPLAY = re.compile(r'<script id="replay" type="application/json">(.*?)</script>', re.S)


def write_viewer(output, replay):
    if output.exists():
        raise FileExistsError(output)
    if not replay['frames']:
        raise ValueError('The replay needs at least one camera view')
    folder = output.with_name(output.stem + '-images')
    folder.mkdir()
    rows = []
    for number, frame in enumerate(replay['frames']):
        row = frame.copy()
        for field in IMAGE_FIELDS:
            if field not in frame:
                continue
            data = frame[field]
            if not data.startswith(JPEG_PREFIX):
                raise ValueError(f'Expected an encoded JPEG in view {number}, {field}')
            image = b64decode(data[len(JPEG_PREFIX):], validate=True)
            if not image.startswith(b'\xff\xd8') or not image.endswith(b'\xff\xd9'):
                raise ValueError(f'Invalid JPEG in view {number}, {field}')
            filename = f'{number:03d}-{field}.jpg'
            (folder / filename).write_bytes(image)
            row[field] = quote(folder.name) + '/' + filename
        rows.append(row)

    page = Path(__file__).with_name('town15_rare_pixel_viewer.html').read_text()
    initial = rows[0]
    for field in ('rgb', 'reference', 'before', 'after'):
        if field in initial:
            page = page.replace(f'<img id="{field}"', f'<img id="{field}" src="{escape(initial[field])}"', 1)
    if 'reference' in initial:
        page = page.replace('id="reference-panel" hidden', 'id="reference-panel"', 1)
    title = f'{initial["split"]} · CARLA {initial["frame"]} 帧'
    page = page.replace('<!-- initial frame -->', escape(title), 1)
    page = page.replace('<a id="curves">', f'<a id="curves" href="{escape(replay["curves"])}">', 1)
    content = json.dumps({**replay, 'frames': rows}, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    output.write_text(page.replace('<!-- replay data -->',
                      f'<script id="replay" type="application/json">{content}</script>'))


def repackage(source, destination):
    replay = REPLAY.search(source.read_text())
    if replay is None:
        raise ValueError(f'The source page has no replay data: {source}')
    data = json.loads(replay.group(1))
    chart = source.parent / Path(data['curves']).name
    destination.mkdir()
    copyfile(chart, destination / chart.name)
    write_viewer(destination / 'index.html', {**data, 'curves': chart.name})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    repackage(args.source, args.destination)

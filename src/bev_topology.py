"""Raster representation and graph decoding for the learned BEV topology."""

import numpy as np


# An undirected edge is stored only at the first endpoint, in one of these directions.
EDGE_OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))


def mirror_labels(labels):
    mirrored = labels[..., ::-1].copy()
    mirrored[[4, 5]] = mirrored[[5, 4]]
    mirrored[2, :, :-1] = mirrored[2, :, 1:]
    mirrored[2, :, -1] = 0
    return mirrored


def decode_topology(probability, thresholds, x_range, y_range):
    size = probability.shape[-1]
    road, centerline, *connections = probability
    road_threshold, node_threshold, edge_threshold = thresholds
    graph = {}
    links = []
    for (forward, right), confidence in zip(EDGE_OFFSETS, connections):
        for row, column in np.argwhere(confidence >= edge_threshold):
            a = (int(row), int(column))
            b = (int(row) + forward, int(column) + right)
            if not (0 <= b[0] < size and 0 <= b[1] < size):
                continue
            if min(centerline[a], centerline[b]) < node_threshold:
                continue
            graph.setdefault(a, set()).add(b)
            graph.setdefault(b, set()).add(a)
            links.append((a, b, round(float(confidence[a]), 3)))

    supported = set()
    seen = set()
    for start in graph:
        if start in seen:
            continue
        component, queue = {start}, [start]
        for cell in queue:
            for neighbor in graph[cell] - component:
                component.add(neighbor)
                queue.append(neighbor)
        seen.update(component)
        if len(component) >= 3:
            supported.update(component)
    index = {cell: i for i, cell in enumerate(sorted(supported))}
    nodes = [[round(x_range[0] + (row + 0.5) * (x_range[1] - x_range[0]) / size, 3),
              round(y_range[0] + (col + 0.5) * (y_range[1] - y_range[0]) / size, 3),
              round(float(centerline[row, col]), 3)] for row, col in index]
    edges = [[index[a], index[b], confidence] for a, b, confidence in links if a in index and b in index]
    return {'source': 'TemporalBEV', 'size': size, 'nodes_xy_confidence': nodes, 'edges': edges,
            'thresholds': {'road': road_threshold, 'node': node_threshold, 'edge': edge_threshold},
            'road_probability': np.rint(road.ravel() * 255).astype(np.uint8).tolist()}

"""Directed lane instances decoded from the established camera/LiDAR TemporalBEV."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from bev_policy import BEV_SIZE, X_RANGE, Y_RANGE, conv


class DirectedLaneHead(nn.Module):
    def __init__(self, queries=64, points=12, spatial_prior=True, endpoint_features=False, marking_detail=False):
        super().__init__()
        self.points = points
        self.config = {'queries': queries, 'points': points, 'spatial_prior': spatial_prior}
        self.decode_thresholds = {'lane_threshold': .5, 'edge_threshold': .5}
        if endpoint_features:
            self.config['endpoint_features'] = True
        self.detail_features = None
        if marking_detail:
            self.config['marking_detail'] = True
            self.detail_features = nn.Sequential(conv(24, 32, 2), nn.Conv2d(32, 48, 1))
            nn.init.zeros_(self.detail_features[-1].weight)
            nn.init.zeros_(self.detail_features[-1].bias)
        self.register_buffer('origin', torch.tensor([X_RANGE[0], Y_RANGE[0]]), persistent=False)
        self.register_buffer('span', torch.tensor([X_RANGE[1] - X_RANGE[0], Y_RANGE[1] - Y_RANGE[0]]), persistent=False)
        side = math.ceil(math.sqrt(queries / 4))
        xx,yy = torch.meshgrid(torch.linspace(.12,.88,side),torch.linspace(.12,.88,side),indexing='ij')
        centers = torch.stack((xx.flatten(),yy.flatten()),dim=-1).repeat_interleave(4,dim=0)[:queries]
        direction = torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]).repeat(side*side,1)[:queries]
        normal = torch.stack((-direction[:,1],direction[:,0]),dim=-1)
        line = centers[:,None]*self.span + self.origin + torch.linspace(-7.,7.,points)[None,:,None]*direction[:,None]
        boundaries = torch.stack((line,line-1.7*normal[:,None],line+1.7*normal[:,None]),dim=1)
        reference = ((boundaries-self.origin)/self.span).clamp(.015,.985).logit()
        self.register_buffer('reference',reference if spatial_prior else torch.zeros_like(reference),persistent=False)
        self.features = nn.Sequential(conv(48, 64), conv(64, 64, 2))
        self.position = nn.Parameter(torch.empty((BEV_SIZE // 2) ** 2, 64).normal_(std=.02))
        self.queries = nn.Embedding(queries, 64)
        layer = nn.TransformerDecoderLayer(64, 4, 128, batch_first=True, dropout=.1)
        self.decoder = nn.TransformerDecoder(layer, 2)
        self.existence = nn.Linear(64, 1)
        self.geometry = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 6 * points))
        self.edge_start = nn.Linear(64, 32)
        self.edge_end = nn.Linear(64, 32)
        self.edge_geometry = nn.Sequential(nn.Linear(2, 24), nn.SiLU(), nn.Linear(24, 1))
        self.edge_endpoints = None
        if endpoint_features:
            self.edge_endpoints = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.edge_endpoints[-1].weight)
            nn.init.zeros_(self.edge_endpoints[-1].bias)

    def forward(self, temporal_bev, detail=None):
        if self.detail_features is not None:
            if detail is None:
                raise ValueError('The directed lane head requires the fine BEV features')
            temporal_bev = temporal_bev + self.detail_features(detail)
        memory = self.features(temporal_bev).flatten(2).transpose(1, 2) + self.position
        tokens = self.decoder(self.queries.weight.expand(len(memory), -1, -1), memory)
        residual = self.geometry(tokens).unflatten(-1, (3, self.points, 2))
        center, left, right = ((residual + self.reference).sigmoid()
                               * self.span + self.origin).unbind(2)
        displacement = (center[:, None, :, 0] - center[:, :, None, -1]) / self.span
        edges = (self.edge_start(tokens) @ self.edge_end(tokens).transpose(1, 2)) / (32 ** .5)
        edges = edges + self.edge_geometry(displacement).squeeze(-1)
        if self.edge_endpoints is not None:
            edges = edges + self.edge_endpoints(self.endpoint_pairs(center)).squeeze(-1)
        return {'tokens': tokens, 'presence': self.existence(tokens).squeeze(-1),
                'center': center, 'left': left, 'right': right,
                'edges': edges}

    @staticmethod
    def endpoint_pairs(center):
        offset = (center[:, None, :, 0] - center[:, :, None, -1]).float() / 6.
        lookback = min(2, center.shape[-2] - 1)
        outgoing = F.normalize((center[:, :, -1] - center[:, :, -1-lookback]).float(), dim=-1, eps=.01)
        incoming = F.normalize((center[:, :, lookback] - center[:, :, 0]).float(), dim=-1, eps=.01)
        source = outgoing[:, :, None].expand_as(offset)
        destination = incoming[:, None, :].expand_as(offset)
        angle = (source * destination).sum(-1, keepdim=True)
        gap = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        return torch.cat((offset, source, destination, angle, gap), dim=-1)

    @classmethod
    def from_checkpoint(cls, checkpoint, *, add_endpoint_features=False, add_marking_detail=False):
        config = {'spatial_prior': False, **checkpoint['config']}
        expanding = []
        for option, prefix, add in (('endpoint_features','edge_endpoints.',add_endpoint_features),
                                    ('marking_detail','detail_features.',add_marking_detail)):
            if add and not config.get(option, False):
                config[option] = True
                expanding.append(prefix)
        head = cls(**config)
        missing, unexpected = head.load_state_dict(checkpoint['state_dict'], strict=not expanding)
        if unexpected or any(not name.startswith(tuple(expanding)) for name in missing):
            raise ValueError('The checkpoint does not match the directed lane head')
        thresholds = checkpoint.get('thresholds', head.decode_thresholds)
        if thresholds.keys() != head.decode_thresholds.keys() or not all(0. < value < 1. for value in thresholds.values()):
            raise ValueError('Invalid lane graph decoding thresholds')
        head.decode_thresholds = dict(thresholds)
        return head

    def decode(self, prediction, batch=0):
        return decode_lane_graph(prediction, batch, **self.decode_thresholds)


def match_lanes(center, presence, truth):
    if len(truth) > len(center):
        raise ValueError(f'Graph target has {len(truth)} lanes for {len(center)} queries')
    # The ordered points encode travel direction, so reversing a lane has a geometric cost.
    distance = torch.linalg.vector_norm(center[:, None] - truth[None], dim=-1).mean(-1)
    cost = distance - .75 * presence.sigmoid()[:, None]
    query, label = linear_sum_assignment(cost.detach().float().cpu().numpy())
    return torch.as_tensor(query, device=center.device), torch.as_tensor(label, device=center.device)


def graph_loss(prediction, targets):
    parts = []
    for batch, truth in enumerate(targets):
        if truth is None:
            continue
        presence = prediction['presence'][batch]
        query, label = match_lanes(prediction['center'][batch], presence, truth['center'])
        exists = torch.zeros_like(presence)
        exists[query] = 1.
        classification = F.binary_cross_entropy_with_logits(presence, exists, reduction='none')
        classification = (classification * torch.where(exists.bool(), 1., .25)).mean()
        geometry = presence.sum() * 0.
        successor = geometry
        if query.numel():
            geometry = F.smooth_l1_loss(prediction['center'][batch, query], truth['center'][label], beta=.5)
            for side in ('left', 'right'):
                geometry = geometry + .25 * F.smooth_l1_loss(prediction[side][batch, query], truth[side][label], beta=.5)
            known = truth['known'][label[:, None], label[None, :]]
            known_edges = truth['edges'][label[:, None], label[None, :]][known]
            logits = prediction['edges'][batch, query[:, None], query[None, :]][known]
            if known_edges.numel():
                cost = F.binary_cross_entropy_with_logits(logits, known_edges, reduction='none')
                confidence = torch.where(known_edges.bool(), logits.sigmoid(), (-logits).sigmoid())
                # Normalize each class independently so sparse successors retain a useful gradient.
                positive = known_edges.bool()
                negative = ~positive
                focal = (1. - confidence).square() * cost
                successor = .5 * ((focal * positive).sum() / positive.sum().clamp_min(1)
                                   + (focal * negative).sum() / negative.sum().clamp_min(1))
        parts.append(torch.stack((classification, geometry, successor)))
    return torch.stack(parts).mean(0) if parts else prediction['presence'].sum().expand(3) * 0.


def batched_graph_loss(prediction, geometry, known, edges, lane_counts, annotated, *, focus_connections=False):
    """Match a padded batch with one transfer to the CPU assignment solver."""
    presence = prediction['presence'].float()
    centers = prediction['center'].float()
    valid_mask = torch.arange(geometry.shape[1], device=presence.device)[None, :] < lane_counts[:, None]
    distances = torch.linalg.vector_norm(centers[:, :, None] - geometry[:, None, :, 0], dim=-1)
    cost = distances.mean(-1)
    if focus_connections:
        cost = cost + .12 * (distances[..., 0] + distances[..., -1])
    cost = (cost - .75 * presence.sigmoid()[:, :, None]).detach().cpu().numpy()
    counts = lane_counts.cpu().numpy()
    matches = np.zeros((len(cost), geometry.shape[1]), dtype=np.int64)
    for batch, count in enumerate(counts):
        selected, labels = linear_sum_assignment(cost[batch, :, :count])
        matches[batch, labels] = selected
    query = torch.as_tensor(matches, device=presence.device)
    batch = torch.arange(len(presence), device=presence.device)[:, None]
    existence = torch.zeros_like(presence).scatter_add_(1, query, valid_mask.to(presence.dtype))
    classification = F.binary_cross_entropy_with_logits(presence, existence, reduction='none')
    classification = (classification * torch.where(existence.bool(), 1., .25)).mean(-1)

    geometry_loss = torch.zeros_like(classification)
    for index, side in enumerate(('center', 'left', 'right')):
        predicted = prediction[side][batch, query].float()
        point_error = F.smooth_l1_loss(predicted, geometry[:, :, index], beta=.5, reduction='none')
        error = point_error.mean((-1, -2))
        if focus_connections and index == 0:
            error = error + .25 * (point_error[..., 0, :] + point_error[..., -1, :]).mean(-1)
        geometry_loss += (1. if index == 0 else .25) * (error * valid_mask).sum(-1) / lane_counts.clamp_min(1)

    edge_logits = prediction['edges'][batch[:, :, None], query[:, :, None], query[:, None, :]].float()
    known = known & valid_mask[:, :, None] & valid_mask[:, None, :]
    positive, negative = edges & known, ~edges & known
    cost = F.binary_cross_entropy_with_logits(edge_logits, edges.float(), reduction='none')
    confidence = torch.where(edges, edge_logits.sigmoid(), (-edge_logits).sigmoid())
    focal = (1. - confidence).square() * cost
    successor = .5 * ((focal * positive).sum((1,2)) / positive.sum((1,2)).clamp_min(1)
                       + (focal * negative).sum((1,2)) / negative.sum((1,2)).clamp_min(1))
    if focus_connections:
        strongest_negative = edge_logits.masked_fill(~negative, -torch.inf).amax(-1, keepdim=True)
        pairs = positive & negative.any(-1, keepdim=True)
        margin = F.softplus(1. + strongest_negative - edge_logits)
        successor = successor + .35 * (margin * pairs).sum((1,2)) / pairs.sum((1,2)).clamp_min(1)
    return (torch.stack((classification, geometry_loss, successor)) * annotated).sum(-1) / annotated.sum().clamp_min(1)


def decode_lane_graph(prediction, batch=0, *, lane_threshold=.5, edge_threshold=.5):
    confidence = prediction['presence'][batch].sigmoid().detach().cpu()
    selected = torch.where(confidence >= lane_threshold)[0]
    ids = selected.tolist()
    geometry = {key: prediction[key][batch].detach().cpu()[selected].tolist() for key in ('center', 'left', 'right')}
    lanes = [{'id': query, 'confidence': score, **{key: values[index] for key,values in geometry.items()}}
             for index, (query, score) in enumerate(zip(ids, confidence[selected].tolist(), strict=True))]
    scores = prediction['edges'][batch].sigmoid().detach().cpu()
    scores = scores[selected[:, None], selected[None, :]]
    matched = (scores >= edge_threshold).fill_diagonal_(False)
    successors = [{'from': ids[start], 'to': ids[end], 'confidence': score}
                  for (start,end), score in zip(matched.nonzero().tolist(), scores[matched].tolist(), strict=True)]
    return {'coordinate_frame': 'ego', 'units': 'm', 'lanes': lanes, 'successors': successors}

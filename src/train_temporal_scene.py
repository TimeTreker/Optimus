"""Joint training of a perception-only TemporalBEV checkpoint on Town15."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from freespace_head import FREE, OCCUPIED, OUTSIDE_ROAD, freespace_loss
from lane_graph import batched_graph_loss
from lane_graph_metrics import LaneGraphMetrics
from temporal_scene import SceneModel
from town15_element_targets import GEOMETRIES
from town15_fit_cache import atomic_json
from town15_scene_targets import arguments, digest, read, EGO_FILTER
from traffic_vectors import (traffic_loss, MAX_OFFSET_M, vector_record, SIZE, MARKING_SEMANTICS,
                             marking_region_loss)
from train_bev_vectors import metrics
from bev_policy import plane
from train_freespace import accumulate, summarize
from train_town15_elements import style_loss
from train_town15_full_fit import CachedFrames, center_targets, VectorTotals


def weights(path):
    return torch.load(path, map_location='cpu', weights_only=True)


class SceneBatches:
    def __init__(self, args):
        directory = args.output/'labels-v2'
        self.split = read(directory/'split.json')
        if self.split.get('ego_filter') != EGO_FILTER:
            raise ValueError('Uncorrected self-returns in training split')
        self.cache = CachedFrames(args.cache)
        self.kinds, self.shapes = self.cache.kinds, self.cache.shapes
        self.labels = {p.stem:np.load(p, mmap_mode='r') for p in directory.glob('*.npy')}
        self.fit = np.flatnonzero(self.labels['supported'][:self.split['training']])
        self.validation = np.arange(self.split['training'], len(self.labels['index']))
        self.validation = self.validation[self.labels['supported'][self.validation]]
        routes = self.cache.arrays['route'][self.labels['index']]
        if (np.intersect1d(routes[self.fit], routes[self.validation]).size
                or not len(self.validation) or self.split['checkpoint'] != digest(args.checkpoint)):
            raise ValueError('Invalid training and validation split or incompatible model')
        self.device = args.device
        self.size = args.batch_size
        self.extra = {}
        self.extra_ids = np.empty(0,dtype=np.int64)
        if args.extended:
            out = args.output/'extra'
            manifest = read(out/'complete.json')
            inventory = read(args.output/'inventory.json')
            if (manifest['identity']['checkpoint'] != self.split['checkpoint']
                    or manifest['identity'].get('ego_filter') != EGO_FILTER
                    or manifest['identity']['inventory'] != digest(args.output/'inventory.json')
                    or manifest['identity']['smoke'] or inventory['expert_train'] != self.split['training']):
                raise ValueError('Unverified training source')
            self.extra = {p.stem:np.load(p,mmap_mode='r') for p in out.glob('*.npy')}
            self.extra_ids = np.flatnonzero(self.extra['supported'])
            if len(self.extra_ids) != manifest['supported'] or len(self.extra_ids)+len(self.fit) < inventory['target']*.995:
                raise ValueError('Insufficient unique valid capture times')
            self.split.update(extra=manifest, training_total=len(self.extra_ids)+len(self.fit),
                              capture_routes=len(inventory['routes']), validation_total=len(self.validation))

    def shuffled_batches(self, epoch):
        rng = np.random.default_rng(351+epoch)
        if not self.extra:
            yield from self.batches(rng.permutation(self.fit))
            return
        # Each block of nearby timestamps fits the page cache. Visit every timestamp once.
        blocks = [(extra,ids[i:i+4096]) for extra,ids in ((False,self.fit),(True,self.extra_ids))
                  for i in range(0,len(ids),4096)]
        rng.shuffle(blocks)
        for extra,ids in blocks:
            yield from self.batches(rng.permutation(ids), extra=extra)

    def batches(self, indices, *, extra=False):
        cache = self.cache
        arrays = self.extra if extra else cache.arrays
        def tensor(key, ids):
            return torch.from_numpy(arrays[key][ids]).to(self.device,non_blocking=True)
        for start in range(0, len(indices), self.size):
            take = np.sort(indices[start:start+self.size])
            ids = take if extra else self.labels['index'][take]
            pair = np.stack((arrays['previous'][ids], ids), axis=1)
            data = {k:tensor(k,pair).float() for k in ('bev','detail')}
            data.update({k:tensor(k,ids) for k in
                        ('motion','lane_count','lane_geometry','lane_links','cells','points','styles')})
            labels = arrays if extra else self.labels
            data.update({k:torch.from_numpy(labels[k][take]).to(self.device) for k in self.labels if k != 'index'})
            stop = self.kinds.index('stop_line')
            data['cells'][:,stop] = data['paint_cells']
            data['points'][:,stop,:,:2] = data['paint_points']
            yield ids, data


def forward(model, batch):
    shared, detail = model.encoder.align_bev_history(batch['bev'], batch['detail'], batch['motion'],
                                                     use_odometry_prior=model.prior)
    return model.decode(shared, detail, batch['returns'].float())


def masked_bce(logit, truth, positive):
    valid = truth != 255
    targets = truth.masked_fill(~valid, 0).float()
    error = F.binary_cross_entropy_with_logits(logit.float(), targets, pos_weight=logit.new_tensor(positive).float(),
                                                reduction='none')
    return (error * valid).sum() / valid.sum().clamp_min(1)


def scene_losses(outputs, batch, kinds, shapes, *, vector_head=None):
    traffic = outputs['traffic']
    raw = {key:traffic['vectors'][key].float() for key in kinds}
    cells = batch['cells']
    centers = center_targets(cells)
    known = torch.ones_like(centers, dtype=torch.bool)
    paint = kinds.index('stop_line')
    # Unknown paint regions must never be treated as verified negatives.
    known[:,paint] = F.max_pool2d(centers[:,paint:paint+1], 9, 1, 4)[:,0] > 0
    vectors = traffic_loss(raw, centers, cells, batch['points'], kinds, known=known,
                           balance_confidence=True, strict_centers=True, shapes=shapes,
                           geometries=GEOMETRIES, geometry_weight=12.,
                           fine_geometry=MARKING_SEMANTICS if vector_head else ())
    vectors = vectors + .3 * style_loss(raw, cells, batch['styles'], kinds, shapes=shapes)
    if vector_head is not None and traffic['markings'] is not None:
        vectors = vectors + .25*marking_region_loss(traffic['markings'].float(),cells,batch['points'],
                                                    kinds,shapes,vector_head.centers)
    if vector_head is not None and 'stop_slow_marking' in kinds:
        # Keep the geometry tolerance around a true text anchor. Focus on confident, distant false peaks.
        index = kinds.index('stop_slow_marking')
        far = F.max_pool2d(centers[:,index:index+1],3,1,1)[:,0] == 0
        negatives = F.softplus(raw['stop_slow_marking'][:,0])*far
        vectors = vectors + .04*negatives.flatten(1).topk(3,dim=1).values.mean()
    links = batch['lane_links']
    count = batch['lane_count']
    presence, geometry, successor = batched_graph_loss(traffic['lanes'], batch['lane_geometry'].float(),
        links[:,0], links[:,1], count, torch.ones_like(count, dtype=torch.bool), focus_connections=True)
    layout = masked_bce(traffic['topology'], batch['topology'], [[ [v] ] for v in (1., 3., 6., 6., 8., 8.)])
    state = batch['state'].long()
    space = freespace_loss(outputs['space'], outputs['surface'], state, batch['road'],
                           outputs['space'].new_tensor([1., 2., 5., 1.5]).float())
    occupancy = state.masked_fill(state == OUTSIDE_ROAD, FREE)
    occ = F.cross_entropy(outputs['occupancy'].float(), occupancy, weight=space.new_tensor([1., 1.5, 6.]))
    future = masked_bce(outputs['future_1s'], batch['future'], 5.)
    divider = masked_bce(outputs['virtual_divider'], batch['divider'], 12.)
    return dict(vectors=vectors, graph=.3*(presence+geometry+2.*successor), topology=layout,
                free=space, occupancy=occ, future=future, virtual=divider)


def binary_counts(prediction, target):
    valid = target != 255
    positive = target == 1
    return torch.stack(((prediction & positive).sum(), (prediction & valid).sum(), positive.sum()))


class SceneScores:
    def __init__(self, kinds, cuts):
        self.graph = LaneGraphMetrics()
        self.vectors = VectorTotals([kind for kind in kinds if kind != 'stop_line'], cuts)
        self.cells = np.zeros((4, 4), dtype=np.int64)
        self.surfaces = np.zeros((1, 2), dtype=np.int64)
        self.counts = {}
        self.paint_hits = self.paint_labels = 0
        self.centers = torch.stack(plane(SIZE),-1).reshape(-1,2).numpy()

    def paint(self, objects, batch, cuts):
        cells = batch['paint_cells'].cpu().numpy()
        offsets = batch['paint_points'].float().cpu().numpy()
        truth = [[vector_record('stop_line', (points*MAX_OFFSET_M+self.centers[cell]).tolist())
                  for cell,points in zip(ids,xy) if cell >= 0] for ids,xy in zip(cells,offsets)]
        scores,_ = metrics(objects,truth,cuts,kinds=('stop_line',),match_m=.5)
        self.paint_hits += scores['stop_line']['matched']
        self.paint_labels += scores['stop_line']['targets']

    def update(self, outputs, batch):
        counts, roads = accumulate(outputs['space'], outputs['surface'], batch['state'], batch['road'])
        self.cells += counts
        self.surfaces += roads
        topology = outputs['traffic']['topology'].float().sigmoid()
        estimates = {
            'road': (topology[:,0] >= .35, batch['topology'][:,0]),
            'node': (topology[:,1] >= .35, batch['topology'][:,1]),
            'adjacency': (topology[:,2:] >= .4, batch['topology'][:,2:]),
            'occupied': (outputs['occupancy'].argmax(1) == OCCUPIED, batch['state'] == OCCUPIED),
            'future_1s': (outputs['future_1s'] >= 0, batch['future']),
            'virtual_divider': (outputs['virtual_divider'] >= 0, batch['divider'])}
        for key, (estimate, label) in estimates.items():
            self.counts[key] = self.counts.get(key, 0) + binary_counts(estimate, label)

    def summary(self):
        result = dict(graph=self.graph.report(), vectors=self.vectors.report(),
                      space=summarize(self.cells, self.surfaces))
        result['painted_stop'] = dict(matched=self.paint_hits, targets=self.paint_labels,
            positive_recall=self.paint_hits/self.paint_labels if self.paint_labels else None)
        for key, values in self.counts.items():
            hits, guesses, truth = values.tolist()
            result[key] = dict(hits=hits, positives=truth, predictions=guesses,
                               f1=2*hits/max(1, guesses+truth), iou=hits/max(1, guesses+truth-hits))
        return result


def decode(model, outputs, cuts):
    values = outputs['traffic']
    raw = {k:values['vectors'][k].float() for k in cuts}
    objects = model.traffic.vector.decode(raw, cuts)
    graph = {k:v.float().cpu() for k,v in values['lanes'].items() if k != 'tokens'}
    return objects, [model.traffic.graph.decode(graph, i) for i in range(len(objects))]


@torch.inference_mode()
def validate(model, dataset, cuts, indices):
    model.eval()
    scores = SceneScores(dataset.kinds, cuts)
    with dataset.cache.reference_path.open('rb') as stream:
        for ids, batch in dataset.batches(indices):
            outputs = forward(model, batch)
            scores.update(outputs, batch)
            objects, graphs = decode(model, outputs, cuts)
            scores.paint(objects, batch, cuts)
            scores.vectors.update(objects, dataset.cache.references(ids, stream))
            for index, graph in zip(ids, graphs, strict=True):
                scores.graph.update(graph, dataset.cache.graph_at(index))
    return scores.summary()


def selection(result):
    return np.mean([result['graph']['successor_f1'] or 0., result['graph']['lane_recall'] or 0.,
                    result['vectors']['macro_f1'], result['space']['classes']['free']['iou'],
                    result['occupied']['iou'], result['road']['iou'], result['node']['f1'],
                    result['adjacency']['f1'], result['future_1s']['iou'], result['virtual_divider']['f1']]).item()


def regression(result, initial):
    """Prefer a balanced model. An unfinished candidate never replaces an existing release."""
    return {'vector_f1_drop':initial['vectors']['macro_f1'] - result['vectors']['macro_f1'],
            'successor_f1_drop':initial['graph']['successor_f1'] - result['graph']['successor_f1']}


def build(args):
    policy = weights(args.checkpoint)
    space = weights(args.head)
    if space['base_sha256'] != digest(args.prior_policy):
        raise ValueError('Free-space weights differ from the specified source')
    prior = weights(args.prior_policy)
    for key, tensor in policy['state_dict'].items():
        if key.startswith(('image.', 'camera_lift.', 'fuse.')) and not torch.equal(tensor, prior['state_dict'][key]):
            raise ValueError(f'Different spatial initialization: {key}')
    model = SceneModel(policy, space)
    cuts = policy['traffic_vectors']['thresholds']
    return model, {k:cuts[k] for k in policy['traffic_vectors']['heads'][0]['supervised_classes']}


def optimizer_for(model, extended=False):
    groups = []
    for modules, rate in (
        ([model.encoder.history_match], .000004 if extended else .000025),
        ([model.traffic.vector, model.traffic.graph], .000008 if extended else .000025),
        ([model.traffic.fusion], .000035 if extended else .00035),
        ([model.traffic.raster, model.space], .00035),
        ([model.space_residual, model.fine, model.occupancy, model.forecast, model.virtual_divider], .002)):
        groups.append({'params':[p for m in modules for p in m.parameters() if p.requires_grad], 'lr':rate})
    return torch.optim.AdamW(groups, weight_decay=.0001)


def train(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(912)
    dataset = SceneBatches(args)
    model, cuts = build(args)
    model.to(args.device)
    protected = args.extended or args.protect_traffic
    optimizer = optimizer_for(model,protected)
    start = 1
    output = args.output/('warmup' if args.warmup else 'fit')
    output.mkdir(exist_ok=True)
    progress = output/'resume.pt'
    report = dict(split=dataset.split, thresholds=cuts, epochs_limit=args.epochs, history=[],
                  criteria='mean of ten validation metrics, no driving tasks', device=args.device)
    if progress.exists():
        state = weights(progress)
        if state['report']['split'] != dataset.split:
            raise ValueError('Resume requires identical training samples')
        model.load_state_dict(state['model'])
        saved = state['optimizer']
        # Older CPU pilots trained the three modules as one AdamW group.
        if len(saved['param_groups']) == 4:
            group = saved['param_groups'][2]
            cut = len(optimizer.param_groups[2]['params'])
            saved['param_groups'][2:3] = [dict(group,params=group['params'][:cut]),dict(group,params=group['params'][cut:])]
        optimizer.load_state_dict(saved)
        report = state['report']
        start = report['history'][-1]['epoch'] + 1
        torch.set_rng_state(state['rng'])
    else:
        print('Evaluating the initial scene heads', flush=True)
        report['initial'] = validate(model, dataset, cuts, dataset.validation)
        if args.extended and (args.output/'warmup'/'report.json').is_file():
            warm = read(args.output/'warmup'/'report.json')
            if (warm['selected_retained'] and warm['split']['checkpoint'] == dataset.split['checkpoint']
                    and warm['split']['ego_filter'] == EGO_FILTER and warm['best_score'] > selection(report['initial'])
                    and warm['split']['training_routes'] == dataset.split['training_routes']
                    and warm['split']['validation_routes'] == dataset.split['validation_routes']):
                state = weights(args.output/'warmup'/'best.pt')
                model.load_state_dict(state['model'])
                report['initialization'] = dict(warmup_epoch=state['epoch'],frames=warm['split']['training'])
        atomic_json(output/'progress.json', report)
    for epoch in range(start, args.epochs + 1):
        if epoch-1-report.get('selected_epoch',epoch) >= args.patience:
            break
        began = time.monotonic()
        model.train()
        model.encoder.eval()
        model.encoder.history_match.train()
        totals = {}
        seen = 0
        for step, (ids, batch) in enumerate(dataset.shuffled_batches(epoch)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device, dtype=torch.bfloat16):
                predictions = forward(model, batch)
            losses = scene_losses(predictions, batch, dataset.kinds, dataset.shapes,
                                  vector_head=model.traffic.vector if protected else None)
            loss = sum(losses.values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            optimizer.step()
            for k, value in losses.items():
                totals[k] = totals.get(k, 0.) + value.detach().item()*len(ids)
            seen += len(ids)
            if step % 40 == 0:
                status = dict(epoch=epoch,batch=step,frames=seen,elapsed=round(time.monotonic()-began,2),loss=loss.item())
                atomic_json(output/'batch.json',status)
                print(json.dumps(status),flush=True)
        if seen != len(dataset.fit) + len(dataset.extra_ids):
            raise ValueError('Incomplete epoch')
        selected_cuts = dict(cuts)
        calibration = {}
        if args.extended:
            from calibrate_scene_text import estimate, KIND
            cutoff, table = estimate(model,dataset,cuts[KIND])
            selected_cuts[KIND] = cutoff
            calibration = dict(kind=KIND, training_frames=8192, threshold=cutoff,
                               before=table[cuts[KIND]], after=table[cutoff])
        scores = validate(model, dataset, selected_cuts, dataset.validation)
        score = selection(scores)
        drift = regression(scores,report['initial'])
        retained = bool(max(drift.values()) <= .01)
        report['history'].append(dict(epoch=epoch, seconds=time.monotonic()-began, validation=scores,
                                      score=score, frames=seen, regression=drift, within_one_point=retained,
                                      calibration=calibration,
                                      loss={k:v/seen for k,v in totals.items()}))
        rank = (retained,score) if protected else (True,score)
        if rank > (report.get('selected_retained',False), report.get('best_score',-1.)):
            report.update(best_score=score, selected_epoch=epoch,selected_retained=rank[0])
            torch.save(dict(model=model.state_dict(), epoch=epoch, thresholds=selected_cuts, split=dataset.split),
                       output/'best.tmp')
            (output/'best.tmp').replace(output/'best.pt')
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), report=report,
                        rng=torch.get_rng_state()), output/'resume.tmp')
        (output/'resume.tmp').replace(progress)
        atomic_json(output/'progress.json', report)
        print('epoch', epoch, 'validation', score, 'best', report['selected_epoch'], flush=True)
        if epoch - report['selected_epoch'] >= args.patience:
            break
    atomic_json(output/'report.json', report)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--epochs', type=int, default=500, choices=range(1,501), metavar='1..500')
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--extended',action='store_true')
    parser.add_argument('--warmup',action='store_true')
    parser.add_argument('--protect-traffic',action='store_true')
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    options = parser.parse_args()
    if options.warmup and options.extended:
        parser.error('Warm-up must precede extended training')
    train(options)

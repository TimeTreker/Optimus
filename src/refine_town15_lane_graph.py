"""Refine directed lane connections with fine BEV cues and a frozen vector head."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
import time

import numpy as np
import torch

from calibrate_town15_lane_graph import select, sweep_graph
from lane_graph import DirectedLaneHead, batched_graph_loss
from train_town15_full_fit import CachedFrames, atomic_json, batches, configure_model, evaluate, fused_batch, replay_indices, warm_start


def save(path, checkpoint):
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def best_operating_point(rows, baseline, *, lane_precision_tolerance=0.):
    default = {'lane_threshold':.5, 'edge_threshold':.5}
    ordinary = next(row for row in rows if row['thresholds'] == default)
    return select(rows, baseline, lane_precision_tolerance=lane_precision_tolerance) or ordinary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache','before','warm-start','output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--warm-graph', type=Path, help='Initialize the connection head from a prior graph refinement')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=96)
    parser.add_argument('--stable-geometry', action='store_true', help='Reduce changes to the existing lane geometry')
    if (args := parser.parse_args()).epochs < 1 or args.batch_size < 1:
        parser.error('Use positive epoch and batch counts')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(4626)
    dataset = CachedFrames(args.cache)
    baseline_checkpoint = torch.load(args.before,map_location='cpu',weights_only=True)
    initial = warm_start(args.warm_start, baseline_checkpoint)
    if initial['use_odometry_prior'] != baseline_checkpoint['use_odometry_prior']:
        raise ValueError('Expected the same odometry input for the comparison')
    frames = replay_indices(dataset, args.before.parent/'viewer-frames.jsonl')
    args.output.mkdir(exist_ok=False)
    model, vector_head, source_graph = configure_model(initial,args.device)
    model.requires_grad_(False).eval()
    vector_head.requires_grad_(False).eval()
    source = initial if args.warm_graph is None else warm_start(args.warm_graph,baseline_checkpoint)
    if args.warm_graph is not None:
        source_graph = DirectedLaneHead.from_checkpoint(source['directed_lane_graph']).to(args.device)
    graph = DirectedLaneHead.from_checkpoint(source['directed_lane_graph'], add_endpoint_features=True,
                                             add_marking_detail=True).to(args.device).eval()
    starting_epoch = max(initial['epoch'], source['epoch'])
    prior = initial['use_odometry_prior']
    baseline_model, baseline_vector, baseline_graph = configure_model(baseline_checkpoint,args.device)
    default = {'lane_threshold':.5, 'edge_threshold':.5}
    tolerance = .02 if args.stable_geometry else 0.
    source_rows = sweep_graph(baseline_model, baseline_graph, dataset, args, prior)
    baseline = next(row for row in source_rows if row['thresholds'] == default)
    baseline_calibrated = best_operating_point(source_rows, baseline, lane_precision_tolerance=tolerance)
    del baseline_model, baseline_vector, baseline_graph
    initial_rows = sweep_graph(model, source_graph, dataset, args, prior)
    starting = best_operating_point(initial_rows, baseline, lane_precision_tolerance=tolerance)
    # The residual starts at zero so it can be integrated without changing the starting map predictions.
    initial_selected = best_operating_point(sweep_graph(model, graph, dataset, args, prior), baseline,
                                            lane_precision_tolerance=tolerance)
    if initial_selected != starting:
        raise ValueError('Enabling fine BEV features changed the starting lane predictions')
    del source_graph
    print(json.dumps({'source_epoch':baseline_checkpoint['epoch'],'map_epoch':initial['epoch'],'graph_start_epoch':source['epoch'],
                      'training_frames':dataset.frames,'camera_replay_frames':len(frames),
                      'source_graph':baseline,'source_calibrated_graph':baseline_calibrated,
                      'starting_graph':starting, 'stable_geometry':args.stable_geometry}),flush=True)
    if args.stable_geometry:
        existing = [parameter for name,parameter in graph.named_parameters() if not name.startswith('detail_features.')]
        groups = [{'params':existing, 'lr':.00012}, {'params':graph.detail_features.parameters(), 'lr':.00045}]
    else:
        groups = [{'params':graph.parameters(), 'lr':.00038}]
    optimizer = torch.optim.AdamW(groups, weight_decay=.0001)
    junctions = np.flatnonzero(dataset.arrays['junction'].any(axis=1))
    history, best, best_epoch = [], starting, starting_epoch

    def checkpoint(epoch, head, operating_point):
        return {**initial, 'epoch':epoch, 'directed_lane_graph':{'config':head.config,
                  'thresholds':operating_point['thresholds'],
                  'state_dict':{key:value.detach().cpu() for key,value in head.state_dict().items()}}}

    save(args.output/'policy.pt',checkpoint(best_epoch,graph,best))
    for step_epoch in range(args.epochs):
        epoch = int(starting_epoch + 1 + step_epoch)
        graph.train(not args.stable_geometry)
        rng = np.random.default_rng(20261208 + epoch)
        samples = np.arange(dataset.frames)
        if len(junctions):
            selected = rng.choice(junctions, size=min(8192, len(junctions)), replace=False)
            samples = np.concatenate((samples,selected))
        samples = rng.permutation(samples)
        running, processed = 0., 0
        begin = time.monotonic()
        for step, (indices, batch) in enumerate(batches(dataset,samples,args,model)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device=='cuda'):
                with torch.no_grad():
                    shared, detail = fused_batch(model,batch,prior)
                links = batch['lane_links']
                output = graph(shared, detail)
                presence, geometry, edges = batched_graph_loss(output,batch['lane_geometry'].float(),links[:,0],links[:,1],
                                                                batch['lane_count'],batch['annotated'],
                                                                focus_connections=not args.stable_geometry).unbind()
                loss = (presence + 1.5*geometry + 2.*edges if args.stable_geometry else presence + 2.25*geometry + 1.8*edges)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite graph-only training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(graph.parameters(), 5.)
            optimizer.step()
            running += float(loss.detach())*len(indices)
            processed += len(indices)
            if step % 160 == 0:
                print(json.dumps({'epoch':epoch, 'examples':processed,'total':len(samples),
                                  'loss':running/processed, 'fps':round(processed/(time.monotonic()-begin),1)}),flush=True)
        evaluations = sweep_graph(model,graph,dataset,args,prior)
        score = best_operating_point(evaluations,baseline,lane_precision_tolerance=tolerance)
        ordinary = next(row for row in evaluations if row['thresholds'] == default)
        if score['successor_f1'] > best['successor_f1']:
            best, best_epoch = score, epoch
            save(args.output/'policy.pt',checkpoint(epoch,graph,score))
        save(args.output/'latest-policy.pt',checkpoint(epoch,graph,score))
        history.append({'epoch':epoch,'trained_unique_frames':dataset.frames,'examples':len(samples),
                        'graph_monitor':score,'graph_default_thresholds':ordinary,'mean_loss':running/processed})
        atomic_json(args.output/'progress.json',{'best_epoch':best_epoch,'history':history})
        print(json.dumps({'completed_epoch':epoch,'best_epoch':best_epoch,'graph_monitor':score,
                          'graph_default_thresholds':ordinary}),flush=True)

    final_checkpoint = torch.load(args.output/'policy.pt',map_location='cpu',weights_only=True)
    final_graph = DirectedLaneHead.from_checkpoint(final_checkpoint['directed_lane_graph']).to(args.device)
    thresholds = {kind:initial['traffic_vectors']['thresholds'][kind] for kind in dataset.kinds}
    models = model, vector_head, final_graph
    full = evaluate(dataset,models,np.arange(dataset.frames),thresholds,args,prior,calibrate=False,
                    compare_default_graph=True)
    report = {'training_only':True,'routes':dataset.manifest['routes'],'frames':dataset.frames,
              'map_labeled_frames':len(dataset.annotated_frames),'source_epoch':baseline_checkpoint['epoch'],
              'map_epoch':initial['epoch'],'graph_start_epoch':source['epoch'],
              'selected_epoch':best_epoch,'epochs_completed':history[-1]['epoch'],
              'source_graph_monitor':baseline,'source_calibrated_graph_monitor':baseline_calibrated,
              'starting_graph_monitor':starting,'selected_graph_monitor':best,'history':history,
              'all_training_frames':full,'marking_semantics':initial['traffic_vectors']['heads'][0].get('marking_semantics',False),
              'stable_geometry':args.stable_geometry, 'lane_precision_tolerance':tolerance}
    atomic_json(args.output/'report.json',report)
    with (args.output/'viewer-frames.jsonl').open('x') as stream:
        evaluate(dataset,models,frames,thresholds,args,prior,calibrate=False,export=stream)
    copyfile(args.before.parent/'viewer-frames.jsonl',args.output/'viewer-baseline.jsonl')
    print(json.dumps({'run_complete':True,'map_epoch':initial['epoch'],'graph_epoch':best_epoch,
                      'full_map_f1':full['map']['macro_f1'],
                      'full_successor_f1':full['directed_lane_graph']['successor_f1']}),flush=True)


if __name__ == '__main__':
    main()

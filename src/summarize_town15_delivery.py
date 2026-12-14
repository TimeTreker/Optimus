"""Report physical network coverage and independent closed-loop driving results."""

import argparse
import json
from pathlib import Path


def summarize(directory, map_path=None):
    history = sorted(directory.glob('coverage-*-report.json'),key=lambda p:int(p.name.split('-')[1]))
    coverage = json.loads(history[-1].read_text())
    training_path = directory/'policy/report.json'
    training = json.loads(training_path.read_text()) if training_path.is_file() else None
    lane_targets = None
    road_targets = None
    if map_path is not None and any(directory.glob('closed-loop-*.graph.jsonl')):
        from lane_graph_metrics import LaneGraphMetrics
        from lane_graph_targets import LaneGraphTargets

        lane_targets = LaneGraphTargets(map_path,coverage=coverage)
        if lane_targets.map_sha256 != coverage['map_sha256']:
            raise ValueError('Closed-loop graph scoring expects the original Town15 map')
    routes = {}
    for number in ('06','07'):
        path = directory/f'closed-loop-{number}.json'
        if not path.is_file():
            routes[number] = {'result':'missing','passed':False}
            continue
        item=json.loads(path.read_text())
        scene = item['scene']
        passed = (item['result']=='complete' and not item['collisions'] and item['model_control_ticks']>0
                  and (number!='06' or (scene.get('yield_observed',False) and scene.get('learned_braking_ticks',0)>0)))
        routes[number]={**item,'passed':passed}
        graph_path = directory/f'closed-loop-{number}.graph.jsonl'
        if lane_targets is not None and graph_path.is_file():
            stats = LaneGraphMetrics()
            estimates, labels = [], []
            with graph_path.open() as source:
                for line in source:
                    record = json.loads(line)
                    stats.update(record['graph'],lane_targets(record['pose']))
                    if 'road_elements' in record:
                        if road_targets is None:
                            from export_road_context import RoadContext
                            from town15_element_targets import Town15ElementTargets

                            road_targets = Town15ElementTargets(RoadContext(map_path.read_text()),coverage=coverage)
                        estimates.append(record['road_elements'])
                        labels.append(road_targets.frame({'label_pose':record['pose']}))
            routes[number]['directed_lane_graph'] = stats.report()
            if estimates:
                from town15_element_targets import STYLED
                from train_bev_vectors import metrics

                thresholds = item['road_element_thresholds']
                scores,_ = metrics(estimates,labels,thresholds,kinds=tuple(thresholds),match_m=.5,style_kinds=STYLED)
                routes[number]['road_elements'] = {'frames':len(estimates),'match_m':.5,'classes':scores}
    result={'coverage_complete':coverage['complete_coverage'],'coverage_file':history[-1].name,
            'trained':training is not None,'held_out_routes':routes}
    result['qualified']=result['coverage_complete'] and result['trained'] and all(x['passed'] for x in routes.values())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--map',type=Path)
    args=parser.parse_args()
    final=summarize(args.run,args.map)
    with (args.run/'qualification.json').open('x') as stream:
        json.dump(final,stream,indent=2,allow_nan=False)
    print(json.dumps({'qualified':final['qualified'],'coverage_complete':final['coverage_complete'],
                      'held_out':{k:v['result'] for k,v in final['held_out_routes'].items()}}),flush=True)

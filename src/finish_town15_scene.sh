#!/usr/bin/env bash
# All inference and artifact construction are CPU-only Docker operations.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
archive=/mnt/DATA/optimus-town15
out=$archive/town15-scene-500k-20261212-a
mode=${1:-final}
[[ $mode == final || $mode == preview ]]
test -s "$out/fit/best.pt"
if [[ $mode == final ]]; then
    test -s "$out/fit/report.json"
    test -s "$out/pixels/report.json"
    test -s "$out/pixels/best.pt"
fi
exec 8>>"$out/finish.lock"
flock -n 8 || { echo 'Already reviewing the selected checkpoint.'; exit 75; }
exec > >(tee -a "$out/review.log") 2>&1
viewer=/home/chromie/.codex/visualizations/2026/11/28/01a221eb-5d87-7641-aa48-131431d9e3fe/town15-continuation-TQXa9M-browser/town15-scene-500k
mkdir -p "$viewer"
base=/data/bev-semantic-sites-v2
scale=$base/town15-scale
oper=$scale/operating-e2e
full=$oper/full-town15-fit-rmDauu
args=(--checkpoint "$oper/town15-driving-overfit-EJ2ZUo/scene-speed/policy.pt"
      --cache-policy "$oper/train-overfit-p8FyXf/fit/policy.pt" --head "$full/joint-freespace-iyTt8L/fit/freespace.pt"
      --prior-policy "$full/joint-freespace-iyTt8L/fit/policy.pt" --split "$full/freespace-jLz97N/fit/split.json"
      --paint "$scale/paint-and-routes-1bZ6do" --map /data/bev-v1/maps/Town15.xodr
      --coverage "$oper/20261205T115901Z/coverage-37-report.json"
      --sites "$base/test" --cache /cache --recordings /experts --output /out)
job=(docker run --name optimus-scene-cpu-review --init --rm --pull never --network none --cpus 12
     --user "$(id -u):$(id -g)" --entrypoint python3 -e PYTHONDONTWRITEBYTECODE=1
     -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1
     -v "$repo/data:/data:ro" -v "$repo/src:/project:ro" -w /project
     -v "$archive/full-town15-fit-rmDauu:/cache:ro" -v "$archive/expert/train:/experts:ro"
     -v "$archive:/archive:ro" -v "$out:/out" -v "$viewer:/viewer" optimus-local:bev-dinov3 -u)
epoch=$("${job[@]}" -c 'import json; print(json.load(open("/out/fit/progress.json"))["selected_epoch"])')
[[ $epoch =~ ^[1-9][0-9]*$ ]]
candidate=balance-$epoch
if [[ ! -s "$out/$candidate/report.json" ]]; then
    "${job[@]}" select_scene_balance.py "${args[@]}"
fi
test -s "$out/$candidate/best.pt"
seg="$scale/town15-rare-pixels-zUuVkb/signal-recovery-0nX0Qf/evaluation/image-segmentation.pt"
if [[ -s "$out/pixels/report.json" ]]; then seg=/out/pixels/best.pt; fi
if [[ "$mode" == final ]]; then
    "${job[@]}" verify_temporal_scene.py "${args[@]}" --segment "$seg" --trained "/out/$candidate/best.pt"
fi
"${job[@]}" export_scene_samples.py "${args[@]}" --segment "$seg" --trained "/out/$candidate/best.pt" --viewer /viewer
test -s "$viewer/index.html"
if [[ ! -s "$out/$candidate/training-sample.json" ]]; then
    "${job[@]}" score_scene_sources.py "${args[@]}" --candidate "/out/$candidate"
fi
"${job[@]}" -c '
import json
import pathlib
import sys
folder=pathlib.Path("/out") / sys.argv[1]
mode=sys.argv[2]
scores=json.loads((folder/"report.json").read_text())
choice=scores["candidates"][scores["selected"]]
training=json.loads((folder/"training-sample.json").read_text())
if not {"old","balanced"} <= training["metrics"].keys():
    raise ValueError("Missing comparisons")
print("selected",scores["epoch"],choice["gain"],"within_one_point",choice["retained"])
manifest=dict(stage=mode,epoch=scores["epoch"],readout_gain=choice["gain"],
              scene=str(folder/"best.pt"),segment=sys.argv[3],summary=choice["summary"],
              model_passed_driving_evaluation=None,viewer="http://127.0.0.1:32778/town15-scene-500k/")
target=pathlib.Path("/out")/(mode+"-review.json")
target.with_suffix(".tmp").write_text(json.dumps(manifest,indent=2))
target.with_suffix(".tmp").replace(target)
' "$candidate" "$mode" "$seg"
echo "Review ready at http://127.0.0.1:32778/town15-scene-500k/"

#!/usr/bin/env bash
# Start vector-head training after the Town15 sensor collection has finished.
set -euo pipefail

capture_dir=$(realpath "${1:?Provide the Town15 capture directory}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project_dir=$PWD
results_dir="$project_dir/data/bev-semantic-sites-v2/town15-scale"
run_id=$(date -u +%Y%m%dT%H%M%SZ)
base=/data/bev-semantic-sites-v2
exec > >(tee -a "$results_dir/elements-$run_id.log") 2>&1

printf 'Waiting for completed Town15 recordings.\n'
exec 9<"$results_dir/active.lock"
flock 9
ready=0
while (( ready < 2 )); do
    IFS=, read -r free used < <(nvidia-smi --id=0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    competing=$(docker ps --filter name=chromie-qualification-scene --format '{{.Names}}')
    if (( free >= 10000 && used <= 25 )) && [[ -z $competing ]]; then
        ready=$((ready+1))
    else
        ready=0
    fi
    if (( ready < 2 )); then sleep 30; fi
done

docker run --rm --gpus all --network none --name optimus-town15-elements-fit \
    --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$project_dir/src:/project:ro" -v "$project_dir/data:/data:ro" \
    -v "$results_dir:/out" -v "$capture_dir:/captures" optimus-local:bev-dinov3 \
    /project/train_town15_elements.py --collection "$base" --capture /captures \
    --map /data/bev-v1/maps/Town15.xodr --checkpoint "$base/model-bev-joint-v8-marking-fine/last.pt" \
    --frozen-test "$base/model-bev-joint-v8-calibration-long-direct/independent-test-comparison.json" \
    --output "/out/elements-$run_id" --feature-cache "/captures/element-features-$run_id" \
    --minimum-capture-frames 100000 --device cuda

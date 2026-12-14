#!/usr/bin/env bash
# The host starts containers. CARLA, label auditing and training execute inside Docker.
set -euo pipefail

if (( $# < 1 || $# > 3 )); then
    printf 'Usage: bash src/run_town15_scale.sh CAPTURE_DIR [FRAME_TARGET] [capture-only]\n' >&2
    exit 2
fi

capture_dir=$(realpath "$1")
frame_target=${2:-100000}
mode=${3:-full}
[[ $mode == full || $mode == capture-only ]]
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project_dir=$PWD
results_dir="$project_dir/data/bev-semantic-sites-v2/town15-scale"
run_id=$(date -u +%Y%m%dT%H%M%SZ)
compose=(docker compose -p optimus-town15-scale-gpu -f compose.yaml -f compose.bev.yaml)
base=/data/bev-semantic-sites-v2
map=/data/bev-v1/maps/Town15.xodr
learner=(docker run --rm --network none --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1
    -v "$project_dir/src:/project:ro" -v "$project_dir/data:/data:ro"
    -v "$results_dir:/out" -v "$capture_dir:/captures")
gpu_sim_running=0
batch_log=

cleanup() {
    if (( gpu_sim_running )); then
        "${compose[@]}" logs --tail 25 carla
        "${compose[@]}" down
    fi
    if [[ -n $batch_log ]]; then rm -f "$batch_log"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_for_gpu() {
    local free used active ready=0
    printf 'Waiting for the Town15 GPU slot.\n'
    while (( ready < 2 )); do
        IFS=, read -r free used < <(nvidia-smi --id=0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        active=$(docker ps --filter name=chromie-qualification-scene --format '{{.Names}}')
        if (( free >= 10000 && used <= 25 )) && [[ -z $active ]]; then
            ready=$((ready+1))
        else
            ready=0
        fi
        if (( ready < 2 )); then
            sleep 30
        fi
    done
}

[[ -s $results_dir/routes.json && -s $results_dir/expanded-validation/audit.json && -d $capture_dir ]]
[[ $frame_target =~ ^[1-9][0-9]*$ ]]
exec 9>"$results_dir/active.lock"
if ! flock -n 9; then
    printf 'A Town15 scale run already owns the dataset.\n' >&2
    exit 1
fi
exec > >(tee -a "$results_dir/run-$run_id.log") 2>&1

if [[ -z $("${compose[@]}" ps -q --status running carla) ]]; then
    wait_for_gpu
fi
batch_log=$(mktemp)
attempt=0
while :; do
    gpu_sim_running=1
    "${compose[@]}" up -d --no-build --wait --wait-timeout 300 carla
    if "${compose[@]}" run --rm --no-deps --name optimus-town15-scale-physical \
        --user "$(id -u):$(id -g)" --volume "$capture_dir:/captures" collector \
        /project/collect_town15_scale.py --map "$map" --existing-sites "$base/sites.json" \
        --plan "$base/town15-scale/routes.json" --capture /captures --frames "$frame_target" \
        --new-routes 80 --failed-sites /captures/rejected-approaches.txt | tee "$batch_log"; then
        attempt=0
    else
        status=$?
        if (( status == 130 || status == 143 )); then exit "$status"; fi
        attempt=$((attempt+1))
        "${compose[@]}" logs --tail 25 carla
        if (( attempt >= 3 )); then exit "$status"; fi
    fi
    "${compose[@]}" down
    gpu_sim_running=0
    if rg -q '"target_reached": true' "$batch_log"; then break; fi
    if rg -q '"new_routes": 0' "$batch_log"; then
        printf 'No unused valid Town15 approaches remain.\n' >&2
        exit 1
    fi
done
if [[ $mode == capture-only ]]; then exit 0; fi

"${learner[@]}" --cpus 10 --name optimus-town15-scale-audit optimus-local:bev-dinov3 \
    /project/audit_marking_coverage.py --collection "$base" --new-captures /captures --map "$map" \
    --plan "$base/town15-scale/routes.json" --base-audit "$base/town15-scale/expanded-validation/audit.json" \
    --labels "$base/town15-r2-reviewed-stop-lines.json" --output "/out/audit-$run_id" \
    --stride 1 --retain-reviewed --exclude-collision-routes

wait_for_gpu
"${learner[@]}" --gpus all --name optimus-town15-scale-fit optimus-local:bev-dinov3 \
    /project/train_marking_geometry.py --collection "$base" --extra-captures /captures --map "$map" \
    --audit "$base/town15-scale/audit-$run_id/audit.json" \
    --checkpoint "$base/model-bev-joint-v8-marking-fine/last.pt" \
    --frozen-test "$base/model-bev-joint-v8-calibration-long-direct/independent-test-comparison.json" \
    --resume-heads "$base/model-bev-marking-town15-r2-live" --output "/out/fit-$run_id" \
    --feature-cache "/captures/features-$run_id" --train-score-frames 4000 \
    --heads balanced geometry ranked --epochs 48 --fit-batch-size 32 --lr 0.0003 --evaluate-every 2 \
    --qualification --select-on-validation --skip-interim-train-scores --device cuda --threads 10 --town15-only

#!/usr/bin/env bash
# Host-side Docker coordination. All simulation, data processing and learning run in containers.
set -euo pipefail

capture_dir=$(realpath "${1:?Provide the Town15 capture directory}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project_dir=$PWD
root="$project_dir/data/bev-semantic-sites-v2/town15-scale"
results="$root/operating-e2e"
run_id=${2:-$(date -u +%Y%m%dT%H%M%SZ)}
if [[ ! $run_id =~ ^[0-9]{8}T[0-9]{6}Z$ ]]; then
    printf 'Invalid Town15 run ID: %s\n' "$run_id" >&2
    exit 2
fi
run="/out/$run_id"
base=/data/bev-semantic-sites-v2
map=/data/bev-v1/maps/Town15.xodr
suite=/routes/bev-suite-v1
protected=("$suite/town15-bev-03.json" "$suite/town15-bev-06.json" "$suite/town15-bev-07.json")
compose=(docker compose -p optimus-town15-delivery -f compose.yaml -f compose.bev.yaml)
learner=(docker run --rm --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1
    -v "$project_dir/src:/project:ro" -v "$project_dir/data:/data:ro" -v "$project_dir/routes:/routes:ro"
    -v "$results:/out" -v "$capture_dir:/captures")
running=0

cleanup() {
    if (( running )); then
        "${compose[@]}" logs --tail 20 carla
        "${compose[@]}" down
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$results/$run_id"
exec > >(tee -a "$results/$run_id/workflow.log") 2>&1
exec 9>"$root/active.lock"
flock -n 9
printf '%s\n' "$$" > "$results/active.pid"

wait_for_gpu() {
    local free load scene
    while :; do
        IFS=, read -r free load < <(nvidia-smi --id=0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        scene=$(docker ps --filter name=chromie-qualification-scene --format '{{.Names}}')
        if (( free >= 10000 && load <= 25 )) && [[ -z $scene ]]; then return; fi
        printf 'Waiting for the GPU slot.\n'
        sleep 45
    done
}

batch=0
for previous in "$results/$run_id"/coverage-*-{plan,report}.json; do
    if [[ -f $previous && ${previous##*/} =~ ^coverage-([0-9]+)-(plan|report)\.json$ ]]; then
        number=${BASH_REMATCH[1]}
        if (( number > batch )); then batch=$number; fi
    fi
done
failures=0
while :; do
    batch=$((batch+1))
    stem="$run/coverage-$batch"
    "${learner[@]}" --network none --cpus 12 --name optimus-town15-delivery-plan optimus-local:bev-dinov3 \
        /project/plan_town15_delivery.py --map "$map" --capture /captures --collection "$base" --missions /routes \
        --output "$stem-plan.json" --report "$stem-report.json" --rejections "$run/rejected.jsonl" \
        --closed-loop "${protected[@]}" --seed-plan "$base/town15-scale/routes.json" \
        "$base/town15-scale/road-gap-routes.json" "$base/town15-scale/junction-gap-routes.json"

    if rg -q '"complete_coverage": true' "$results/$run_id/coverage-$batch-report.json"; then break; fi
    if rg -q '"planned_routes": 0' "$results/$run_id/coverage-$batch-report.json"; then
        if docker ps --format '{{.Names}}' | rg -q '^optimus-town15-delivery-(physics-|physical-points)'; then
            printf 'Waiting for the independent physical coverage Docker surveys.\n'
            sleep 30
            continue
        fi
        printf 'Coverage has remaining gaps. No further viable approaches were found in this routing pass.\n'
        break
    fi

    wait_for_gpu
    running=1
    "${compose[@]}" up -d --no-build --wait --wait-timeout 300 carla
    if "${compose[@]}" run --rm --no-deps --name optimus-town15-delivery-expert \
        --user "$(id -u):$(id -g)" --volume "$capture_dir:/captures" --volume "$results:/out" collector \
        /project/collect_town15_expert.py --plan "$stem-plan.json" --map "$map" --capture /captures/expert \
        --existing-sites "$base/sites.json" --rejections "$run/rejected.jsonl" --closed-loop "${protected[@]}"; then
        failures=0
    else
        status=$?
        if (( status == 130 || status == 143 )); then exit "$status"; fi
        failures=$((failures+1))
        "${compose[@]}" logs --tail 20 carla
        if (( failures >= 3 )); then exit "$status"; fi
    fi
    "${compose[@]}" down
    running=0
done

cleanup() {
    if (( running )); then
        "${compose[@]}" logs --tail 20 carla || true
        "${compose[@]}" down --remove-orphans
        running=0
    fi
}

if ! rg -q '"complete_coverage": true' "$results/$run_id/coverage-$batch-report.json"; then
    printf 'Training is gated on complete recorded coverage. See %s.\n' "$results/$run_id/coverage-$batch-report.json"
    exit 2
fi

while [[ -n $(docker ps --filter 'label=com.docker.compose.project=optimus-town15-delivery-extra' --format '{{.Names}}') ]]; do
    sleep 15
done
wait_for_gpu
"${learner[@]}" --gpus all --shm-size 2g --network none --name optimus-town15-delivery-fit optimus-local:bev-dinov3 \
    /project/train_town15_delivery.py --checkpoint "$base/model-bev-joint-v8-marking-fine/last.pt" \
    --element-checkpoint "$base/town15-scale/element-pilot/elements.pt" --map "$map" \
    --expert /captures/expert/train --legacy-train /data/bev-v1/01 /data/bev-v1/02 /data/bev-v1/05 \
    --validation /data/bev-v1/03 --held-out "${protected[@]:1}" \
    --graph-survey /captures/expert/survey --training-stride 3 --epochs 60 --patience 10 \
    --coverage "$stem-report.json" --output "$run/policy" --device cuda

running=1
"${compose[@]}" up -d --no-build --wait --wait-timeout 300 carla
for number in 06 07; do
    scene=()
    if [[ $number == 06 ]]; then scene=(--crossing); fi
    if ! "${learner[@]}" --gpus all --network optimus-town15-delivery_default --name "optimus-town15-delivery-test-$number" \
        -e CARLA_HOST=carla -e CARLA_PORT=2000 optimus-local:bev-dinov3 /project/test_bev.py \
        --device cuda --checkpoint "$run/policy/policy.pt" --route "$suite/town15-bev-$number.json" \
        --navigation-osm /data/bev-v1/maps/Town15-navigation.osm --output "$run/closed-loop-$number.json" "${scene[@]}"; then
        printf 'Closed-loop route %s reported a failure.\n' "$number"
    fi
done
cleanup
remaining=$(docker ps --filter 'name=optimus-town15-delivery' --format '{{.Names}}')
if [[ -n $remaining ]]; then
    printf 'Town15 Docker containers still running after cleanup: %s\n' "$remaining"
    exit 1
fi
printf 'Town15 simulation and evaluation containers are stopped. GPU usage after cleanup:\n'
{
    nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
} | tee "$results/$run_id/gpu-after-tests.txt" || true
"${learner[@]}" --network none --cpus 2 --name optimus-town15-delivery-summary optimus-local:bev-dinov3 \
    /project/summarize_town15_delivery.py --run "$run" --map "$map"

#!/usr/bin/env bash
# Docker orchestration only. No host Python, planner, or control policy evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
archive=/mnt/DATA/optimus-town15
out="$archive/town15-scene-500k-20261212-a"
test -d "$out"
stage=${1:-all}
base=/data/bev-semantic-sites-v2
scale=$base/town15-scale
oper=$scale/operating-e2e
full=$oper/full-town15-fit-rmDauu
map=/data/bev-v1/maps/Town15.xodr
segment=$scale/town15-rare-pixels-zUuVkb/signal-recovery-0nX0Qf/evaluation/image-segmentation.pt
args=(--checkpoint "$oper/town15-driving-overfit-EJ2ZUo/scene-speed/policy.pt"
    --cache-policy "$oper/train-overfit-p8FyXf/fit/policy.pt" --head "$full/joint-freespace-iyTt8L/fit/freespace.pt"
    --prior-policy "$full/joint-freespace-iyTt8L/fit/policy.pt" --split "$full/freespace-jLz97N/fit/split.json"
    --paint "$scale/paint-and-routes-1bZ6do" --map "$map" --coverage "$oper/20261205T115901Z/coverage-37-report.json"
    --sites "$base/test" --cache /cache --recordings /experts --output /out)
project=optimus-town15-scene-500k-a
compose=(docker compose -p "$project" -f compose.yaml -f compose.bev.yaml)
runtime=(docker run --rm --init --pull never --user "$(id -u):$(id -g)" --entrypoint python3 --shm-size 4g
    --network none -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1
    -v "$repo/data:/data:ro" -v "$repo/src:/project:ro" -w /project
    -v "$archive/full-town15-fit-rmDauu:/cache:ro" -v "$archive/expert/train:/experts:ro"
    -v "$archive:/archive:ro" -v "$out:/out")
image=optimus-local:bev-dinov3
exec 9>>"$out/scene.lock"
flock -n 9 || { echo "A scene job is already running."; exit 75; }
exec > >(tee -a "$out/scene.log") 2>&1
server=0
active=''
cleanup_scene() {
    if [[ -n "$active" ]] && [[ $(docker inspect -f '{{ index .Config.Labels "optimus.scene.owner" }}' "$active" 2>/dev/null || true) == "$project" ]]; then
        docker stop --time 45 "$active" || true
    fi
    if (( server )); then "${compose[@]}" down; fi
    nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
}
trap cleanup_scene EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
has_gpu_slot() {
    local memory processes
    memory=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) || return 2
    processes=$(nvidia-smi --id=0 --query-compute-apps=process_name,used_memory --format=csv,noheader,nounits) || return 2
    if [[ ! "$memory" =~ ^[0-9]+$ ]] || (( memory < 26000 )) ||
        grep -Ev '^(|/usr/bin/ptyxis, [0-9]+|/snap/snapd-desktop-integration/[^,]+, [0-9]+)$' <<<"$processes" | grep -q .; then
        echo "GPU in use. Other applications left untouched."
        echo "$processes"
        return 75
    fi
}
mark_scene() {
    printf '%s %s\n' "$(date -Iseconds)" "$1"
    printf '%s\n' "$1" > "$out/stage.tmp"
    mv "$out/stage.tmp" "$out/stage.txt"
}
scene_gpu() {
    local phase=$1
    shift
    has_gpu_slot
    mark_scene "$phase"
    active="$project-$phase"
    "${runtime[@]}" --name "$active" --label "optimus.scene.owner=$project" --gpus all "$image" -u "$@" --device cuda
    active=''
}
inventory_scene() {
    mark_scene inventory
    "${runtime[@]}" "$image" -u town15_scene_inventory.py "${args[@]}"
}
collect_scene() {
    local goal log failures=0 limit=70
    goal=$("${runtime[@]}" "$image" -c 'import json;print(json.load(open("/out/inventory.json"))["capture_goal"])')
    [[ $goal =~ ^[0-9]+$ ]]
    if [[ $stage == pilot ]]; then limit=1; fi
    while true; do
        has_gpu_slot
        mark_scene capture
        log=$(mktemp "$out/collect-XXXXXXXX.log")
        server=1
        "${compose[@]}" up -d --no-build --pull never --wait --wait-timeout 300 carla
        active="$project-capture"
        if "${compose[@]}" run --rm --no-deps --name "$active" --label "optimus.scene.owner=$project" \
            --user "$(id -u):$(id -g)" --volume "$out:/out" collector /project/collect_town15_scale.py \
            --plan /out/recordings.json --map "$map" --existing-sites "$base/sites.json" --capture /out/captures \
            --failed-sites /out/captures/rejected.txt --min-free-gib 180 --frames "$goal" \
            --new-routes "$limit" --max-wall-hz 40 | tee "$log"; then
            failures=0
        else
            failures=$((failures+1))
            "${compose[@]}" logs --tail 20 carla
        fi
        active=''
        "${compose[@]}" down
        server=0
        if (( failures >= 3 )); then echo 'Repeated capture failure'; exit 1; fi
        if (( failures )); then continue; fi
        if grep -q '"target_reached": true' "$log"; then break; fi
        if grep -q '"new_routes": 0' "$log"; then echo 'No usable routes left'; exit 1; fi
        if [[ $stage == pilot ]]; then break; fi
        sleep 5
    done
    inventory_scene
}
case "$stage" in
    check) has_gpu_slot; exit 0 ;;
    inventory) inventory_scene; exit 0 ;;
    labels) mark_scene labels; "${runtime[@]}" "$image" -u town15_scene_targets.py "${args[@]}" --frames 0; exit 0 ;;
    pilot|capture) collect_scene; exit 0 ;;
    all) ;;
    *) echo 'Use check, labels, inventory, pilot, capture or all'; exit 2 ;;
esac
test -s "$out/verification-v2.json"
test -s "$out/inventory.json"
if [[ ! -s "$out/extra/complete.json" ]]; then
    if [[ ! -s "$out/extra/progress.json" ]]; then
        collect_scene
    fi
    test -s "$out/labels-v2/split.json"
    scene_gpu cache town15_scene_cache.py "${args[@]}" --batch-size 20 --workers 12
fi
if [[ ! -s "$out/fit/report.json" ]]; then
    scene_gpu fit train_temporal_scene.py "${args[@]}" --extended --batch-size 48 --threads 8 --epochs 499 --patience 6
fi
if [[ ! -s "$out/pixels/report.json" ]]; then
    scene_gpu pixels train_scene_pixels.py --cache /cache --segment "$segment" --map "$map" --output /out \
        --batch-size 16 --epochs 500 --patience 6
fi
mark_scene verify
"${runtime[@]}" "$image" -u verify_temporal_scene.py "${args[@]}" --segment /out/pixels/best.pt --trained /out/fit/best.pt
mark_scene complete

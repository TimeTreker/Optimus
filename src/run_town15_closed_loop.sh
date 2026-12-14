#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    printf 'Usage: %s CHECKPOINT OUTPUT_DIRECTORY DECODER_EPOCH\n' "$0" >&2
    exit 2
fi

model=$(realpath "$1")
output=$(realpath -m "$2")
epoch=$3
test -s "$model"
[[ $epoch =~ ^[0-9]+$ ]]
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
project="optimus-town15-closedloop-${EPOCHSECONDS}-$$"
compose=(docker compose -p "$project" -f compose.yaml -f compose.bev.yaml)
running_server=0
running_route=''

mkdir "$output"
cp src/town15_closed_loop_viewer.html "$output/index.html"
exec > >(tee "$output/run.log") 2>&1

status() {
    local phase=$1 active=${2:-}
    printf '{"phase":"%s","route":"%s","decoder_epoch":%s}\n' "$phase" "$active" "$epoch" > "$output/status.partial"
    mv "$output/status.partial" "$output/status.json"
}

cleanup() {
    if [[ -n $running_route ]] && docker inspect "$running_route" >/dev/null 2>&1; then
        docker stop "$running_route" || true
    fi
    running_route=''
    if (( running_server )); then
        if "${compose[@]}" down; then
            running_server=0
        else
            return 1
        fi
    fi
}

finish() {
    local code=$?
    trap - EXIT
    if ! cleanup; then code=1; fi
    if (( code )); then status interrupted; fi
    exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

chromie_on_gpu() {
    local gpu_pids names name processes pid busy=1
    gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || return 2
    names=$(docker ps --filter 'name=chromie' --format '{{.Names}}') || return 2
    for name in $names; do
        if ! processes=$(docker top "$name" -eo pid); then
            return 2
        fi
        while read -r pid; do
            if [[ $pid =~ ^[0-9]+$ ]] && rg -qxF "$pid" <<< "$gpu_pids"; then
                busy=0
            fi
        done <<< "$processes"
    done
    return "$busy"
}

if chromie_on_gpu; then
    printf 'Chromie still owns GPU compute processes. CARLA was not started.\n' >&2
    exit 1
else
    code=$?
    if (( code != 1 )); then
        printf 'Could not verify that Chromie released the GPU. CARLA was not started.\n' >&2
        exit 1
    fi
fi

status starting
sha256sum "$model" > "$output/checkpoint.sha256"
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv > "$output/gpu-before.csv"
running_server=1
"${compose[@]}" up -d --no-build --pull never --wait --wait-timeout 300 carla
server_id=$("${compose[@]}" ps -q carla)
docker exec -i "$server_id" python -u - 2>&1 <<'PY' | tee "$output/server.txt"
import carla

client = carla.Client('127.0.0.1', 2000)
client.set_timeout(120)
server_version = client.get_server_version()
client_version = client.get_client_version()
print(f'CARLA server {server_version}, client {client_version}')
if server_version != '1.0' or client_version != server_version:
    raise RuntimeError('Expected matching CARLA 1.0 server and client')

world = client.get_world()
initial_map = world.get_map().name
print(f'Initial map {initial_map}')
if initial_map.rsplit('/', 1)[-1] != 'Town15':
    world = client.load_world('Town15')
name = world.get_map().name
if name.rsplit('/', 1)[-1] != 'Town15':
    raise RuntimeError(f'Expected Town15, got {name}')
print(f'Confirmed map {name}')
PY

run_route() {
    local route=$1 index attempt=$2
    local -a scene=()
    if [[ $route == 06 ]]; then scene=(--crossing); fi
    index="$output/$route"
    mkdir "$index" || return
    running_route="$project-$route"
    local code=0
    docker run --rm --init --gpus all --shm-size 2g --network "${project}_default" --name "$running_route" \
        --user "$(id -u):$(id -g)" -e CARLA_HOST=carla -e CARLA_PORT=2000 -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$repo/src:/project:ro" -v "$repo/routes:/routes:ro" -v "$repo/data:/data:ro" \
        -v "$model:/weights/policy.pt:ro" -v "$index:/recording" optimus-local:bev-dinov3 \
        /project/test_bev.py --device cuda --checkpoint /weights/policy.pt \
        --route "/routes/bev-suite-v1/town15-bev-$route.json" --navigation-osm /data/bev-v1/maps/Town15-navigation.osm \
        --output /recording/run.json --replay "${scene[@]}" 2>&1 | tee "$index/test.log" || code=$?
    running_route=''
    printf 'Town15-%s attempt %s exited with status %s.\n' "$route" "$attempt" "$code"
    test -s "$index/run.json" && test -s "$index/run.jsonl" && test -s "$index/camera-frames.json"
}

for route in 06 07; do
    status driving "$route"
    if ! run_route "$route" 1; then
        mv "$output/$route" "$output/$route-incomplete"
        printf 'Town15-%s did not finish writing its replay. Starting a clean CARLA world and retrying.\n' "$route"
        if ! "${compose[@]}" restart carla; then
            printf 'CARLA did not restart for Town15-%s.\n' "$route"
            continue
        fi
        if ! run_route "$route" 2; then
            printf 'Town15-%s could not produce a complete replay.\n' "$route"
            mv "$output/$route" "$output/$route-retry-incomplete"
        fi
    fi
done

cleanup
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv > "$output/gpu-after.csv"
docker ps --filter "name=$project" --format '{{.Names}}' > "$output/test-containers-after.txt"
test ! -s "$output/test-containers-after.txt"
status packaging
docker run --rm --network none --entrypoint python3 --user "$(id -u):$(id -g)" -e CUDA_VISIBLE_DEVICES= \
    -v "$repo/src:/project:ro" -v "$output:/recording" optimus-local:bev-dinov3 \
    /project/export_town15_closed_loop.py /recording --decoder-epoch "$epoch"
if [[ -s "$output/06/run.json" && -s "$output/07/run.json" ]]; then status done; else status partial; fi

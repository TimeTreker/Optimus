#!/usr/bin/env bash
# Collect, train and evaluate the Town15 camera segmentation head entirely in Docker.
set -euo pipefail
out=$(realpath "${1:?Provide the capture directory}")
visuals=$(realpath "${2:?Provide the viewer output directory}")
mode=${3:-exclusive}
phase=${4:-fit-and-test}
run=${out##*/}
[[ $mode == exclusive || $mode == shared ]]
[[ $phase == fit-and-test || $phase == capture-only ]]
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project=$PWD
base=/data/bev-semantic-sites-v2
bundle="$base/town15-scale/paint-and-routes-1bZ6do"
collection="$bundle/collection-4jk7US"
weights=/data/pretrained/dinov3-vits16-timm/model.safetensors
map=/data/bev-v1/maps/Town15.xodr
compose=(docker compose -p optimus-town15-segmentation -f compose.yaml -f compose.bev.yaml)
image=optimus-local:bev-dinov3
docker_opts=(--rm --init --shm-size 1g --user "$(id -u):$(id -g)"
    -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1
    -v "$project/src:/project:ro" -v "$project/data:/data:ro" -v "$out:/out")
cpu=(--cpus 9 --network none -e CUDA_VISIBLE_DEVICES=)
sim=(--cpus 8 --network optimus-town15-segmentation_default -e CARLA_HOST=carla -e CUDA_VISIBLE_DEVICES=)
gpu=(--cpus 12 --network none --gpus device=0)

gpu_ready() {
    local used free util
    IFS=, read -r used free util < <(nvidia-smi --id=0 --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
    if [[ $mode == shared ]]; then
        (( free >= 9500 && util <= 30 ))
    else
        (( used < 3000 && free >= 20000 && util <= 30 ))
    fi
}
wait_for_gpu() {
    while true; do
        if gpu_ready; then
            sleep 3
            if gpu_ready; then return; fi
        fi
        printf '%s · Waiting for GPU capacity.\n' "$(date --iso-8601=seconds)"
        sleep 60
    done
}
prepare() {
    local split=$1
    local extra=()
    if [[ $split == development ]]; then extra=(--development); fi
    docker run "${docker_opts[@]}" "${cpu[@]}" --name "optimus-town15-segmentation-label-${split}" "$image" \
        /project/prepare_town15_segmentation_targets.py --recordings "/out/$split" --map "$map" \
        --collection "$collection" --positive-review "$bundle/crosswalk-geometry-QWxNuY/positive-review" \
        --image-review "$bundle/crosswalk-camera-9UtMJs/image-labels-visible/manifest.json" \
        --output "/out/${split}-labels" "${extra[@]}" 2>&1 | tee -a "$out/${split}-labels.log"
}
capture() {
    local split=$1 stride=$2
    if [[ -s "$out/$split/manifest.json" ]]; then return; fi
    docker run "${docker_opts[@]}" "${sim[@]}" --name "optimus-town15-segmentation-$split" "$image" \
        /project/collect_town15_segmentation.py --collection "$collection" --test "$base/test" \
        --output "/out/$split" --split "$split" --stride "$stride" 2>&1 | tee -a "$out/$split.log"
}
running=0
cleanup() {
    if (( running )); then "${compose[@]}" down; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ ! -s "$out/development/manifest.json" || ! -s "$out/test/manifest.json" ]]; then
    wait_for_gpu
    running=1
    "${compose[@]}" up -d carla
    capture development 3
    prepare development &
    label_pid=$!
    capture test 1
    "${compose[@]}" down
    running=0
    wait "$label_pid"
else
    prepare development
fi
prepare test &
test_label_pid=$!
if [[ $phase == capture-only ]]; then
    wait "$test_label_pid"
    exit
fi

if [[ ! -s "$out/fit/report.json" ]]; then
    wait_for_gpu
    warm=()
    if [[ -s "$out/bootstrap-fit/image-segmentation.pt" ]]; then
        warm=(--warm-start /out/bootstrap-fit/image-segmentation.pt)
    fi
    docker run "${docker_opts[@]}" "${gpu[@]}" --name optimus-town15-image-seg-fit "$image" \
        /project/train_town15_image_segmentation.py --pretrained "$weights" --recordings /out/development \
        --labels /out/development-labels --output /out/fit --epochs 18 --batch-size 14 \
        "${warm[@]}" 2>&1 | tee "$out/fit.log"
fi
wait "$test_label_pid"
wait_for_gpu
docker run "${docker_opts[@]}" "${gpu[@]}" --name optimus-town15-image-seg-test \
    -v "$visuals:/visuals" -v /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc:/fonts/regular.ttc:ro \
    -v /usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc:/fonts/bold.ttc:ro "$image" \
    /project/export_town15_image_segmentation.py --recordings /out/test --labels /out/test-labels \
    --checkpoint /out/fit/image-segmentation.pt --history /out/fit/report.json --output /out/test-report.json \
    --curves "/visuals/$run-curves.png" --examples "/visuals/$run-masks.png" \
    --viewer "/visuals/$run-viewer.html" 2>&1 | tee "$out/test-inference.log"

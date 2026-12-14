#!/usr/bin/env bash
# Train the camera supervision variant in Docker.
set -euo pipefail
out=$(realpath "${1:?Provide the camera-region dataset parent}")
viewer=$(realpath -m "${2:?Provide the held-out comparison HTML destination}")
segmentation_weights=${3:-}
device=${4:-cuda}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project=$PWD
bundle="$project/data/bev-semantic-sites-v2/town15-scale/paint-and-routes-1bZ6do"
collection=/data/bev-semantic-sites-v2/town15-scale/paint-and-routes-1bZ6do/collection-4jk7US
base=/data/bev-semantic-sites-v2/town15-scale/operating-e2e/full-town15-fit-rmDauu/perception-refinement-5M4Jli/policy.pt
map=/data/bev-v1/maps/Town15.xodr
test -s "$out/image-labels-visible/manifest.json"
if [[ -n $segmentation_weights ]]; then
    segmentation_weights=$(realpath "$segmentation_weights")
    test -s "$segmentation_weights"
fi

gpu_free() {
    local used free utilization
    IFS=, read -r used free utilization < <(nvidia-smi --id=0 \
        --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
    (( used < 3000 && free >= 20000 && utilization <= 30 ))
}
case "$device" in
    cuda)
        while true; do
            if gpu_free; then
                sleep 3
                if gpu_free; then break; fi
            fi
            printf '%s · GPU currently in use. Rechecking in 30 minutes.\n' "$(date --iso-8601=seconds)"
            sleep 1800
        done
        device_options=(--gpus device=0)
        ;;
    cpu)
        device_options=(-e CUDA_VISIBLE_DEVICES=)
        ;;
    *)
        printf 'Expected cuda or cpu.\n' >&2
        exit 1
        ;;
esac
printf '%s · Starting image-supervised crosswalk experiment on %s.\n' "$(date --iso-8601=seconds)" "$device"

options=(--rm "${device_options[@]}" --network none --cpus 10 --shm-size 1g
    --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2
    -v "$project/src:/project:ro" -v "$project/data:/data:ro" -v "$out:/out"
    -v "$bundle/crosswalk-geometry-QWxNuY:/geometry:ro" -v "$bundle/crosswalk-hard-negatives-wQws75:/negative:ro"
    -v "$bundle/perception-fit-NM3e31:/features:ro")
image=optimus-local:bev-dinov3
if [[ ! -f $out/fit/crosswalk-camera-head.pt ]]; then
    segmentation_mount=() segmentation_argument=()
    if [[ -n $segmentation_weights ]]; then
        segmentation_mount=(-v "$segmentation_weights:/image-head.pt:ro")
        segmentation_argument=(--segmentation-weights /image-head.pt)
    fi
    docker run "${options[@]}" "${segmentation_mount[@]}" --name optimus-crosswalk-camera-fit "$image" \
        /project/train_town15_crosswalk_camera.py --map "$map" --collection "$collection" --backbone "$base" \
        --positives /geometry/positive-review --negatives /negative --features /features/features \
        --image-labels /out/image-labels-visible --source /geometry/fit/crosswalk-geometry-head.pt --output /out/fit \
        --device "$device" "${segmentation_argument[@]}"
fi
docker run "${options[@]}" --name optimus-crosswalk-camera-holdout -v "$(dirname "$viewer"):/viewer" "$image" \
    /project/compare_town15_perception.py --before "$base" --after "$base" --map "$map" \
    --baseline-grounded /geometry/fit/crosswalk-geometry-head.pt --grounded /out/fit/crosswalk-camera-head.pt \
    --recordings /data/bev-semantic-sites-v2/test --heldout-lock "$collection/heldout-lock.json" \
    --paint-review /features/heldout-paint-review.json --crosswalk-geometry-audit \
    --output /out/heldout-comparison.json --viewer /out/heldout-replay --standalone-viewer "/viewer/${viewer##*/}" \
    --device "$device"
printf '%s · Training and test containers exited.\n' "$(date --iso-8601=seconds)"

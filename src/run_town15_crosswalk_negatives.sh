#!/usr/bin/env bash
# Run only after the GPU is free and release it when held-out replay export completes.
set -euo pipefail

output=$(realpath "${1:?Provide the verified negative review folder}")
viewer=$(realpath -m "${2:?Provide a destination for the standalone held-out replay}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
dataset=/data/bev-semantic-sites-v2
old="$root/data/bev-semantic-sites-v2/town15-scale/paint-and-routes-1bZ6do/perception-fit-NM3e31"
collection="$dataset/town15-scale/paint-and-routes-1bZ6do/collection-4jk7US"
base="$dataset/town15-scale/operating-e2e/full-town15-fit-rmDauu/perception-refinement-5M4Jli/policy.pt"
map=/data/bev-v1/maps/Town15.xodr
image=optimus-local:bev-dinov3

gpu_free() {
    local used free utilization
    IFS=, read -r used free utilization < <(nvidia-smi --id=0 \
        --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
    (( used < 3000 && free >= 20000 && utilization <= 25 ))
}

while true; do
    if gpu_free; then
        sleep 3
        if gpu_free; then break; fi
    fi
    printf '%s · GPU in use. Rechecking in 30 minutes.\n' "$(date --iso-8601=seconds)"
    sleep 1800
done
printf '%s · GPU available. Starting the crosswalk confidence fit.\n' "$(date --iso-8601=seconds)"

options=(--rm --gpus device=0 --network none --cpus 10 --shm-size 1g
    --user "$(id -u):$(id -g)" -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1
    -v "$root/src:/project:ro" -v "$root/data:/data:ro" -v "$old:/prior:ro" -v "$output:/out")

if [[ ! -f $output/fit/crosswalk-head.pt ]]; then
    docker run "${options[@]}" --name optimus-crosswalk-negative-fit "$image" \
        /project/train_town15_crosswalk_negatives.py --map "$map" --collection "$collection" \
        --features /prior/features --review /out --source /prior/paint-head.pt --output /out/fit
fi
docker run "${options[@]}" --name optimus-crosswalk-negative-holdout -v "$(dirname "$viewer"):/viewer" "$image" \
    /project/compare_town15_perception.py --map "$map" --before "$base" --after "$base" \
    --baseline-grounded /prior/paint-head.pt --grounded /out/fit/crosswalk-head.pt \
    --recordings "$dataset/test" --heldout-lock "$collection/heldout-lock.json" \
    --paint-review /prior/heldout-paint-review.json --output /out/heldout-comparison.json --viewer /out/heldout-replay \
    --standalone-viewer "/viewer/${viewer##*/}"
printf '%s · GPU training and held-out containers exited.\n' "$(date --iso-8601=seconds)"

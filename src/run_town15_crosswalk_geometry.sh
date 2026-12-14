#!/usr/bin/env bash
# Fit geometry, then evaluate the frozen test sites during the same GPU window.
set -euo pipefail
out=$(realpath "${1:?Provide the positive review directory parent}")
viewer=$(realpath -m "${2:?Provide the held-out comparison HTML destination}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project=$PWD
bundle="$project/data/bev-semantic-sites-v2/town15-scale/paint-and-routes-1bZ6do"
collection=/data/bev-semantic-sites-v2/town15-scale/paint-and-routes-1bZ6do/collection-4jk7US
base=/data/bev-semantic-sites-v2/town15-scale/operating-e2e/full-town15-fit-rmDauu/perception-refinement-5M4Jli/policy.pt
map=/data/bev-v1/maps/Town15.xodr

gpu_free() {
    local used free utilization
    IFS=, read -r used free utilization < <(nvidia-smi --id=0 \
        --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
    (( used < 3000 && free >= 20000 && utilization <= 30 ))
}
while true; do
    if gpu_free; then
        sleep 3
        if gpu_free; then break; fi
    fi
    printf '%s · GPU currently in use. Rechecking in 30 minutes.\n' "$(date --iso-8601=seconds)"
    sleep 1800
done
printf '%s · Starting crosswalk geometry experiment.\n' "$(date --iso-8601=seconds)"

options=(--rm --gpus device=0 --network none --cpus 10 --shm-size 1g
    --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2
    -v "$project/src:/project:ro" -v "$project/data:/data:ro" -v "$out:/out"
    -v "$bundle/crosswalk-hard-negatives-wQws75:/prior:ro" -v "$bundle/perception-fit-NM3e31:/features:ro")
image=optimus-local:bev-dinov3
if [[ ! -f $out/fit/crosswalk-geometry-head.pt ]]; then
    docker run "${options[@]}" --name optimus-crosswalk-geometry-fit "$image" \
        /project/train_town15_crosswalk_geometry.py --map "$map" --collection "$collection" \
        --positives /out/positive-review --negative-review /prior --features /features/features \
        --source /prior/fit/crosswalk-head.pt --output /out/fit
fi
docker run "${options[@]}" --name optimus-crosswalk-geometry-holdout -v "$(dirname "$viewer"):/viewer" "$image" \
    /project/compare_town15_perception.py --before "$base" --after "$base" --map "$map" \
    --baseline-grounded /prior/fit/crosswalk-head.pt --grounded /out/fit/crosswalk-geometry-head.pt \
    --recordings /data/bev-semantic-sites-v2/test --heldout-lock "$collection/heldout-lock.json" \
    --paint-review /features/heldout-paint-review.json --crosswalk-geometry-audit \
    --output /out/heldout-comparison.json --viewer /out/heldout-replay --standalone-viewer "/viewer/${viewer##*/}"
printf '%s · GPU training and test containers exited.\n' "$(date --iso-8601=seconds)"

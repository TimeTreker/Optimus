#!/usr/bin/env bash
# Wait for a free GPU, fit the reviewed paint head, then replay the frozen test sites.
set -euo pipefail

collection=$(realpath "${1:?Provide the 26-route collection}")
output=$(realpath "${2:?Provide the training output directory}")
viewer=$(realpath -m "${3:?Provide the full path for the standalone HTML replay}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project=$PWD
relative_collection=$(realpath --relative-to "$project/data" "$collection")
base=/data/bev-semantic-sites-v2/town15-scale/operating-e2e/full-town15-fit-rmDauu
checkpoint="$base/perception-refinement-5M4Jli/policy.pt"
previous="$base/perception-spatial-6QBPQw"
map=/data/bev-v1/maps/Town15.xodr
image=optimus-local:bev-dinov3

gpu_available() {
    local used free utilization
    IFS=, read -r used free utilization < <(nvidia-smi --id=0 \
        --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
    (( used < 3000 && free >= 20000 && utilization <= 25 ))
}

until gpu_available; do
    printf '%s · GPU in use. Checking again in 30 minutes.\n' "$(date --iso-8601=seconds)"
    sleep 1800
done
sleep 3
while ! gpu_available; do
    printf '%s · GPU in use. Checking again in 30 minutes.\n' "$(date --iso-8601=seconds)"
    sleep 1800
done
printf '%s · GPU available. Starting Town15 perception job.\n' "$(date --iso-8601=seconds)"

docker_options=(--rm --gpus device=0 --network none --cpus 10 --shm-size 1g
    --user "$(id -u):$(id -g)" -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1
    -v "$project/src:/project:ro" -v "$project/data:/data:ro" -v "$output:/out")

if [[ ! -e $output/features/manifest.json ]]; then
    staging=$(mktemp -d "$output/cache-stage-XXXXXX")
    docker run "${docker_options[@]}" --name optimus-town15-reviewed-cache "$image" \
        /project/cache_town15_perception_routes.py --map "$map" --collection "/data/$relative_collection" \
        --checkpoint "$checkpoint" --output "/out/${staging##*/}/features"
    mv -- "$staging/features" "$output/features"
    rmdir -- "$staging"
fi

if [[ ! -e $output/paint-head.pt ]]; then
    docker run "${docker_options[@]}" --name optimus-town15-reviewed-fit "$image" \
        /project/train_town15_reviewed_perception.py --map "$map" --collection "/data/$relative_collection" \
        --initial "$previous/grounded.pt" --features /out/features --output /out
fi

docker run "${docker_options[@]}" --name optimus-town15-reviewed-test \
    -v "$(dirname "$viewer"):/viewer" "$image" \
    /project/compare_town15_perception.py --map "$map" --before "$checkpoint" --after "$checkpoint" \
    --baseline-arrow-ranker "$previous/arrow-to100/ranker.pt" --grounded /out/paint-head.pt \
    --recordings /data/bev-semantic-sites-v2/test --heldout-lock "/data/$relative_collection/heldout-lock.json" \
    --paint-review /out/heldout-paint-review.json --output /out/heldout-comparison.json --viewer /out/replay \
    --standalone-viewer "/viewer/${viewer##*/}"

printf '%s · Training and comparison containers exited.\n' "$(date --iso-8601=seconds)"

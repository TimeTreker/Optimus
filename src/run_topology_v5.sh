#!/usr/bin/env bash
# Run inside the checkout, with explicit, separate destinations for each experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?check, smoke, build, train, evaluate, stream or export}
shift
case "$stage" in
    check|smoke|build|train|stream) file=train_topology_v5.py ;;
    evaluate|export) file=audit_topology_v5.py ;;
    *) exit 2 ;;
esac
run=$(realpath -e "${TOPO_RUN:?new empty directory}")
viewer=$(realpath -e "${TOPO_VIEWER:?new empty viewer directory}")
[[ -d $run && -d $viewer && $run != "$viewer" ]]
if [[ ! -f "$run/.topology-v5" ]]; then
    [[ $stage == check && -z $(ls -A "$run") && -z $(ls -A "$viewer") ]]
    printf '%s\n' "$viewer" > "$run/.topology-v5"
fi
[[ $(cat "$run/.topology-v5") == "$viewer" ]]
exec 9>>"$run/stages.lock"
flock -n 9 || exit 75
root=/mnt/DATA/optimus-town15
scale="$PWD/data/bev-semantic-sites-v2/town15-scale"
evidence="$root/town15-sd-memory5k-yprwQ7"
# Mount only the sensor evidence from the older SD experiment. No navigation map.
docker run --init --rm --pull never --name "optimus-topology-v5-$stage" --network none \
  --shm-size 2g --cpus 20 --user "$(id -u):$(id -g)" \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$PWD/src:/project:ro" -w /project \
  -v "$scale/operating-e2e:/prior:ro" -v "$scale/paint-and-routes-1bZ6do/heldout-lock.json:/locks.json:ro" \
  -v "$root/town15-scene-500k-20261212-a:/out:ro" -v "$root/full-town15-fit-rmDauu:/cache:ro" \
  -v "$root/town15-fusion5k-vFYX6B:/run5:ro" -v "$root/town15-local-memory-5k-Jud43B:/mem:ro" \
  -v "$evidence/evidence.npy:/evidence.npy:ro" -v "$evidence/cache.json:/evidence.json:ro" \
  -v "$root/town15-geometry-v4-xWjDrV:/v4:ro" -v "$run:/results" -v "$viewer:/viewer" \
  --entrypoint python3 optimus-local:bev-dinov3 -u "$file" "$stage" "$@" 2>&1 | tee -a "$run/$stage.log"

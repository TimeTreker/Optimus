#!/usr/bin/env bash
# Run inside the checkout, with explicit, separate destinations for each experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?check, diagnose, smoke, train, evaluate, calibrate, compare, combined, validate, stream, export or serve}
shift
case "$stage" in
    check) file=train_topology_v5.py ;;
    diagnose) file=diagnose_topology_v10.py ;;
    smoke|train|stream|calibrate) file=train_topology_v10.py ;;
    validate) file=audit_topology_v10.py ;;
    evaluate|compare|combined) file=audit_topology_v10.py ;;
    export) file=export_topology_v10.py ;;
    serve) ;;
    *) exit 2 ;;
esac
run=$(realpath -e "${V10_RUN:?new empty directory}")
viewer=$(realpath -e "${V10_VIEWER:?new empty viewer directory}")
[[ -d $run && -d $viewer && $run != "$viewer" ]]
if [[ ! -f "$run/.topology-v10" ]]; then
    [[ $stage == check && -z $(ls -A "$run") && -z $(ls -A "$viewer") ]]
    printf '%s\n' "$viewer" > "$run/.topology-v10"
fi
[[ $(cat "$run/.topology-v10") == "$viewer" ]]
exec 9>>"$run/stages.lock"
flock -n 9 || exit 75
# All photos and maps stay on the data volume. The existing viewer needs only a link.
mkdir -p "$run/viewer"
if [[ $stage == serve ]]; then
    test -s "$run/viewer/index.html"
    name="optimus-$(basename "$run")-viewer"
    docker run --init --rm -d --pull never --name "$name" --cpus 1 --memory 256m \
      --user "$(id -u):$(id -g)" --read-only --cap-drop ALL \
      -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$run/viewer:/viewer:ro" -p 127.0.0.1::8000 --entrypoint python3 \
      optimus-local:bev-dinov3 -m http.server 8000 --bind 0.0.0.0 --directory /viewer
    address=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$name")
    [[ "$address" =~ ^[0-9]+$ ]]
    url="http://127.0.0.1:$address/"
    printf '%s\n' "$url" > "$run/viewer-url.txt"
    printf '<!doctype html><meta charset="utf-8"><title>Town15 V10</title><a href="%s">打开 V10 回放</a><script>location.replace("%s"+location.search+location.hash)</script>\n' "$url" "$url" > "$viewer/index.html"
    echo "$url"
    exit 0
fi
root=/mnt/DATA/optimus-town15
scale="$PWD/data/bev-semantic-sites-v2/town15-scale"
evidence="$root/town15-sd-memory5k-yprwQ7"
# Mount only the sensor evidence from the older SD experiment. No navigation map.
docker run --init --rm --pull never --name "optimus-topology-v10-$stage" --network none \
  --shm-size 2g --cpus 20 --user "$(id -u):$(id -g)" \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$PWD/src:/project:ro" -w /project \
  -v "$scale/operating-e2e:/prior:ro" -v "$scale/paint-and-routes-1bZ6do/heldout-lock.json:/locks.json:ro" \
  -v "$root/town15-scene-500k-20261212-a:/out:ro" -v "$root/full-town15-fit-rmDauu:/cache:ro" \
  -v "$root/town15-fusion5k-vFYX6B:/run5:ro" -v "$root/town15-local-memory-5k-Jud43B:/mem:ro" \
  -v "$evidence/evidence.npy:/evidence.npy:ro" -v "$evidence/cache.json:/evidence.json:ro" \
  -v "$root/town15-geometry-v4-xWjDrV:/v4:ro" -v "$root/town15-topology-v5-hGxjNr:/v5:ro" \
  -v "$root/town15-topology-v6-NZ33Wk:/v6:ro" \
  -v "/mnt/DATA/optimus-town15/town15-topology-v7-2VmMmF:/v7:ro" \
  -v "/mnt/DATA/optimus-town15/town15-topology-v8-sl4Ow2:/v8:ro" \
  -v "/mnt/DATA/optimus-town15/town15-topology-v9-ZbRuTL:/v9:ro" \
  -v "$run:/results" -v "$run/viewer:/viewer" \
  --entrypoint python3 optimus-local:bev-dinov3 -u "$file" "$stage" "$@" 2>&1 | tee -a "$run/$stage.log"

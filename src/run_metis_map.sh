#!/usr/bin/env bash
# CPU-only, offline. Never mount a writable copy of the source or the input recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${METIS_RUN:?create a new metis-map-v1-XXXXXXXX directory first}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == metis-map-v1-* ]]
scale="$PWD/data/bev-semantic-sites-v2/town15-scale"
stage=${1:?test, pilot, cache, fit, stream, replay, edges, borders, review or serve}
shift
case "$stage" in
    serve)
        test -s "$work/viewer/index.html"
        name="optimus-$(basename "$work")-viewer"
        docker run --init --rm --pull never --name "$name" -d --read-only --cap-drop ALL \
          --user "$(id -u):$(id -g)" --cpus 1 --memory 256m -e NVIDIA_VISIBLE_DEVICES=void \
          -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -p 127.0.0.1::8000 \
          -v "$work/viewer:/viewer:ro" --entrypoint python3 optimus-local:bev-dinov3 \
          -m http.server 8000 --bind 0.0.0.0 --directory /viewer
        port=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$name")
        echo "http://127.0.0.1:$port/" | tee "$work/viewer-url.txt"
        exit 0 ;;
    test) args=(-m unittest -v test_metis_map) ;;
    pilot|cache) args=(cache_metis_map.py "$stage") ;;
    fit|stream|replay|edges|borders|review) args=(replay_metis_map.py "$stage") ;;
    *) exit 2 ;;
esac
exec 9>>"$work/$stage.lock"
flock -n 9 || exit 75
docker run --init --rm --pull never --network none --read-only --tmpfs /tmp:rw,nosuid,size=1g \
  --cpus 16 --memory 32g --shm-size 1g --user "$(id -u):$(id -g)" \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD/src:/project:ro" -w /project -v "$PWD/data/bev-v1/maps:/maps:ro" \
  -v "$scale/operating-e2e:/prior:ro" -v "$scale/paint-and-routes-1bZ6do/heldout-lock.json:/locks.json:ro" \
  -v "$root/town15-scene-500k-20261212-a:/out:ro" -v "$root/full-town15-fit-rmDauu:/cache:ro" \
  -v "$root/town15-fusion5k-vFYX6B:/run5:ro" -v "$root/town15-local-memory-5k-Jud43B:/mem:ro" \
  -v "$root/town15-sd-memory5k-yprwQ7/evidence.npy:/evidence.npy:ro" \
  -v "$root/town15-sd-memory5k-yprwQ7/cache.json:/evidence.json:ro" \
  -v "$root/town15-geometry-v4-xWjDrV:/v4:ro" -v "$root/train:/archive/train:ro" \
  -v "$work:/results" --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" "$@" 2>&1 | tee -a "$work/$stage.log"

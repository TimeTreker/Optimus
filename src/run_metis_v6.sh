#!/usr/bin/env bash
# CPU-only, offline. Never mount a writable copy of the source or the input recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${METIS_V6_RUN:?create a new metis-map-v6-XXXXXXXX directory first}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == metis-map-v6-* ]]
scale="$PWD/data/bev-semantic-sites-v2/town15-scale"
stage=${1:?supply V6 stage}
shift
case "$stage" in
    serve)
        test -s "$work/viewer/index.html"
        if [[ "$stage" == serve ]]; then name="optimus-$(basename "$work")-viewer"; fi
        docker run --init --rm --pull never --name "$name" -d --read-only --cap-drop ALL \
          --user "$(id -u):$(id -g)" --cpus 1 --memory 256m -e NVIDIA_VISIBLE_DEVICES=void \
          -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -p 127.0.0.1::8000 \
          -v "$work/viewer:/viewer:ro" --entrypoint python3 optimus-local:bev-dinov3 \
          -m http.server 8000 --bind 0.0.0.0 --directory /viewer
        port=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$name")
        echo "http://127.0.0.1:$port/" | tee "$work/viewer-url.txt"
        exit 0 ;;
    diagnose) args=(diagnose_metis_v6.py) ;;
    pilot|prepare|train) args=(train_metis_v6.py "$stage") ;;
    guard|guard-held|guard-fresh|guard-replay|dev|balance|held|fresh|replay) args=(report_metis_v6.py "$stage") ;;
    test) args=(-m unittest -v test_metis_v2 test_metis_v3 test_metis_v4 test_metis_v5 test_metis_v6) ;;
    compare) args=(review_metis_v6.py compare) ;;
    web) args=(review_metis_v6.py) ;;
    *) exit 2 ;;
esac
exec 9>>"$work/$stage.lock"
flock -n 9 || exit 75
docker run --init --rm --pull never --network none --read-only --tmpfs /tmp:rw,nosuid,size=1g \
  --cpus 24 --memory 64g --shm-size 1g --user "$(id -u):$(id -g)" \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD/src:/project:ro" -w /project -v "$PWD/data/bev-v1/maps:/maps:ro" \
  -v "$scale/operating-e2e:/prior:ro" -v "$scale/paint-and-routes-1bZ6do/heldout-lock.json:/locks.json:ro" \
  -v "$root/town15-scene-500k-20261212-a:/out:ro" -v "$root/full-town15-fit-rmDauu:/cache:ro" \
  -v "$root/town15-fusion5k-vFYX6B:/run5:ro" -v "$root/town15-local-memory-5k-Jud43B:/mem:ro" \
  -v "$root/town15-sd-memory5k-yprwQ7/evidence.npy:/evidence.npy:ro" \
  -v "$root/town15-sd-memory5k-yprwQ7/cache.json:/evidence.json:ro" \
  -v "$root/town15-geometry-v4-xWjDrV:/v4:ro" -v "$root/train:/archive/train:ro" \
  -v "$root/town15-topology-v11-EyMMHs:/v11:ro" \
  -v "$root/metis-map-v1-im92Rpa9:/v1:ro" \
  -v "$root/expert/train:/experts:ro" -v "$PWD/data/bev-semantic-sites-v2/test:/sites:ro" \
  -v "$root/metis-map-v2-CcaR5B3f:/v2:ro" \
  -v "$root/metis-map-v3-mYPfSVH2:/v3:ro" \
  -v "/mnt/DATA/optimus-town15/metis-map-v4-cZ1z0QUz:/baseline:ro" \
  -v "/mnt/DATA/optimus-town15/metis-map-v5-yla8lf5R:/five:ro" \
  -v "$work:/results" --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" "$@" 2>&1 | tee -a "$work/$stage.log"

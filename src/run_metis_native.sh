#!/usr/bin/env bash
# Offline. Never mount a writable copy of the source or the input recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${METIS_NATIVE_RUN:?create a new metis-native-XXXXXXXX directory first}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == metis-native-* ]]
scale="$PWD/data/bev-semantic-sites-v2/town15-scale"
prior="$root/metis-head-b-POrxIOh8"
mkdir -p "$work/viewer"
stage=${1:?supply head stage}
shift
detached=()
case "$stage" in
    pipeline) args=(pipeline_metis_native.py) ; detached=(-d) ;;
    serve)
        if [[ ! -f "$work/viewer/index.html" ]]; then
            cp src/metis_native.html "$work/viewer/index.html"
        fi
        name="optimus-$(basename "$work")-viewer"
        docker run --init --rm --pull never --name "$name" -d --read-only --cap-drop ALL \
          --user "$(id -u):$(id -g)" --cpus 1 --memory 256m -e NVIDIA_VISIBLE_DEVICES=void \
          -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -p 127.0.0.1::8000 \
          -v "$work/viewer:/viewer:ro" --entrypoint python3 optimus-local:bev-dinov3 \
          -m http.server 8000 --bind 0.0.0.0 --directory /viewer
        port=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$name")
        echo "http://127.0.0.1:$port/" | tee "$work/viewer-url.txt"
        exit 0 ;;
    pilot|prepare|sample|preview) args=(prepare_metis_native.py "$stage") ;;
    trial|train) args=(train_metis_native.py "$stage") ;;
    preview-dev|preview-score|dev|held|fresh|old|web|guard) args=(report_metis_native.py "$stage") ;;
    identity) args=(calibrate_native_identity.py) ;;
    extent) args=(audit_metis_native_extent.py) ;;
    test) args=(-m unittest -v test_metis_native) ;;
    *) exit 2 ;;
esac
if [[ "$stage" != pipeline ]]; then
  exec 9>>"$work/$stage.lock"
  flock -n 9 || exit 75
fi
devices=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
docker run "${detached[@]}" --init --rm --pull never --name "optimus-$(basename "$work")-$stage" --network none --read-only --tmpfs /tmp:rw,nosuid,size=1g \
  --cpus 18 --memory 58g --shm-size 1g --user "$(id -u):$(id -g)" \
  "${devices[@]}" -e PYTHONDONTWRITEBYTECODE=1 \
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
  -v "/mnt/DATA/optimus-town15/metis-map-v6-phgqWKJn:/six:ro" \
  -v "$root/metis-map-v7-idVL2VIO:/seven:ro" \
  -v "$prior:/results:ro" -v "$work:/native" --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" "$@" 2>&1 | tee -a "$work/$stage.log"

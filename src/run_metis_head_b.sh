#!/usr/bin/env bash
# Offline. Never mount a writable copy of the source or the input recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${METIS_B_RUN:?create a new metis-head-b-XXXXXXXX directory first}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == metis-head-b-* ]]
scale="$PWD/data/bev-semantic-sites-v2/town15-scale"
stage=${1:?supply head stage}
shift
case "$stage" in
    serve)
        if [[ ! -f "$work/viewer/index.html" ]]; then
            cp src/metis_head_progress.html "$work/viewer/index.html"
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
    audit|warm|pilot|pilot-cd|train|train-cd) args=(train_metis_head_b.py "$stage") ;;
    rank-ab|rank-cd) args=(select_metis_heads.py "${stage#rank-}") ;;
    progress) cp src/metis_head_progress.html "$work/viewer/progress.tmp"; mv "$work/viewer/progress.tmp" "$work/viewer/index.html"; exit 0 ;;
    cpu-ab) args=(cpu_metis_heads.py) ;;
    check-cd|fit-cd|train-continue) args=(cpu_train_metis_heads.py "$stage") ;;
    report-ab|web-ab) args=(score_metis_head_b.py "$stage") ;;
    map-pilot|map-cache) args=(cache_metis_head_map.py "$stage") ;;
    history-cpu-pilot|history-cpu|replay-cpu) args=(predict_metis_heads.py "$stage") ;;
    predict|memory|memory-pilot) args=(predict_metis_heads.py "$stage") ;;
    effects) args=(analyze_metis_head_fields.py) ;;
    dev|report|web|verify) args=(score_metis_head_b.py "$stage") ;;
    test) args=(-m unittest -v test_metis_head_b) ;;
    *) exit 2 ;;
esac
exec 9>>"$work/$stage.lock"
flock -n 9 || exit 75
devices=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
if [[ $stage == pilot* || $stage == train* || $stage == predict || $stage == memory* ]]; then
    apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    if [[ -n $(printf '%s\n' "$apps" | grep -vE '^[0-9]+, /usr/bin/ptyxis, [0-9]+ MiB$|^$' || true) ]]; then
        echo "GPU busy. $apps"
        exit 73
    fi
    devices=(--gpus device=0 -e CUDA_VISIBLE_DEVICES=0)
fi
docker run --init --rm --pull never --name "optimus-$(basename "$work")-$stage" --network none --read-only --tmpfs /tmp:rw,nosuid,size=1g \
  --cpus 20 --memory 104g --shm-size 1g --user "$(id -u):$(id -g)" \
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
  -v "$work:/results" --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" "$@" 2>&1 | tee -a "$work/$stage.log"

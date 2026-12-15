#!/usr/bin/env bash
# Independent CPU experiment. No GPU request, remote access, driving or simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?audit, pilot, encode, smoke, features, train, verify, held, replay, check, export, stats, browser or serve}
shift
run=$(realpath -e "${V11_RUN:?new /mnt/DATA run}")
[[ $run == /mnt/DATA/optimus-town15/town15-topology-v11-* && -d $run ]]
if [[ ! -f "$run/.v11" ]]; then
    [[ $stage == audit && ( -z $(ls -A "$run") || ( $(ls -A "$run") == viewer && -z $(ls -A "$run/viewer") ) ) ]]
    touch "$run/.v11"
fi
mkdir -p "$run/viewer"
case "$stage" in
    audit|pilot|encode) file=cache_topology_v11.py ;;
    features|smoke|train|verify) file=train_topology_v11.py ;;
    held) file=export_held_v11.py ;;
    stats) file=summarize_v11.py ;;
    browser)
        # Optional smoke test using the available core24 Firefox distribution.
        ff=${V11_FF:-/snap/firefox/8929/usr/lib/firefox}
        test -x "$ff/firefox"
        docker run --init --rm --pull never --network none --cpus 3 --memory 3g --shm-size 512m \
          --user "$(id -u):$(id -g)" -e HOME=/tmp -e MOZ_HEADLESS=1 -e PYTHONDONTWRITEBYTECODE=1 \
          -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
          -v "$ff:/ff:ro" -v /snap/gnome-46-2404/current/usr/lib/x86_64-linux-gnu:/gnome:ro \
          -v /snap/core24/current/usr/lib/x86_64-linux-gnu:/core:ro \
          -v /usr/share/fonts:/usr/share/fonts:ro -v /usr/share/locale:/usr/share/locale:ro \
          -v "$run:/work" -v "$PWD/src:/code:ro" -w /work --entrypoint python3 \
          optimus-local:bev-dinov3 -u /code/check_viewer_v11.py "$@"
        exit 0 ;;
    replay|export|check) file=audit_topology_v11.py ;;
    serve)
        cp src/training_v11.html "$run/viewer/training.html"
        if [[ ! -f "$run/viewer/index.html" ]]; then cp src/training_v11.html "$run/viewer/index.html"; fi
        name="optimus-$(basename "$run")-viewer"
        docker run --init --rm -d --pull never --name "$name" --cpus 1 --memory 256m \
            --user "$(id -u):$(id -g)" --read-only --cap-drop ALL \
            -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
            -v "$run/viewer:/viewer:ro" -p 127.0.0.1::8000 --entrypoint python3 \
            optimus-local:bev-dinov3 -m http.server 8000 --bind 0.0.0.0 --directory /viewer
        address=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$name")
        [[ "$address" =~ ^[0-9]+$ ]]
        echo "http://127.0.0.1:$address/" | tee "$run/viewer-url.txt"
        exit 0 ;;
    *) exit 2 ;;
esac
exec 9>>"$run/$stage.lock"
flock -n 9 || exit 75
root=/mnt/DATA/optimus-town15
scale="$PWD/data/bev-semantic-sites-v2/town15-scale"
evidence="$root/town15-sd-memory5k-yprwQ7"
# Mount only the sensor evidence from the older SD experiment. No navigation map.
docker run --init --rm --pull never --name "optimus-topology-v11-$stage" --network none \
  --shm-size 2g --cpus 28 --memory 90g --user "$(id -u):$(id -g)" \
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
  -v "$root/train:/archive/train:ro" \
  -v "$root/town15-topology-v10-Xl56xT:/v10:ro" \
  --entrypoint python3 optimus-local:bev-dinov3 -u "$file" "$stage" "$@" 2>&1 | tee -a "$run/$stage.log"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(realpath -e "${ACS_NATIVE_RUN:?new V1.2 directory required}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v12-* ]]
name=optimus-$(basename "$work")
stage=${1:?audit, local, test, pilot, workers, loader, train, validate, serve}
device=cpu
mkdir -p "$work/web"
case "$stage" in
  audit) test ! -e "$work/manifest.json"; args=(acs_native_data.py) ;;
  local) test ! -e "$work/local-navigation.npz"; args=(acs_v12_local.py) ;;
  test) args=(-m unittest -v test_acs_v12 test_acs_native test_town15_intent test_acs_native_cuda) ;;
  workers) device=cuda; test ! -e "$work/latest.pt"; args=(benchmark_acs_v12.py "${@:2}") ;;
  pilot) test ! -e "$work/latest.pt"
         device=${2:-cuda}
         args=(train_acs_v12.py pilot "$device") ;;
  loader) args=(acs_v12_loader.py test) ;;
  cuda|cpu)
    device=$stage
    args=(train_acs_v12.py train "$device")
    if [[ "$stage" == cuda && -f "$work/worker-count" ]]; then
        count=$(cat "$work/worker-count")
        [[ "$count" == 2 || "$count" == 3 ]]
        args=(acs_v12_loader.py "$count")
    fi ;;
  validate) args=(validate_acs_v12.py) ;;
  train)
    test -s "$work/web/pilot.json"
    exec systemd-run --user --collect --unit="$name" --working-directory="$PWD" \
      --setenv="ACS_NATIVE_RUN=$work" --property=TimeoutStopSec=240 --property=KillMode=mixed \
      /usr/bin/python3 -Bu "$PWD/src/monitor_acs_v12.py" ;;
  serve)
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only \
      --cap-drop ALL --memory 768m --cpus 2 --user "$(id -u):$(id -g)" \
      -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -p 127.0.0.1::8000 \
      -v "$PWD/src/acs_v12.html:/public/index.html:ro" -v "$work/web:/public/log:ro" \
      --entrypoint python3 optimus-local:bev-dinov3 -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0 ;;
  *) exit 2 ;;
esac
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
if [[ "$device" == cuda ]]; then
    python3 -B -c 'import sys; sys.path.insert(0,"src"); from monitor_metis_joint import probe; sys.exit(0 if probe()["allowed"] else 75)'
    flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
fi
case "$stage" in
    local|audit|test) flags+=(-v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro") ;;
esac
quota=24
if [[ "$device" == cpu ]]; then quota=34; fi
docker run --name "$name-$stage" "${flags[@]}" --init --rm --pull never --read-only --network none --tmpfs /tmp:rw,nosuid,size=3g --shm-size 2g --cpus "$quota" --memory 52g --cap-drop ALL --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app \
  -v "$work:/job" \
  -v /mnt/DATA/optimus-town15/acs-native-jHRyq6NW/web/nav-v1/summary.json:/baseline/web/nav-v1/summary.json:ro \
  -v /mnt/DATA/optimus-town15/acs-native-jHRyq6NW/nav-v1:/baseline/nav-v1:ro \
  -v /mnt/DATA/optimus-town15/full-town15-fit-rmDauu:/expert-labels:ro \
  -v /mnt/DATA/optimus-town15/town15-scene-500k-20261212-a:/out:ro \
  -v /mnt/DATA/optimus-town15/train:/archive/train:ro \
  -v /mnt/DATA/optimus-town15/expert/train:/experts:ro \
  -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
  -v /mnt/DATA/optimus-town15/full-town15-fit-rmDauu/manifest.json:/rig.json:ro \
  -v /mnt/DATA/optimus-town15/metis-map-v2-CcaR5B3f/split.json:/split.json:ro \
  -v /mnt/DATA/optimus-town15/metis-map-v3-mYPfSVH2/expanded.json:/expanded.json:ro \
  -v /mnt/DATA/optimus-town15/metis-horizon-5hROzp1h/prepare.json:/order.json:ro \
  -v /mnt/DATA/optimus-town15/metis-joint-Chq8Axsw/acs-full.json:/reference.json:ro \
  -v /mnt/DATA/optimus-town15/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro \
  -v "$PWD/data/bev-semantic-sites-v2/town15-scale/paint-and-routes-1bZ6do/heldout-lock.json:/locks.json:ro" \
  --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" 2>&1 | tee -a "$work/$stage.log"

#!/usr/bin/env bash
# Run with ACS_NATIVE_RUN set to a new /mnt/DATA/optimus-town15/acs-native-XXXXXXXX.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(realpath -e "${ACS_NATIVE_RUN:?set ACS_NATIVE_RUN to the output directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-native-* ]]
name=optimus-$(basename "$work")
stage=${1:?audit, test, pilot, train, compare, benchmark, serve}
device=cpu
mkdir -p "$work/web"
case "$stage" in
  audit) test ! -e "$work/manifest.json"; args=(acs_native_data.py) ;;
  test) args=(-m unittest -v test_acs_native test_acs_native_points test_town15_intent) ;;
  pilot)
    test ! -e "$work/latest.pt"
    device=${2:-cpu}
    args=(train_acs_native.py pilot "$device") ;;
  benchmark)
    snapshot=$(realpath -e "${2:?provide a native checkpoint directory}")
    [[ $(dirname "$snapshot") == /mnt/DATA/optimus-town15 && $(basename "$snapshot") == acs-native-* ]]
    [[ "$snapshot" != "$work" && -s "$snapshot/latest.pt" && ! -e "$work/bench.json" ]]
    if [[ ! -e "$work/manifest.json" ]]; then cp "$snapshot/manifest.json" "$work/manifest.json"; fi
    shift 2
    args=(benchmark_acs_native.py "$@") ;;
  compare)
    choice=${2:-start.pt}
    [[ "$choice" == start.pt || "$choice" == latest.pt ]]
    args=(check_acs_native_context.py "$choice") ;;
  cpu|cuda) device=$stage; args=(train_acs_native.py train "$device") ;;
  train)
    test -s "$work/web/pilot.json"
    exec systemd-run --user --collect --unit="$name" --working-directory="$PWD" \
      --setenv="ACS_NATIVE_RUN=$work" --property=TimeoutStopSec=240 --property=KillMode=mixed \
      /usr/bin/python3 -Bu "$PWD/src/monitor_acs_native.py" ;;
  serve)
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only \
      --cap-drop ALL --memory 768m --cpus 2 --user "$(id -u):$(id -g)" \
      -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -p 127.0.0.1::8000 \
      -v "$PWD/src/acs_native.html:/public/index.html:ro" -v "$work/web:/public/log:ro" \
      --entrypoint python3 optimus-local:bev-dinov3 -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0 ;;
  *) exit 2 ;;
esac
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
if [[ "$device" == cuda ]]; then
    python3 -B -c 'import sys; sys.path.insert(0,"src"); from monitor_metis_joint import probe; sys.exit(0 if probe()["allowed"] else 75)'
    flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
    if [[ "$stage" == cuda && ( -f "$work/cuda-compare.request" || -f "$work/cuda-keep.enabled" || -f "$work/nav-v1/cuda-keep.enabled" ) ]]; then
        args=(acs_native_cuda.py)
    fi
fi
quota=16
# A detached supervisor inherits the verified pilot choice via the run
# directory, even if the invoking shell no longer exports the speed flag.
if [[ -s "$work/fast-pilot.json" || "${ACS_NATIVE_FAST:-0}" == 1 ]] ||
   { [[ -s "$work/web/pilot.json" ]] && grep -Eq '"fast"[[:space:]]*:[[:space:]]*true' "$work/web/pilot.json"; }; then
    flags+=(-e ACS_NATIVE_FAST=1)
    if [[ "$device" == cpu ]]; then quota=32; fi
fi
if [[ "$stage" == benchmark ]]; then
    flags+=(-v "$snapshot:/snapshot:ro")
    quota=48
fi
docker run --name "$name-$stage" "${flags[@]}" --init --rm --pull never --read-only --network none --tmpfs /tmp:rw,nosuid,size=3g --shm-size 2g --cpus "$quota" --memory 40g --cap-drop ALL --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app \
  -v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro" \
  -v "$work:/job" \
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

#!/usr/bin/env bash
# Start one isolated, resumable phase. Only the CPU viewer is published by the existing server.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${FUSION_RUN:-/mnt/DATA/optimus-town15/town15-fusion5k-vFYX6B}
viewer=${FUSION_VIEWER:-/home/chromie/.codex/visualizations/2026/11/28/01a221eb-5d87-7641-aa48-131431d9e3fe/town15-continuation-TQXa9M-browser/town15-fusion5k}
stage=${1:?prepare, encode, fit, pixels, continuity, export or check}
device=${2:-cpu}
extra=()
if [[ $device == cuda ]]; then
    nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
    processes=$(nvidia-smi -i 0 --query-compute-apps=process_name --format=csv,noheader)
    if grep -Ev '^(|/usr/bin/ptyxis|/snap/snapd-desktop-integration/[^,]+)$' <<<"$processes" | grep -q .; then
        echo 'GPU occupied, no processes stopped.'; exit 75
    fi
    extra+=(--gpus device=0)
elif [[ $device == cpu ]]; then extra+=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
else exit 2; fi
shift "$(( $# >= 2 ? 2 : 1 ))"
case $stage in
    prepare|encode) file=prepare_fusion5k.py ;;
    fit|pixels|check) file=train_fusion5k.py ;;
    continuity) file=audit_continuity5k.py ;;
    export) file=export_fusion5k.py ;;
    *) exit 2 ;;
esac
test -d "$out" && test -d "$viewer"
exec 9>>"$out/$stage.lock"
flock -n 9 || exit 75
docker run --init --rm --pull never --name "optimus-fusion5k-$stage" --network none --shm-size 2g \
  --cpus 24 --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$PWD/src:/project:ro" -w /project -v "$PWD/data/bev-v1/maps:/maps:ro" \
  -v "$PWD/data/bev-semantic-sites-v2/town15-scale/operating-e2e:/prior:ro" \
  -v "/mnt/DATA/optimus-town15/town15-scene-500k-20261212-a:/out:ro" -v /mnt/DATA/optimus-town15/full-town15-fit-rmDauu:/cache:ro \
  -v "$out:/run5" -v "$viewer:/viewer" "${extra[@]}" --entrypoint python3 optimus-local:bev-dinov3 \
  -u "$file" "$stage" "$device" "$@" 2>&1 | tee -a "$out/$stage.log"

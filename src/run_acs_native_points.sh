#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(realpath -e "${ACS_P1_RUN:?use an empty /mnt/DATA/optimus-town15/acs-p1-XXXXXXXX directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-p1-* ]]
name=optimus-$(basename "$work")
args=()
run_flags=()
case "${1:-}" in
  pilot) args=(pilot); test ! -e "$work/pilot" ;;
  fit)
    test -s "$work/pilot/best.pt"
    test ! -e "$work/fit"
    run_flags=(--name "$name-fit" -d)
    ;;
  serve)
    test -s "$work/fit/live.json"
    docker run --init --rm -d --pull never --read-only --cap-drop ALL --cpus 1 --memory 256m --user "$(id -u):$(id -g)" --name "$name-viewer" -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -p 127.0.0.1::8000 \
    -v "$PWD/src:/app:ro" \
    -v "$work:/p1:ro" \
    -v /mnt/DATA/optimus-town15/metis-joint-Chq8Axsw/viewer:/e7:ro -e E7=32803 -e LOCATION=32806 -e LIB=32805 --entrypoint python3 optimus-local:bev-dinov3 -B /app/serve_acs_progress.py
    docker port "$name-viewer" 8000
    exit 0 ;;
  *) echo 'pilot | fit | serve' >&2; exit 2 ;;
esac
docker run "${run_flags[@]}" --init --rm --pull never --read-only --network none --tmpfs /tmp:rw,nosuid,size=1g --cpus 6 --memory 12g --cap-drop ALL --user "$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD/src:/app:ro" -w /app \
  -v "$work:/p1" \
  -v /mnt/DATA/optimus-town15/location-topology-9RT8mdmd/manifest.json:/dev.json:ro \
  -v /mnt/DATA/optimus-town15/location-feature-acv1td6U/fit/split.json:/split.json:ro \
  -v /mnt/DATA/optimus-town15/town15-scene-500k-20261212-a:/out:ro \
  -v /mnt/DATA/optimus-town15/train:/archive/train:ro \
  -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
  -v /mnt/DATA/optimus-town15/full-town15-fit-rmDauu/manifest.json:/rig.json:ro --entrypoint python3 optimus-local:bev-dinov3 -u train_acs_native_points.py "${args[@]}"

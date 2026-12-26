#!/usr/bin/env bash
# Publish only the comparison UI, whitelisted data and local camera frames.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$(realpath -e "${ACS13_OUT:?set experiment directory}")
[[ $(dirname "$run") == /mnt/DATA/optimus-town15 && $(basename "$run") == acs-v13-* ]]
base=/mnt/DATA/optimus-town15
name="optimus-$(basename "$run")-viewer"
docker run --name "$name" --init -d --rm --pull never --read-only --cap-drop ALL \
  --cpus 1 --memory 768m --user "$(id -u):$(id -g)" -e OPENBLAS_NUM_THREADS=1 \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -p 127.0.0.1::8000 \
  -v "$PWD/src:/app:ro" -w /app -v "$run:/result:ro" \
  -v "$PWD/docs/acs-bev-v1.3.svg:/architecture.svg:ro" \
  -v "$base/acs-v12-o6VQvZ0l:/job:ro" -v "$base/acs-v12-bias-syL0KNPk/shards.json:/diag/shards.json:ro" \
  -v "$base/town15-scene-500k-20261212-a:/out:ro" \
  -v "$base/train:/archive/train:ro" -v "$base/expert/train:/experts:ro" \
  --entrypoint python3 optimus-local:bev-dinov3 -Bu review_acs_v13.py
docker port "$name" 8000 | tee "$run/viewer.txt"

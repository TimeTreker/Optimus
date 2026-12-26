#!/usr/bin/env bash
# CPU-only V1.3 readout study. Mount V1.2 data read-only and never signal its worker.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$(realpath -e "${ACS13_OUT:?separate /mnt/DATA/optimus-town15/acs-v13-* directory required}")
[[ $(dirname "$run") == /mnt/DATA/optimus-town15 && $(basename "$run") == acs-v13-* ]]
base=/mnt/DATA/optimus-town15
case "${1:-}" in
  cache) args=(cache_acs_v13.py --workers "${WORKERS:-9}" --threads "${THREADS:-1}") ;;
  study) args=(train_acs_v13.py --source native) ;;
  queued-study) args=(-c 'import time, pathlib, os, sys
for i in range(720):
    if pathlib.Path("/result/ready.json").exists():
        os.execv(sys.executable, [sys.executable, "-Bu", "train_acs_v13.py", "--source", "native"])
    time.sleep(15)
sys.exit("waiting for complete feature cache timed out")') ;;
  fast) args=(train_acs_v13.py --source lidar) ;;
  bench) args=(benchmark_acs_v13.py) ;;
  audit) args=(audit_acs_v13.py --source "${SOURCE:-native}") ;;
  pose-paired) args=(check_acs_v13_pose.py --paired) ;;
  pose-check) args=(check_acs_v13_pose.py) ;;
  pose-test) args=(-m unittest -v test_acs_v13_pose) ;;
  test) args=(-m unittest -v test_acs_v13) ;;
  *) echo 'usage: bash src/run_acs_v13.sh {test|cache|fast|study|queued-study|bench|audit|pose-test|pose-check|pose-paired}' >&2; exit 2 ;;
esac
flags=()
if [[ ${DETACH:-0} == 1 ]]; then flags+=(-d); fi
docker run --name "optimus-$(basename "$run")-$1" "${flags[@]}" --init --rm --pull never \
  --network none --read-only --cap-drop ALL --cpus "${CPUS:-14}" --memory 40g \
  --shm-size 1g --tmpfs /tmp:rw,nosuid,size=2g --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD/src:/app:ro" -w /app -v "$run:/result" \
  -v "$base/acs-v12-o6VQvZ0l:/job:ro" -v "$base/acs-v12-bias-syL0KNPk/shards.json:/diag/shards.json:ro" \
  -v "$base/town15-scene-500k-20261212-a:/out:ro" \
  -v "$base/train:/archive/train:ro" -v "$base/expert/train:/experts:ro" \
  -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
  -v "$base/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" \
  -v "$base/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" \
  --entrypoint python3 optimus-local:bev-dinov3 -Bu "${args[@]}"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=${GEO_RUN:-/mnt/DATA/optimus-town15/town15-geometry-v4-xWjDrV}
viewer=${GEO_VIEWER:-/home/chromie/.codex/visualizations/2026/11/28/01a221eb-5d87-7641-aa48-131431d9e3fe/town15-continuation-TQXa9M-browser/town15-geometry-v4}
original=/mnt/DATA/optimus-town15/town15-fusion5k-vFYX6B
stage=${1:?probe, calibrate, test, audit, automatic, protected, export or stream}
shift
case "$stage" in
  probe) entry=probe_geo4.py ;;
  calibrate) entry=calibrate_geo4.py ;;
  audit|automatic|protected) entry=audit_geo4.py ;;
  test) entry=test_geo4.py ;;
  export) entry=export_geo4.py ;;
  stream) entry=stream_location.py ;;
  *) exit 2 ;;
esac
test -d "$run" && test -d "$viewer" && test "$run" != "$original"
exec 9>>"$run/$stage.lock"
flock -n 9 || exit 75
docker run --init --rm --pull never --name "optimus-geo4-$stage" --network none --shm-size 2g \
  --cpus 22 --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  -v "$PWD/src:/project:ro" -w /project -v "$PWD/data/bev-v1/maps:/maps:ro" \
  -v "$PWD/data/bev-semantic-sites-v2/town15-scale/operating-e2e:/prior:ro" \
  -v "/mnt/DATA/optimus-town15/town15-scene-500k-20261212-a:/out:ro" -v /mnt/DATA/optimus-town15/full-town15-fit-rmDauu:/cache:ro \
  -v "$original:/run5:ro" -v "/mnt/DATA/optimus-town15/town15-local-memory-5k-Jud43B:/mem:ro" -v "/mnt/DATA/optimus-town15/town15-sd-memory5k-yprwQ7:/sd:ro" -v "/mnt/DATA/optimus-town15/town15-align5k-WugDHq:/baseline:ro" -v "/mnt/DATA/optimus-town15/town15-geometry-v2-FiLrDv:/v2:ro" -v "/mnt/DATA/optimus-town15/town15-geometry-v3-zherpz:/v3:ro" -v "$run:/align" -v "$viewer:/viewer" --entrypoint python3 optimus-local:bev-dinov3 \
  -u "$entry" "$stage" "$@" 2>&1 | tee -a "$run/$stage.log"

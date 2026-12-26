#!/usr/bin/env bash
# Interleaved perception comparison. The V1.7 and V1.8 artifacts are read-only.
set -euo pipefail
# Parse the complete runner before waiting for any long-lived worker.
run_readout() {
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS19_RUN:?set ACS19_RUN to a new acs-v19-* directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v19-* ]]
root=/mnt/DATA/optimus-town15
base=$root/acs-v12-o6VQvZ0l
control=$root/acs-staged-v14-8kGoNH88
parent=/mnt/DATA/optimus-town15/acs-v15-eeZOF5Dh
first=/mnt/DATA/optimus-town15/acs-v16-a9QOcoE2
full=/mnt/DATA/optimus-town15/acs-v16-full-7yrskocD
prior=/mnt/DATA/optimus-town15/acs-v17-OgNLVEbg
v18=/mnt/DATA/optimus-town15/acs-v18-idkPFZtb
image=optimus-local:bev-dinov3
name=optimus-$(basename "$work")
model=${1:?18 or 19}
[[ $model == 18 || $model == 19 ]]
mode=readout$model
cp "$PWD/src/acs_readout.html" "$work/web/perception.html"
test -s "$work/web/audit.json"
test ! -e "$work/web/$mode/complete.json"
mkdir -p "$work/web/$mode" "$work/$mode"
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
network=(--network none)
resources=(--cpus 14 --memory 24g)
access=ro
extra=(-v "$work/web/$mode:/results" -v "$work/$mode:/data")
args=(probe_acs_v19.py "$model")
docker run -d --name "$name-$mode" "${flags[@]}" --init --rm --pull never --read-only "${network[@]}" \
  --tmpfs /tmp:rw,nosuid,size=3g --shm-size 3g "${resources[@]}" --cap-drop ALL \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app -v "$work:/job:$access" -v "$base:/v12:ro" -v "$control:/control:ro" \
  -v "$v18:/v18:ro" -v "$prior:/v17:ro" -v "$full:/full:ro" -v "$full/packets:/job/packets:ro" -v "$parent:/v15:ro" -v "$first:/first:ro" \
  -v "$base/manifest.json:/job/manifest.json:ro" -v "$base/ego.json:/job/ego.json:ro" \
  -v "$base/ego:/job/ego:ro" -v "$base/navigation.json:/job/navigation.json:ro" \
  -v "$base/local-navigation.npz:/job/local-navigation.npz:ro" \
  -v "$root/acs-native-jHRyq6NW/web/nav-v1/summary.json:/baseline/web/nav-v1/summary.json:ro" \
  -v "$root/acs-native-jHRyq6NW/nav-v1:/baseline/nav-v1:ro" \
  -v "$root/full-town15-fit-rmDauu:/expert-labels:ro" \
  -v "$root/town15-scene-500k-20261212-a:/out:ro" \
  -v "$root/train:/archive/train:ro" -v "$root/expert/train:/experts:ro" \
  -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
  -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" \
  -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" "${extra[@]}" \
  --entrypoint python3 "$image" -u "${args[@]}" 2>&1 | tee -a "$work/$mode.log"

}
{ run_readout "$@"; exit "$?"; }

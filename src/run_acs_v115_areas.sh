#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS115_RUN:?set ACS115_RUN to a new acs-v115-* directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v115-* ]]
root=/mnt/DATA/optimus-town15
base=$root/acs-v12-o6VQvZ0l
control=$root/acs-staged-v14-8kGoNH88
parent=/mnt/DATA/optimus-town15/acs-v15-eeZOF5Dh
first=/mnt/DATA/optimus-town15/acs-v16-a9QOcoE2
full=/mnt/DATA/optimus-town15/acs-v16-full-7yrskocD
prior=/mnt/DATA/optimus-town15/acs-v17-OgNLVEbg
v18=/mnt/DATA/optimus-town15/acs-v18-idkPFZtb
frozen=/mnt/DATA/optimus-town15/acs-v110-AdMTGqfp
v111=/mnt/DATA/optimus-town15/acs-v111-tAuvse0t
v112=/mnt/DATA/optimus-town15/acs-v112-8U7eeg0z
v113=/mnt/DATA/optimus-town15/acs-v113-n0QTRC6o
v114=/mnt/DATA/optimus-town15/acs-v114-fEQUR1V9
v19=/mnt/DATA/optimus-town15/acs-v19-mLsI38oB
image=optimus-local:bev-dinov3
name=optimus-$(basename "$work")

mkdir -p "$work/web/areas"
docker run --name "$name-areas" --init --rm --pull never --read-only --network none \
  --tmpfs /tmp:rw,nosuid,size=1g --tmpfs /review/protect:rw,nosuid,size=1g --cap-drop ALL --cpus 6 --memory 12g \
  -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void -v "$work/web/areas:/areas" -v "$base/ego:/review/ego:ro" \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app -v "$work:/job:ro" -v "$base:/v12:ro" -v "$control:/control:ro" \
  -v "$v114:/v114:ro" -v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro" -v "$root/location-topology-9RT8mdmd/manifest.json:/loc.json:ro" \
  -v "$v113:/v113:ro" -v "$v111:/v111:ro" -v "$v112:/v112:ro" -v "$v112/labels:/job/labels:ro" -v "$frozen:/v110:ro" -v "$v19:/v19:ro" -v "$v18:/v18:ro" -v "$prior:/v17:ro" -v "$full:/full:ro" -v "$full/packets:/job/packets:ro" -v "$parent:/v15:ro" -v "$first:/first:ro" \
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
  -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" \
  --entrypoint python3 "$image" -Bu export_acs_v115_areas.py

#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS157_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v157-* ]]
sim=$work-acq
server=optimus-$(basename "$sim")-town15
if [[ $1 == rgb ]];then server=$server-a;else [[ $1 == laser ]];fi
[[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$server") == "$sim" ]]
docker run --init --rm --pull never --name "$server-collector" --network "container:$server" --read-only --user "$(id -u):$(id -g)" --cap-drop ALL --tmpfs /tmp:size=1g --cpus 6 --memory 6g -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -e CARLA_HOST=127.0.0.1 -e NVIDIA_VISIBLE_DEVICES=void -v "$PWD/src:/app:ro" -w /app -v "$work:/out57" --entrypoint python3 optimus-local:bev-dinov3 -u collect_acs_v157.py "$1" "${2:-18}" 2>&1 |tee -a "$work/$1.log"

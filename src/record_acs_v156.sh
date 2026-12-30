#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS156_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v156-* ]]
export ACS156_PRIMARY=gpu ACS156_PART=1
mkdir -p "$work-acq"
ACS156_RUN="$work-acq" bash src/town15_v156.sh gpu
trap 'ACS156_RUN="$work-acq" bash src/town15_v156.sh stop' EXIT
sleep 20
bash src/collect_acs_v156.sh rgb 1
bash src/collect_acs_v156.sh rgb 18

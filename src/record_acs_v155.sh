#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS155_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v155-* ]]
export ACS155_PRIMARY=gpu ACS155_PART=1
mkdir -p "$work-acq"
ACS155_RUN="$work-acq" bash src/town15_v155.sh gpu
trap 'ACS155_RUN="$work-acq" bash src/town15_v155.sh stop' EXIT
sleep 20
bash src/collect_acs_v155.sh rgb 1
bash src/collect_acs_v155.sh rgb 16

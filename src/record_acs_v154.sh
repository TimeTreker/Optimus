#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS154_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v154-* ]]
export ACS154_PRIMARY=gpu ACS154_PART=1
mkdir -p "$work-acq"
ACS154_RUN="$work-acq" bash src/town15_v154.sh gpu
trap 'ACS154_RUN="$work-acq" bash src/town15_v154.sh stop' EXIT
sleep 20
bash src/collect_acs_v154.sh rgb 1
bash src/collect_acs_v154.sh rgb 20

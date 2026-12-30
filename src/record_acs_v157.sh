#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS157_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v157-* ]]
export ACS157_PRIMARY=gpu ACS157_PART=1
mkdir -p "$work-acq"
ACS157_RUN="$work-acq" bash src/town15_v157.sh gpu
trap 'ACS157_RUN="$work-acq" bash src/town15_v157.sh stop' EXIT
sleep 20
bash src/collect_acs_v157.sh rgb 1
if ! jq -e '[.records[]|select(.variant=="queue" and .valid and .wait>=10 and .low>=10)]|length>0' "$work/web/rgb.json" >/dev/null;then echo "First platoon failed quality audit";exit 2;fi
bash src/collect_acs_v157.sh rgb 21

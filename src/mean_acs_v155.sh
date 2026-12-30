#!/usr/bin/env bash
# One exploratory repeat with a single averaged network and the same four trials.
set -euo pipefail
cd /home/chromie/github/Optimus
source=$(realpath -e "${ACS155_RUN:?}")
[[ $(dirname "$source") == /mnt/DATA/optimus-town15 && $(basename "$source") == acs-v155-* && $source != *-mean ]]
export ACS155_RUN="$source-mean"
mkdir -p "$ACS155_RUN/web"
if [[ ! -s $ACS155_RUN/model.pt ]];then bash src/run_acs_v155.sh mean;fi
if [[ ${1:-} == prepare ]];then exit 0;fi
if [[ ! -s $ACS155_RUN/web/eval.json ]] || ! jq -e .complete "$ACS155_RUN/web/eval.json" >/dev/null;then
    bash src/queue_acs_v155.sh eval
fi
if [[ ! -s $ACS155_RUN/web/comparison.json ]];then
    bash src/queue_acs_v155.sh drive
    bash src/run_acs_v155.sh trace final
fi
bash src/run_acs_v155.sh diagnose final
for mode in drive rolling;do
    sed -i 's/ACS-BEV V1.55 ·/ACS-BEV V1.55 · 等权平均对照 ·/' "$ACS155_RUN/web/$mode/index.html"
done
if [[ ! -e "$source/web/mean" ]];then
    stage=$(mktemp -d "$source/mean-review-XXXXXXXX")
    cp -a "$ACS155_RUN/web/." "$stage/"
    mv "$stage" "$source/web/mean"
fi

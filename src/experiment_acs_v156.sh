#!/usr/bin/env bash
# One fixed protocol. No route outcomes are read by the sampler, model or optimizer.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS156_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v156-* ]]
mkdir -p "$work/web"
exec 9>"$work/session.lock"
flock -n 9 || exit 1
log() { echo "$(date -Is) $*" | tee -a "$work/session.log"; }
cpu() { log "CPU $*"; bash src/run_acs_v156.sh "$@"; }
gpu() { log "GPU $1"; bash src/queue_acs_v156.sh "$1"; }
if [[ ! -s "$work/web/reference.json" ]];then
    if [[ ${1:-} == wait ]];then
        while ! jq -e '.stage=="reference" and .state=="done"' "$work/web/gpu.json" >/dev/null;do
            if grep -q '"state":"failed"' "$work/web/gpu.json";then exit 1;fi
            sleep 6
        done
    elif [[ ! -s "$work/web/mean/rolling/06/run.json" ]];then
        gpu reference
    fi
    cpu ticks reference
fi
if [[ ${1:-} == wait || ${1:-} == review ]];then exit 0;fi
if [[ ! -e "$work/web/rgb.json" ]] || ! jq -e '.records|length==36' "$work/web/rgb.json" >/dev/null;then gpu rgb;fi
cpu audit
if [[ ! -s "$work/model.pt" ]];then gpu joint;fi
if [[ ! -e "$work/web/eval.json" ]] || ! jq -e '.complete' "$work/web/eval.json" >/dev/null;then gpu eval;fi
cpu holdout
if [[ ! -s "$work/web/final.json" ]];then
    gpu final
    cpu ticks final
fi
cpu scorecard
log 'Browser'
bash src/view_acs_v156.sh browser final
log 'Finished'

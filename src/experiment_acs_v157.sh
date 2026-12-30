#!/usr/bin/env bash
# Run-to-milestone driver. Only the calibration split participates in selection.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS157_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v157-* ]]
mkdir -p "$work/web"
exec 9>"$work/session.lock"
flock -n 9 || exit 1
log(){ echo "$(date -Is) $*" |tee -a "$work/session.log"; }
cpu(){ log "CPU $*";bash src/run_acs_v157.sh "$@"; }
gpu(){ log "GPU $*";bash src/queue_acs_v157.sh "$@"; }
if [[ ${1:-} == wait ]];then
    while ! jq -e '.stage=="rgb" and .state=="done"' "$work/web/gpu.json" >/dev/null;do
        if grep -q '"state":"failed"' "$work/web/gpu.json";then exit 1;fi
        sleep 8
    done
fi
if [[ ! -s $work/web/rgb.json ]] || ! jq -e '.records|length==42' "$work/web/rgb.json" >/dev/null;then gpu rgb;fi
if [[ ! -s $work/web/audit.json ]];then cpu audit;fi
for n in 1 2 3 4 5 6; do
    if [[ -s $work/web/milestone.json ]] && jq -e '.frozen' "$work/web/milestone.json" >/dev/null;then break;fi
    if [[ ! -s $work/round-0$n.pt ]];then gpu joint "$n";fi
    if [[ ! -s $work/web/tune-0$n.json ]] || ! jq -e '.complete' "$work/web/tune-0$n.json" >/dev/null;then gpu eval "$n";fi
    cpu milestone "$n"
done
test -s "$work/model.pt"
if [[ ! -s $work/web/eval.json ]] || ! jq -e '.complete' "$work/web/eval.json" >/dev/null;then gpu eval 0;fi
if [[ ! -s $work/web/exposure.json ]];then cpu exposure;fi
cpu report
cpu holdout
if [[ ! -s $work/web/final.json ]];then
    gpu final
    cpu ticks final
fi
cpu results
log 'Browser QA'
bash src/view_acs_v157.sh browser final
log Finished

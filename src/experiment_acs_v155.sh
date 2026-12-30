#!/usr/bin/env bash
# Run once after both collections. Do not reuse mutable baseline or other projects' files.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS155_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v155-* ]]
for mode in laser rgb;do
    jq -e '.records|length==16' "$work/web/$mode.json" >/dev/null
done
exec 9>"$work/session.lock"
flock -n 9 || exit 1
log() { echo "$(date -Is) $*" | tee -a "$work/session.log"; }
gpu() {
    log "GPU $1"
    bash src/queue_acs_v155.sh "$1"
}
cpu() {
    log "CPU $1"
    bash src/run_acs_v155.sh "$@"
}
cpu audit
if [[ ! -s $work/part-warm.pt ]];then cpu initial cpu;fi
if [[ ! -s $work/warm.pt ]];then
    if [[ ! -f $work/web/cache-rgb.json ]] || ! jq -e --slurpfile sample "$work/web/rgb.json" '(.records|length)==([$sample[0].records[] | select(.valid)]|length)' "$work/web/cache-rgb.json" >/dev/null;then
        gpu cache
    fi
    cpu warm cpu
fi
if [[ ! -s $work/model.pt ]];then gpu joint;fi
if [[ ! -f $work/web/eval.json ]] || ! jq -e '.complete' "$work/web/eval.json" >/dev/null;then gpu eval;fi
if [[ ! -e $work/web/comparison.json ]];then
    gpu drive
    cpu trace final
fi
cpu diagnose final
cpu holdout
log 'Review'
bash src/view_acs_v155.sh browser final
for group in drive rolling; do bash src/view_acs_v155.sh browser drive "$group"; done
log 'Finished'

#!/usr/bin/env bash
# Continue in the foreground on CPU when a CUDA handoff loses the device
# during checkpointing. GPU always rechecks availability after taking the lock.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS157_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v157-* ]]
exec 5>"$work/cpu-switch.lock"
flock -n 5 || exit 1
while [[ ! -s $work/model.pt ]];do
    if jq -e '.state=="failed"' "$work/web/gpu.json" >/dev/null;then exit 1;fi
    if jq -e '.stage=="joint" and .state=="waiting"' "$work/web/gpu.json" >/dev/null;then
        n=$(awk '$2=="GPU" && $3=="joint" {n=$4} END{print n}' "$work/session.log")
        if [[ $n =~ ^[1-6]$ && ! -s "$work/round-0$n.pt" ]];then
            bash src/run_acs_v157.sh joint cpu "$n" || { code=$?;if [[ $code != 75 ]];then exit "$code";fi; }
        fi
    fi
    sleep 20
done

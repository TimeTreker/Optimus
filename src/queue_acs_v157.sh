#!/usr/bin/env bash
# Foreground, one experiment. No system timer.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS157_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v157-* ]]
exec 8>"$work/gpu.lock"
flock -n 8 || exit 1
stage=${1:?}
case "$stage" in
    rgb) task=(bash src/record_acs_v157.sh);;

    final) test -s "$work/model.pt"; task=(bash src/run_town15_v157.sh final);;
    joint|eval) number=${2:?};task=(bash src/run_acs_v157.sh "$stage" cuda "${@:2}");;
    *) exit 2;;
esac
state() {
    printf '{"stage":"%s","state":"%s","checked":%s}\n' "$stage" "$1" "$(date +%s)" > "$work/web/gpu.tmp"
    mv "$work/web/gpu.tmp" "$work/web/gpu.json"
}
cpu_pid=
finish_eval(){
    if [[ -n "$cpu_pid" ]];then
        touch "$work/request-eval-cuda"
        wait "$cpu_pid" || return $?
        cpu_pid=
    fi
}
while true; do
    if [[ $stage == joint && -s "$work/round-0$number.pt" ]];then state done;exit 0;fi
    if [[ $stage == eval && ${number:-0} != 0 ]];then
        if [[ -s "$work/web/tune-0$number.json" ]] && jq -e '.complete' "$work/web/tune-0$number.json" >/dev/null;then
            finish_eval
            state done
            exit 0
        fi
        if [[ -n $cpu_pid ]] && ! kill -0 "$cpu_pid" 2>/dev/null;then
            if ! wait "$cpu_pid";then state failed;exit 1;fi
            cpu_pid=
        fi
    fi

    if ACS133_RUN=$work python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe();print(r,flush=True);sys.exit(0 if r.get("allowed") else 75)'; then
        finish_eval
        if [[ $stage == eval && ${number:-0} != 0 && -s "$work/web/tune-0$number.json" ]] && jq -e '.complete' "$work/web/tune-0$number.json" >/dev/null;then state done;exit 0;fi
        state running
        if "${task[@]}";then state done;exit 0;else code=$?;fi
        if [[ $code != 75 ]];then state failed;exit "$code";fi
    fi
    state waiting
    if [[ $stage == eval && ${number:-0} != 0 && -z $cpu_pid ]];then
        if [[ -f "$work/request-eval-cuda" ]];then mv "$work/request-eval-cuda" "$work/eval-ack-$(date +%s)";fi
        bash src/run_acs_v157.sh eval cpu "$number" &
        cpu_pid=$!
    fi
    sleep 300
done

#!/usr/bin/env bash
# Foreground, one experiment. No system timer.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS156_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v156-* ]]
exec 8>"$work/gpu.lock"
flock -n 8 || exit 1
stage=${1:?}
case "$stage" in
    rgb) task=(bash src/record_acs_v156.sh);;
    reference) task=(bash src/run_town15_v156.sh reference);;
    final) test -s "$work/model.pt"; task=(bash src/run_town15_v156.sh final);;
    joint|eval) task=(bash src/run_acs_v156.sh "$stage" cuda);;
    *) exit 2;;
esac
state() {
    printf '{"stage":"%s","state":"%s","checked":%s}\n' "$stage" "$1" "$(date +%s)" > "$work/web/gpu.tmp"
    mv "$work/web/gpu.tmp" "$work/web/gpu.json"
}
while true; do
    if [[ $stage == joint && -s $work/model.pt ]];then state done;exit 0;fi
    if ACS133_RUN=$work python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe();print(r,flush=True);sys.exit(0 if r.get("allowed") else 75)'; then
        state running
        if "${task[@]}";then state done;exit 0;else code=$?;fi
        if [[ $code != 75 ]];then state failed;exit "$code";fi
    fi
    state waiting
    sleep 300
done

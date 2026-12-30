#!/usr/bin/env bash
# One waiting experiment, no recurring scheduler or training changes.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS153_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v153-* ]]
test -s "$work/model.pt"
export ACS133_RUN="$work"
exec 8>"$work/drive-queue.lock"
flock -n 8 || exit 1
notify_state() {
    printf '{"state":"%s","checked":%s}\n' "$1" "$(date +%s)" > "$work/web/gpu.part"
    mv "$work/web/gpu.part" "$work/web/gpu.json"
}
while true; do
    if python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe();print(r,flush=True);sys.exit(0 if r.get("allowed") else 75)'; then
        notify_state ready
        if bash src/run_town15_v153.sh drive; then
            notify_state done
            bash src/view_acs_v153.sh browser drive
            bash src/view_acs_v153.sh browser drive rolling
            exit 0
        else
            code=$?
            if [[ $code != 75 ]]; then notify_state failed; exit "$code"; fi
        fi
    fi
    notify_state waiting
    sleep 300
done

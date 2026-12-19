#!/usr/bin/env bash
# One run, no system-wide daemon, no changes to other containers.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(realpath -e "${METIS_B_RUN:?supply the run path}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == metis-head-b-* ]]
export METIS_B_RUN="$work"
exec 8>>"$work/continue.lock"
flock -n 8 || exit 75
exec >>"$work/continue.log" 2>&1
echo "continue $(date -Iseconds)"
run(){ bash src/run_metis_head_b.sh "$@"; }
idle(){
    local apps live
    apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader) || return 1
    live=$(printf '%s\n' "$apps" | grep -vE '^[0-9]+, /usr/bin/ptyxis, [0-9]+ MiB$|^$' || true)
    [[ -z $live ]]
}
rank(){
    local ep
    for ep in 1 2 3 4 5 6; do
        if [[ -s "$work/expanded/head-1-0$ep.pt" && ! -s "$work/expanded/dev-$ep.json" ]]; then
            run rank-cd "$ep"
        fi
    done
}
[[ -s "$work/check-cd.json" && -s "$work/ranked.json" && -s "$work/graph/info.json" ]]
while [[ ! -s "$work/expanded/trained.json" ]]; do
    : > "$work/request-cpu"
    : > "$work/request-cuda"
    mode=fit-cd
    if idle; then
        if [[ ! -s "$work/pilot-cd.json" ]]; then
            run pilot-cd || { code=$?; if [[ $code != 73 ]]; then exit "$code"; fi; }
        fi
        if [[ -s "$work/pilot-cd.json" ]] && idle; then mode=train-continue; fi
    fi
    echo "$mode $(date -Iseconds)"
    run "$mode" &
    task=$!
    while kill -0 "$task" 2>/dev/null; do
        sleep 25
        if [[ "$mode" == fit-cd ]]; then
            if idle; then echo 1 > "$work/request-cuda"; fi
        else
            # Ask our trainer for a checkpoint on the next block if a competing process appears.
            name="optimus-$(basename "$work")-$mode"
            pids=$(docker top "$name" -eo pid 2>/dev/null | awk 'NR>1{print $1}' || true)
            if [[ -n $pids ]]; then
                while IFS=, read -r pid app mem; do
                    if [[ -n "$pid" && "$app" != " /usr/bin/ptyxis" ]] && ! grep -qx "$pid" <<< "$pids"; then
                        echo 1 > "$work/request-cpu"
                    fi
                done < <(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
            fi
        fi
        rank
    done
    wait "$task" || { code=$?; if [[ $code != 73 ]]; then exit "$code"; fi; }
done
rank
[[ -s "$work/expanded/ranked.json" ]]
if [[ ! -s "$work/history/trained.json" ]]; then
    if [[ ! -s "$work/history/pilot.json" ]]; then
        if idle; then run memory-pilot; else run history-cpu-pilot; fi
    fi
    if idle; then run memory; else run history-cpu; fi
fi
if [[ ! -s "$work/predicted.json" ]]; then
    if idle; then run predict; else run replay-cpu; fi
fi
run report
run effects
run web
echo "done $(date -Iseconds)"

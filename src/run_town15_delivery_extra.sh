#!/usr/bin/env bash
# A second GPU worker collects independent coverage routes while the primary job is active.
set -euo pipefail

capture_dir=$(realpath "${1:?Provide the Town15 capture directory}")
primary_run=$(realpath "${2:?Provide the primary Town15 run directory}")
worker_dir=$(realpath "${3:?Provide the supplemental worker directory}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project=$PWD
results=$(dirname "$primary_run")
[[ $(dirname "$worker_dir") == "$results" ]]
primary_pid=$(cat "$results/active.pid")
compose=(docker compose -p optimus-town15-delivery-extra -f compose.yaml -f compose.bev.yaml)
base=/data/bev-semantic-sites-v2
map=/data/bev-v1/maps/Town15.xodr
suite=/routes/bev-suite-v1
protected=("$suite/town15-bev-03.json" "$suite/town15-bev-06.json" "$suite/town15-bev-07.json")
rejections="/out/$(basename "$primary_run")/rejected.jsonl"

exec 9>"$worker_dir/worker.lock"
flock 9
run=$(mktemp -d "$worker_dir/continuation-XXXXXX")
exec > >(tee -a "$run/workflow.log") 2>&1
printf '%s\n' "$$" > "$run/worker.pid"
mount_path="/out/${run#"$results/"}"
running=0

cleanup() {
    if (( running )); then
        "${compose[@]}" down --remove-orphans
        running=0
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

latest_primary_report() {
    find "$primary_run" -maxdepth 1 -name 'coverage-*-report.json' -print | sort -V | tail -n 1
}

primary_collecting() {
    kill -0 "$primary_pid" 2>/dev/null && ! rg -q '"complete_coverage": true' "$(latest_primary_report)"
}

wait_for_headroom() {
    local free load scene
    while primary_collecting; do
        IFS=, read -r free load < <(nvidia-smi --id=0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        scene=$(docker ps --filter name=chromie-qualification-scene --format '{{.Names}}')
        if (( free >= 18000 && load <= 45 )) && [[ -z $scene ]]; then return; fi
        sleep 15
    done
    return 1
}

batch=0
while primary_collecting; do
    batch=$((batch+1))
    stem="$mount_path/coverage-$batch"
    reserve=$(latest_primary_report)
    reserve="/out/${reserve#"$results/"}"
    docker run --rm --network none --cpus 6 --name optimus-town15-delivery-supplement-plan \
        --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$project/src:/project:ro" -v "$project/data:/data:ro" -v "$project/routes:/routes:ro" \
        -v "$results:/out" -v "$capture_dir:/captures:ro" optimus-local:bev-dinov3 \
        /project/plan_town15_delivery.py --map "$map" --capture /captures --collection "$base" --missions /routes \
        --output "$stem-plan.json" --report "$stem-report.json" --rejections "$rejections" \
        --closed-loop "${protected[@]}" --batch-routes 32 --reserve-plan "${reserve%-report.json}-plan.json"

    report="$run/coverage-$batch-report.json"
    if rg -q '"complete_coverage": true' "$report"; then break; fi
    if rg -q '"planned_routes": 0' "$report"; then
        # The primary batch already has the remaining candidates reserved.
        while primary_collecting && [[ "/out/$(basename "$primary_run")/$(basename "$(latest_primary_report)")" == "$reserve" ]]; do
            sleep 45
        done
        continue
    fi
    if ! wait_for_headroom; then break; fi

    running=1
    "${compose[@]}" up -d --no-build --wait --wait-timeout 300 carla
    "${compose[@]}" run --rm --no-deps --name optimus-town15-delivery-extra-expert \
        --user "$(id -u):$(id -g)" --volume "$capture_dir:/captures" --volume "$results:/out" collector \
        /project/collect_town15_expert.py --plan "$stem-plan.json" --map "$map" --capture /captures/expert \
        --existing-sites "$base/sites.json" --rejections "$rejections" --wall-hz 27 --closed-loop "${protected[@]}"
    cleanup
done

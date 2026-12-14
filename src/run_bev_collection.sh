#!/usr/bin/env bash
set -uo pipefail

output=${BEV_DATA_DIR:-/data/bev-v1}
mkdir -p "$output"
if (( $# == 0 )); then set -- 01 02 03 04 05; fi
failed=0
for id in "$@"; do
    route="/routes/bev-suite-v1/town15-bev-$id.json"
    if [[ -f "$output/$id/manifest.json" ]]; then
        printf 'Already collected %s\n' "$id"
        continue
    fi
    case "$id" in
        01|05) scenario=(--crossing --weather ClearNoon) ;;
        02) scenario=(--crossing --weather CloudyNoon) ;;
        03) scenario=(--weather ClearNoon) ;;
        04) scenario=(--crossing --weather ClearSunset) ;;
        *) printf 'Unknown collection route %s\n' "$id" >&2; failed=1; continue ;;
    esac
    python -u collect.py --route "$route" --output "$output/$id" --speed-kmh 15 \
        --capture-loss 0.04 --max-wall-hz 26 --max-sim-seconds 105 "${scenario[@]}" || failed=1
done
exit "$failed"

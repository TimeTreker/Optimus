#!/usr/bin/env bash
# Dedicated V1.5 single-group run. Never edits the V1.4 baseline or its source.
set -euo pipefail
# Parse the complete runner before waiting for any long-lived worker.
run_acs15_docker() {
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS15_RUN:?set ACS15_RUN to a new acs-v15-* directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v15-* ]]
root=/mnt/DATA/optimus-town15
base=$root/acs-v12-o6VQvZ0l
control=$root/acs-staged-v14-8kGoNH88
loc=$root/location-topology-9RT8mdmd
image=optimus-local:bev-dinov3
name=optimus-$(basename "$work")
mode=${1:?init prepare uncertainty pilot train cuda compare replay serve}
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
network=(--network none)
resources=(--cpus 12 --memory 26g)
access=rw
extra=()
args=(train_acs_v15.py "$mode")
case "$mode" in
 init)
    [[ ! -e "$work/experiment" && ! -e "$work/web" ]]
    mkdir -p "$work/web" "$work/packets"
    cp docs/acs-bev-v1.5.svg "$work/web/architecture.svg"
    cp "$control/web/groups-10k.json" "$work/web/groups-10k.json"
    # The shared training library reads the parent architecture for its loss and initialization.
    printf 'ACS-BEV-V1.4\n' > "$work/architecture"
    printf 'ACS-BEV-V1.5\n' > "$work/experiment"
    exit 0 ;;
 fit|check)
    args=(calibrate_acs_v15.py "$mode")
    extra=(-v "$loc/roads.json:/roads.json:ro" -v "$work/packets:/job/packets:ro")
    if [[ "$mode" == fit ]]; then
        extra+=(-v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro")
    else
        extra+=(-v "$loc/references:/truth:ro" -v "$loc/manifest.json:/location-manifest.json:ro")
    fi ;;
 prepare|uncertainty)
    args=(acs_v15_priors.py "$mode")
    extra=(-v "$loc/roads.json:/roads.json:ro")
    if [[ "$mode" == prepare ]]; then
        [[ ! -e "$work/catalog.json" ]]
        extra+=(-v "$root/metis-joint-jbcXOHXA/sd-review-v1/Town15-sd-review.json:/attributes.json:ro")
    else
        extra+=(-v "$loc/references:/truth:ro" -v "$loc/manifest.json:/location-manifest.json:ro"
          -v "$work/packets:/job/packets:ro")
    fi ;;
 serve)
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only --cap-drop ALL \
      --memory 768m --cpus 2 --user "$(id -u):$(id -g)" "${flags[@]}" -p 127.0.0.1::8000 \
      -v "$PWD/src/acs_v15.html:/public/index.html:ro" -v "$work/web:/public/log:ro" \
      -v "$control/web:/public/v14:ro" --entrypoint python3 "$image" \
      -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0 ;;
 train)
    test -s "$work/web/pilot.json"
    exec systemd-run --user --collect --unit="$name" --working-directory="$PWD" \
      --setenv="ACS15_RUN=$work" --property=TimeoutStopSec=360 --property=KillMode=mixed \
      /usr/bin/python3 -Bu "$PWD/src/monitor_acs_v15.py" ;;
 check_scores) args=(review_acs_v15.py "$mode") ;;
 cuda|compare|scores)
    if [[ "$mode" == scores ]]; then args=(review_acs_v15.py "$mode"); fi
    python3 -B -c 'import sys; sys.path.insert(0,"src");from monitor_metis_joint import probe;sys.exit(0 if probe()["allowed"] else 75)'
    flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
    resources=(--cpus 30 --memory 48g) ;;
 pilot) test ! -e "$work/latest.pt"; args=(test_acs_v15.py) ;;
 verify) args=(verify_acs_v15.py) ;;
 test) args=(-m unittest -v test_acs_v15) ;;
 replay)
    origin=$(cat "$work/viewer-url.txt")
    [[ "$origin" =~ ^127\.0\.0\.1:[0-9]+$ ]]
    network=(-d -p 127.0.0.1::8000 -e STAGED_ORIGIN="http://$origin")
    access=ro
    resources=(--cpus 7 --memory 12g)
    args=(replay_acs_v15.py) ;;
 *) exit 2 ;;
esac
docker run --name "$name-$mode" "${flags[@]}" --init --rm --pull never --read-only "${network[@]}" \
  --tmpfs /tmp:rw,nosuid,size=3g --shm-size 3g "${resources[@]}" --cap-drop ALL \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app -v "$work:/job:$access" -v "$base:/v12:ro" -v "$control:/control:ro" \
  -v "$base/manifest.json:/job/manifest.json:ro" -v "$base/ego.json:/job/ego.json:ro" \
  -v "$base/ego:/job/ego:ro" -v "$base/navigation.json:/job/navigation.json:ro" \
  -v "$base/local-navigation.npz:/job/local-navigation.npz:ro" \
  -v "$root/acs-native-jHRyq6NW/web/nav-v1/summary.json:/baseline/web/nav-v1/summary.json:ro" \
  -v "$root/acs-native-jHRyq6NW/nav-v1:/baseline/nav-v1:ro" \
  -v "$root/full-town15-fit-rmDauu:/expert-labels:ro" \
  -v "$root/town15-scene-500k-20261212-a:/out:ro" \
  -v "$root/train:/archive/train:ro" -v "$root/expert/train:/experts:ro" \
  -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
  -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" \
  -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" "${extra[@]}" \
  --entrypoint python3 "$image" -u "${args[@]}" 2>&1 | tee -a "$work/$mode.log"

if [[ "$mode" == replay ]]; then
    addr=$(docker port "$name-replay" 8000)
    python3 - "$base/manifest.json" "$work/web/groups-10k.json" "$addr" "$work/web/infer.json" <<'CATALOG'
import json,sys,pathlib
m,ix=[json.load(open(p)) for p in sys.argv[1:3]]
tags=set(ix['groups'][0]['tags'])
entries=m['dev']+[e for e in m['train'] if e['tag'] in tags]
assert len(entries)==84
groups={k:[dict(tag=e['tag'],n=e['n']) for e in entries if e['name']==k] for k in ('dev','scale','expert')}
p=pathlib.Path(sys.argv[4])
p.with_suffix('.tmp').write_text(json.dumps(dict(addr=sys.argv[3],groups=groups)))
p.with_suffix('.tmp').replace(p)
CATALOG
fi
}
run_acs15_docker "$@"

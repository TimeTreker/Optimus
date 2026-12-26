#!/usr/bin/env bash
# Interleaved perception comparison. The V1.7 and V1.8 artifacts are read-only.
set -euo pipefail
# Parse the complete runner before waiting for any long-lived worker.
run_acs19_docker() {
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS19_RUN:?set ACS19_RUN to a new acs-v19-* directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v19-* ]]
root=/mnt/DATA/optimus-town15
base=$root/acs-v12-o6VQvZ0l
control=$root/acs-staged-v14-8kGoNH88
parent=/mnt/DATA/optimus-town15/acs-v15-eeZOF5Dh
first=/mnt/DATA/optimus-town15/acs-v16-a9QOcoE2
full=/mnt/DATA/optimus-town15/acs-v16-full-7yrskocD
prior=/mnt/DATA/optimus-town15/acs-v17-OgNLVEbg
v18=/mnt/DATA/optimus-town15/acs-v18-idkPFZtb
image=optimus-local:bev-dinov3
name=optimus-$(basename "$work")
mode=${1:?init test diagnose audit train cuda replay serve review-road}
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
network=(--network none)
resources=(--cpus 12 --memory 26g)
access=rw
extra=()
args=(train_acs_v19.py "$mode")
case "$mode" in
 init)
    [[ ! -e "$work/experiment" && ! -e "$work/web" ]]
    mkdir -p "$work/web" "$work/packets"
    cp "$full/web/"{groups-10k.json,coverage.json,calibration-dev.json,pilot.json,architecture.svg} "$work/web/"
    cp "$full/"{catalog.json,calibration.json,architecture,experiment,head-version} "$work/"
    exit 0 ;;
 serve)
    cp src/acs_readout.html "$work/web/perception.html"
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only --cap-drop ALL \
      --memory 768m --cpus 2 --user "$(id -u):$(id -g)" "${flags[@]}" -p 127.0.0.1::8000 \
      -v "$PWD/src/acs_v19.html:/public/index.html:ro" -v "$work/web:/public/log:ro" \
      -v "$v18/web:/public/v18:ro" -v "$prior/web:/public/v17:ro" -v "$first/web:/public/first:ro" --entrypoint python3 "$image" \
      -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0 ;;
 diagnose|train|review-road)
    job=cuda
    if [[ "$mode" == diagnose ]]; then
      job=audit
    elif [[ "$mode" == review-road ]]; then
      job=road
      test -s "$work/groups/group-004.pt"
      if [[ -s "$work/web/roads/progress.json" ]]; then
        python3 -B -c 'import json,sys; sys.exit(3 if json.load(open(sys.argv[1])).get("completed")==12 else 0)' "$work/web/roads/progress.json"
      fi
    else
      test -s "$work/web/checks.json" && test -s "$work/web/audit.json" || exit 3
    fi
    exec systemd-run --user --collect --unit="$name" --working-directory="$PWD" \
      --setenv="ACS19_RUN=$work" --setenv="ACS19_MODE=$job" --property=TimeoutStopSec=360 --property=KillMode=mixed \
      /usr/bin/python3 -Bu "$PWD/src/monitor_acs_v19.py" ;;
 audit|cuda|road)
    if [[ "$mode" == road ]]; then
      mkdir -p "$work/web/roads" "$work/roads"
      extra=(-v "$work/web/roads:/results" -v "$work/roads:/data" -e PROBE_THREADS=4)
      args=(review_acs_roads.py)
      access=ro
    fi
    if [[ "$mode" == audit ]]; then args=(audit_acs_v19.py); fi
    python3 -B -c 'import sys; sys.path.insert(0,"src");from monitor_metis_joint import probe;sys.exit(0 if probe()["allowed"] else 75)'
    flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
    resources=(--cpus 30 --memory 48g) ;;
 test) args=(test_acs_v19.py) ;;
 replay)
    origin=$(cat "$work/viewer-url.txt")
    [[ "$origin" =~ ^127\.0\.0\.1:[0-9]+$ ]]
    network=(-d -p 127.0.0.1::8000 -e STAGED_ORIGIN="http://$origin")
    access=ro
    resources=(--cpus 7 --memory 12g)
    args=(replay_acs_v19.py) ;;
 *) exit 2 ;;
esac
docker run --name "$name-$mode" "${flags[@]}" --init --rm --pull never --read-only "${network[@]}" \
  --tmpfs /tmp:rw,nosuid,size=3g --shm-size 3g "${resources[@]}" --cap-drop ALL \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app -v "$work:/job:$access" -v "$base:/v12:ro" -v "$control:/control:ro" \
  -v "$v18:/v18:ro" -v "$prior:/v17:ro" -v "$full:/full:ro" -v "$full/packets:/job/packets:ro" -v "$parent:/v15:ro" -v "$first:/first:ro" \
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
tags={t for g in ix['groups'][:4] for t in g['tags']}
entries=m['dev']+[e for e in m['train'] if e['tag'] in tags]
assert len(entries)==206
group={t:g['id'] for g in ix['groups'][:4] for t in g['tags']}
groups={k:[dict(tag=e['tag'],n=e['n'],group=group.get(e['tag'],0)) for e in entries if e['name']==k] for k in ('dev','scale','expert')}
p=pathlib.Path(sys.argv[4])
p.with_suffix('.tmp').write_text(json.dumps(dict(addr=sys.argv[3],groups=groups)))
p.with_suffix('.tmp').replace(p)
CATALOG
fi
}
# Keep the long-running invocation and its exit in a single parsed block.
{ run_acs19_docker "$@"; exit "$?"; }

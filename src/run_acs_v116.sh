#!/usr/bin/env bash
# Interleaved perception comparison. Read-only V1.14 and V1.15 controls.
set -euo pipefail
# Parse the complete runner before waiting for any long-lived worker.
run_acs116_docker() {
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS116_RUN:?set ACS116_RUN to a new acs-v116-* directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v116-* ]]
root=/mnt/DATA/optimus-town15
base=$root/acs-v12-o6VQvZ0l
control=$root/acs-staged-v14-8kGoNH88
parent=/mnt/DATA/optimus-town15/acs-v15-eeZOF5Dh
first=/mnt/DATA/optimus-town15/acs-v16-a9QOcoE2
full=/mnt/DATA/optimus-town15/acs-v16-full-7yrskocD
prior=/mnt/DATA/optimus-town15/acs-v17-OgNLVEbg
v18=/mnt/DATA/optimus-town15/acs-v18-idkPFZtb
frozen=/mnt/DATA/optimus-town15/acs-v110-AdMTGqfp
v111=/mnt/DATA/optimus-town15/acs-v111-tAuvse0t
v112=/mnt/DATA/optimus-town15/acs-v112-8U7eeg0z
v113=/mnt/DATA/optimus-town15/acs-v113-n0QTRC6o
v114=/mnt/DATA/optimus-town15/acs-v114-fEQUR1V9
v115=/mnt/DATA/optimus-town15/acs-v115-hAuwIeSR
v19=/mnt/DATA/optimus-town15/acs-v19-mLsI38oB
image=optimus-local:bev-dinov3
name=optimus-$(basename "$work")
mode=${1:?init audit mini prepare test train cpu cuda evaluate serve replay check summary}
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
network=(--network none)
resources=(--cpus 12 --memory 26g)
access=rw
extra=()
args=(train_acs_v116.py "$mode")
case "$mode" in
 init)
    [[ ! -e "$work/experiment" ]]
    mkdir -p "$work/web/cameras" "$work/labels" "$work/packets"
    cp "$full/web/"{groups-10k.json,coverage.json,calibration-dev.json,pilot.json,architecture.svg} "$work/web/"
    cp "$full/"{catalog.json,calibration.json,architecture,experiment,head-version} "$work/"
    cp "$frozen/web/checks.json" "$work/web/checks.json"
    mkdir -p "$work/web/areas" "$work/web/audit" "$work/protect"
    cp "$PWD/docs/acs-bev-v1.16.svg" "$work/web/architecture.svg"
    cp "$v115/web/protection.json" "$work/web/"
    cp -r "$v115/web/audit/tiles" "$work/web/audit/"
    exit 0 ;;
 serve)
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only --cap-drop ALL \
      --memory 768m --cpus 2 --user "$(id -u):$(id -g)" "${flags[@]}" -p 127.0.0.1::8000 \
      -v "$PWD/src/acs_v116.html:/public/index.html:ro" -v "$work/web:/public/log:ro" \
      -v "$v112/web/cameras:/public/positive:ro" -v "$v113/web/cameras:/public/extra:ro" -v "$v115/web/g4:/public/control:ro" -v "$v115/web/areas:/public/log/areas:ro" -v "$v19/web/readout18/cameras:/public/v19/readout18/cameras:ro" --entrypoint python3 "$image" -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0 ;;
 train)
    job=cuda
    test -s "$work/returns/index.json" && test -s "$work/web/paired-test.json" && test -s "$work/web/checks.json" || exit 3
    exec systemd-run --user --collect --unit="$name" --working-directory="$PWD" \
      --setenv="ACS116_RUN=$work" --setenv="ACS116_MODE=$job" --property=TimeoutStopSec=360 --property=KillMode=mixed \
      /usr/bin/python3 -Bu "$PWD/src/monitor_acs_v116.py" ;;
 cuda)
    python3 -B -c 'import sys; sys.path.insert(0,"src");from monitor_metis_joint import probe;sys.exit(0 if probe()["allowed"] else 75)'
    flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
    resources=(--cpus 30 --memory 48g) ;;
 replay)
    origin=$(cat "$work/viewer-url.txt")
    [[ "$origin" =~ ^127\.0\.0\.1:[0-9]+$ ]]
    network=(-d -p 127.0.0.1::8000 -e STAGED_ORIGIN="http://$origin")
    access=ro
    resources=(--cpus 7 --memory 12g)
    args=(replay_acs_v116.py) ;;
 test) args=(test_acs_v116.py); resources=(--cpus 16 --memory 38g) ;;
 cpu) resources=(--cpus 12 --memory 34g) ;;

 audit) args=(audit_acs_v116.py) ;;
 preview) args=(evaluate_acs_v116.py smoke) ;;
 evaluate) args=(evaluate_acs_v116.py "${2:-base}"); resources=(--cpus 16 --memory 26g) ;;
 mini|prepare) args=(prepare_acs_v116.py "$mode"); resources=(--cpus 22 --memory 40g) ;;
 summary) args=(summary_acs_v116.py "${2:-base}") ;;
 check) args=(check_acs_v116.py "${2:-results}") ;;
 *) exit 2 ;;
esac
docker run --name "$name-$mode" "${flags[@]}" --init --rm --pull never --read-only "${network[@]}" \
  --tmpfs /tmp:rw,nosuid,size=3g --shm-size 3g "${resources[@]}" --cap-drop ALL \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app -v "$work:/job:$access" -v "$base:/v12:ro" -v "$control:/control:ro" \
  -v "$v115:/v115:ro" -v "$v115/protect:/job/protect:ro" -v "$v114:/v114:ro" -v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro" -v "$root/location-topology-9RT8mdmd/manifest.json:/loc.json:ro" \
  -v "$v113:/v113:ro" -v "$v111:/v111:ro" -v "$v112:/v112:ro" -v "$v112/labels:/job/labels:ro" -v "$frozen:/v110:ro" -v "$v19:/v19:ro" -v "$v18:/v18:ro" -v "$prior:/v17:ro" -v "$full:/full:ro" -v "$full/packets:/job/packets:ro" -v "$parent:/v15:ro" -v "$first:/first:ro" \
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
{ run_acs116_docker "$@"; exit "$?"; }

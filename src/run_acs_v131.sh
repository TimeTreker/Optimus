#!/usr/bin/env bash
# Four-group joint perception training. All prior experiments are read-only.
set -euo pipefail
# Parse the complete runner before waiting for any long-lived worker.
run_acs131_docker() {
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS131_RUN:?set ACS131_RUN to a new acs-v131-* directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v131-* ]]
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
v130=/mnt/DATA/optimus-town15/acs-v130-wuXJKJnt
v117=/mnt/DATA/optimus-town15/acs-v117-Oa5cyYXH
v116=/mnt/DATA/optimus-town15/acs-v116-zliuj616
v115=/mnt/DATA/optimus-town15/acs-v115-hAuwIeSR
v19=/mnt/DATA/optimus-town15/acs-v19-mLsI38oB
image=optimus-local:bev-dinov3
name=optimus-$(basename "$work")
mode=${1:?init test train preview serve replay check preflight prepare-all test-more extend}
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
network=(--network none)
resources=(--cpus 12 --memory 26g)
access=rw
labels=$v112/labels
extra=()
args=(train_acs_v131.py "$mode")
case "$mode" in
 init)
    [[ ! -e "$work/experiment" ]]
    mkdir -p "$work/web/cameras" "$work/labels" "$work/packets"
    cp "$full/web/"{groups-10k.json,coverage.json,calibration-dev.json,pilot.json,architecture.svg} "$work/web/"
    cp "$PWD/docs/acs-bev-v1.13.svg" "$work/web/architecture.svg"
    cp "$full/"{catalog.json,calibration.json,architecture,experiment,head-version} "$work/"
    cp "$frozen/web/checks.json" "$work/web/checks.json"
    mkdir -p "$work/web/areas" "$work/web/audit" "$work/protect"
    mkdir -p "$work/returns" "$work/holdout/labels" "$work/web/review"
    cp "$v115/web/protection.json" "$work/web/"
    cp -r "$v115/web/audit/tiles" "$work/web/audit/"
    exit 0 ;;
 serve)
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only --cap-drop ALL \
      --memory 768m --cpus 2 --user "$(id -u):$(id -g)" "${flags[@]}" -p 127.0.0.1::8000 \
      -v "$PWD/src/acs_v131.html:/public/index.html:ro" -v "$work/web:/public/log:ro" -v "$v117/web:/public/old:ro" -v "$v130/web:/public/prior:ro" \
      -v "$v112/web/cameras:/public/positive:ro" -v "$v113/web/cameras:/public/extra:ro" -v "$v115/web/g4:/public/control:ro" -v "$v115/web/areas:/public/log/areas:ro" -v "$v19/web/readout18/cameras:/public/v19/readout18/cameras:ro" --entrypoint python3 "$image" -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0 ;;
 train|extend)
    job=cuda
    unit=$name
    if [[ "$mode" == extend ]]; then job=expanded; unit=$name-expanded; test -s "$work/web/extended-smoke.json"; fi
    test -s "$work/web/tested.json" && test -s "$work/web/checks.json" || exit 3
    exec systemd-run --user --collect --unit="$unit" --working-directory="$PWD" \
      --setenv="ACS131_RUN=$work" --setenv="ACS131_MODE=$job" --property=TimeoutStopSec=360 --property=KillMode=mixed \
      /usr/bin/python3 -Bu "$PWD/src/monitor_acs_v131.py" ;;
 expanded|cuda)
    if [[ "$mode" == expanded ]]; then
      args=(extend_acs_v131.py train)
      labels=$work/extended/labels
      test -s "$work/extended/ready.json"
    fi
    python3 -B -c 'import sys; sys.path.insert(0,"src");from monitor_metis_joint import probe;sys.exit(0 if probe()["allowed"] else 75)'
    flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility --tmpfs /triton:rw,exec,nosuid,nodev,size=192m,mode=1777 -e TRITON_CACHE_DIR=/triton)
    resources=(--cpus 30 --memory 48g)
    ;;
 replay|replay-all)
    if [[ "$mode" == replay-all ]]; then labels=$work/extended/labels; flags+=(-e ACS_EXTENDED=1); fi
    origin=$(cat "$work/viewer-url.txt")
    [[ "$origin" =~ ^127\.0\.0\.1:[0-9]+$ ]]
    network=(-d -p 127.0.0.1::8000 -e STAGED_ORIGIN="http://$origin")
    access=ro
    resources=(--cpus 9 --memory 18g)
    args=(replay_acs_v131.py) ;;
 test) args=(test_acs_v131.py); resources=(--cpus 16 --memory 38g) ;;
 cpu) resources=(--cpus 12 --memory 34g) ;;

 preview) args=(evaluate_acs_v131.py preview); resources=(--cpus 16 --memory 26g) ;;
 test-more) labels=$work/extended/labels;args=(extend_acs_v131.py test); resources=(--cpus 14 --memory 30g) ;;
 overlays) args=(overlay_acs_v131.py);resources=(--cpus 9 --memory 21g) ;;
 prepare-all) args=(scope_acs_v131.py); resources=(--cpus 13 --memory 29g) ;;
 fixed-early|fixed-third)
    if [[ "$mode" == fixed-early ]]; then args=(intermediate_acs_v131.py 2 1)
    else args=(intermediate_acs_v131.py 3); fi
    resources=(--cpus 32 --cpu-shares 256 --memory 32g) ;;
 road-checks|road-pair)
    args=(assess_acs_v131.py "${mode#road-}")
    resources=(--cpus 2 --cpu-shares 128 --memory 6g) ;;
 scale-check|scale-metrics)
    args=(scale_checks_acs_v131.py check)
    if [[ "$mode" == scale-metrics ]]; then
      network=(--network none -d)
      args=(scale_checks_acs_v131.py run)
    fi
    resources=(--cpus 32 --cpu-shares 256 --memory 34g) ;;
 fixed-check) args=(measure_acs_v131.py check); resources=(--cpus 7 --memory 12g) ;;
 fixed-loss)
    network=(--network none -d)
    args=(measure_acs_v131.py run)
    resources=(--cpus 7 --memory 12g) ;;
 preflight) args=(verify_acs_v131.py);resources=(--cpus 12 --memory 24g) ;;
 check) args=(evaluate_acs_v131.py check) ;;
esac
docker run --name "$name-$mode" "${flags[@]}" --init --rm --pull never --read-only "${network[@]}" \
  --tmpfs /tmp:rw,nosuid,size=3g --shm-size 3g "${resources[@]}" --cap-drop ALL \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app -v "$work:/job:$access" -v "$base:/v12:ro" -v "$control:/control:ro" \
  -v "$v130:/v130:ro" -v "$v117:/v117:ro" -v "$v116:/v116:ro" -v "$v116/returns:/job/returns:ro" -v "$v115:/v115:ro" -v "$v115/protect:/job/protect:ro" -v "$v114:/v114:ro" -v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro" -v "$root/location-topology-9RT8mdmd/manifest.json:/loc.json:ro" \
  -v "$v113:/v113:ro" -v "$v111:/v111:ro" -v "$v112:/v112:ro" -v "$labels:/job/labels:ro" -v "$frozen:/v110:ro" -v "$v19:/v19:ro" -v "$v18:/v18:ro" -v "$prior:/v17:ro" -v "$full:/full:ro" -v "$full/packets:/job/packets:ro" -v "$parent:/v15:ro" -v "$first:/first:ro" \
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
  -v "$root/location-feature-acv1td6U/fit/split.json:/p1.json:ro" -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" "${extra[@]}" \
  --entrypoint python3 "$image" -u "${args[@]}" 2>&1 | tee -a "$work/$mode.log"

if [[ "$mode" == replay || "$mode" == replay-all ]]; then
    addr=$(docker port "$name-$mode" 8000)
    index="$work/web/groups-10k.json"; infer="$work/web/infer.json"
    if [[ "$mode" == replay-all ]]; then index="$work/web/extended-plan.json"; infer="$work/web/infer-all.json"; fi
    python3 - "$base/manifest.json" "$index" "$addr" "$infer" <<'CATALOG'
import json,sys,pathlib
m,ix=[json.load(open(p)) for p in sys.argv[1:3]]
groups_selected=ix['groups'] if 'reserved' in ix else ix['groups'][:4]
tags={t for g in groups_selected for t in g['tags']}
entries=m['dev']+[e for e in m['train'] if e['tag'] in tags]
assert len(entries)==(1841 if 'reserved' in ix else 206)
group={t:g['id'] for g in groups_selected for t in g['tags']}
groups={k:[dict(tag=e['tag'],n=e['n'],group=group.get(e['tag'],0)) for e in entries if e['name']==k] for k in ('dev','scale','expert')}
p=pathlib.Path(sys.argv[4])
p.with_suffix('.tmp').write_text(json.dumps(dict(addr=sys.argv[3],groups=groups)))
p.with_suffix('.tmp').replace(p)
CATALOG
fi
}
# Keep the long-running invocation and its exit in a single parsed block.
{ run_acs131_docker "$@"; exit "$?"; }

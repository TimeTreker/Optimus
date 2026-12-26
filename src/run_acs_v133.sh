#!/usr/bin/env bash
# V1.31 is an immutable input. Only /trial is writable by the training job.
set -euo pipefail
run_acs133_docker() {
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS133_RUN:?set ACS133_RUN to a fresh acs-v133 directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v133-* ]]
ref=/mnt/DATA/optimus-town15/acs-v131-NFZhILrK
test -f "$ref/web/review/e45/g4-done.json"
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
mode=${1:?test train cuda prepare references audit report forecast iotest build serve replay}
case "$mode" in
 build)
    docker run --rm --pull never --network none --read-only --user "$(id -u):$(id -g)" \
      -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -v "$PWD/src:/app:ro" -w /app \
      -v "$work:/trial:rw" -v "$root/acs-v132-YBtSBmVV/web:/previous:ro" -v "$PWD/docs:/design:ro" --entrypoint python3 "$image" -B build_acs_v133_viewer.py
    exit 0 ;;
 serve)
    test -s "$work/index.html"
    mkdir -p "$work/web"
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only --cap-drop ALL \
      --memory 1g --cpus 3 --user "$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -p 127.0.0.1::8000 \
      -v "$work/index.html:/public/index.html:ro" -v "$work/web:/public/trial:ro" -v "$ref/web:/public/log:ro" -v "$v117/web:/public/old:ro" -v "$v130/web:/public/prior:ro" \
      -v "$v112/web/cameras:/public/positive:ro" -v "$v113/web/cameras:/public/extra:ro" -v "$v115/web/g4:/public/control:ro" -v "$v115/web/areas:/public/log/areas:ro" -v "$v19/web/readout18/cameras:/public/v19/readout18/cameras:ro" --entrypoint python3 "$image" -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0 ;;
 train)
    test -f "$work/web/preflight.json"
    if [[ ! -s "$work/web/references.json" ]]; then bash "$0" references; fi
    exec systemd-run --user --collect --unit="$name" --working-directory="$PWD" \
      --setenv="ACS133_RUN=$work" --property=TimeoutStopSec=360 --property=KillMode=mixed \
      /usr/bin/python3 -Bu "$PWD/src/monitor_acs_v133.py" ;;
 test|prepare|references|audit|report|replay|cuda|iotest|forecast)
    flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
    network=(--network none)
    resources=(--cpus 14 --memory 30g)
    labels=$ref/extended/labels
    mount=rw
    extra=()
    args=(train_acs_v133.py "$mode")
    if [[ "$mode" == replay ]]; then
      origin=$(cat "$work/viewer-url.txt")
      [[ "$origin" =~ ^127\.0\.0\.1:[0-9]+$ ]]
      mount=ro
      network=(-d -p 127.0.0.1::8000 -e STAGED_ORIGIN="http://$origin")
      args=(replay_acs_v133.py)
    fi
    if [[ "$mode" == prepare ]]; then args=(prepare_acs_v133.py "${2:-full}");resources=(--cpus 20 --memory 26g); fi
    if [[ "$mode" == test ]]; then args=(test_acs_v133.py); fi
    if [[ "$mode" == iotest ]]; then args=(pipeline_acs_v133.py test); fi
    if [[ "$mode" == report ]]; then args=(report_acs_v133.py "${2:?4 or 45}"); fi
    if [[ "$mode" == audit ]]; then args=(audit_acs_v133.py "${2:?4 or 45}"); fi
    if [[ "$mode" == references ]]; then args=(references_acs_v133.py); fi
    if [[ "$mode" == forecast ]]; then
      labels=$work/reference-index
      args=(forecast_audit_acs_v133.py)
      resources=(--cpus 10 --memory 24g)
    fi
    if [[ "$mode" == cuda ]]; then
      test -s "$work/web/references.json"
      labels=$work/reference-index
      python3 -B -c 'import sys; sys.path.insert(0,"src");from monitor_metis_joint import probe;sys.exit(0 if probe()["allowed"] else 75)'
      args=(train_acs_v133.py cuda)
      if [[ -s "$work/web/io-checked.json" && ! -e "$work/serial-only" ]]; then args=(pipeline_acs_v133.py cuda); fi
      flags=(-e PYTORCH_ALLOC_CONF=expandable_segments:True --gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility --tmpfs /triton:rw,exec,nosuid,nodev,size=192m,mode=1777 -e TRITON_CACHE_DIR=/triton)
      resources=(--cpus 36 --memory 62g)
    fi ;;
 *) exit 2 ;;
esac
docker run --name "$name-$mode" "${flags[@]}" --init --rm --pull never --read-only "${network[@]}" \
  --tmpfs /tmp:rw,nosuid,size=3g --shm-size 6g "${resources[@]}" --cap-drop ALL \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app -v "$ref:/job:ro" -v "/mnt/DATA/optimus-town15/acs-v132-YBtSBmVV:/v132:ro" -v "$work:/trial:$mount" -v "$base:/v12:ro" -v "$control:/control:ro" \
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
if [[ "$mode" == replay ]]; then
  addr=$(docker port "$name-$mode" 8000)
  [[ "$addr" =~ ^127\.0\.0\.1:[0-9]+$ ]]
  echo "{\"addr\":\"$addr\"}" > "$work/web/endpoint.json"
  echo "$addr"
fi

}
{ run_acs133_docker "$@"; exit "$?"; }

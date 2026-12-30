#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${ACS154_RUN:?}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == acs-v154-* ]]
trial="$work/recheck"
name=optimus-$(basename "$work")-recheck
image=optimus-local:bev-dinov3
mkdir -p "$trial"
weights=$root/acs-v153-PpZKLoJ9/model.pt

base=(--init --rm --pull never --cap-drop ALL --read-only --tmpfs /tmp:rw,size=1g --shm-size 2g
   --user "$(id -u):$(id -g)" --memory 14g --cpus 9 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1
   -v "$PWD/src:/code:ro" -w /code -v "$PWD/routes:/routes:ro" -v "$weights:/drive.pt:ro"
   -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro"
   -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" -v "$PWD/data/bev-v1/maps:/maps:ro"
   --entrypoint python3)

dest="$trial"
run=drive
sim="$work-recheck"
mkdir -p "$sim"
export ACS154_RUN="$sim" ACS154_PRIMARY=gpu ACS154_PART=1
bash src/town15_v154.sh gpu
trap 'bash src/town15_v154.sh stop' EXIT
server="optimus-$(basename "$sim")-town15-a"
[[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$server") == "$sim" ]]
sleep 20
  for route in 07 06;do
    if [[ -e "$dest/$route/run.json" ]];then continue;fi
    echo "Baseline stationary repeat $route"
    if [[ -d "$dest/$route" ]];then mv "$dest/$route" "$trial/interrupted-$route-$(date +%s)";fi
    mkdir "$dest/$route"
    event=()
    if [[ $route == 06 ]];then event=(--crossing);fi
    if [[ $run == rolling ]];then event+=(--initial-speed 3);fi
    mapfile -t own < <(docker top "$server" -eo pid | tail -n +2)
    ACS133_RUN=$sim python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe(set(map(int,sys.argv[1:])));print(r,flush=True);sys.exit(0 if r.get("allowed") and r["free"]>7000 else 75)' "${own[@]}"
    if ! docker run "${base[@]}" -e ACS154_SERIES="/recording/$route/reading" -v "$dest:/recording" --name "$name-$route" --network "container:$server" -e CARLA_HOST=127.0.0.1 -e CARLA_PORT=2000 \
       --gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility "$image" -u test_bev.py --acs12 \
       --checkpoint /drive.pt --route "/routes/bev-suite-v1/town15-bev-$route.json" --navigation-osm /maps/Town15-navigation.osm \
       --device cuda --replay --output "/recording/$route/run.json" "${event[@]}"; then
       # Preserve and expose failed stationary trials. Allow the next
       # independent route only after a complete, validated stall report.
       jq -e '.result=="stalled" and .model_updates>0 and .model_control_ticks>0 and .traveled_m<1' "$dest/$route/run.json" >/dev/null
       test -s "$dest/$route/camera-frames.json"
       echo "FAILED $run $route: could not drive away, retaining failure for replay"
    fi
  done

#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${ACS155_RUN:?}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == acs-v155-* ]]
trial="$work/repeat"
name=optimus-$(basename "$work")-repeat
image=optimus-local:bev-dinov3
mkdir -p "$trial" "$work/web/repeat"


base=(--init --rm --pull never --cap-drop ALL --read-only --tmpfs /tmp:rw,size=1g --shm-size 2g
   --user "$(id -u):$(id -g)" --memory 14g --cpus 9 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1
   -v "$PWD/src:/code:ro" -w /code -v "$PWD/routes:/routes:ro"
   -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro"
   -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" -v "$PWD/data/bev-v1/maps:/maps:ro"
   --entrypoint python3)
# Two full, independent stationary 07 repetitions. No altered clocks or commands.
sim="$work-repeat"
mkdir -p "$sim"
export ACS155_RUN="$sim" ACS155_PRIMARY=gpu ACS155_PART=1
exec > >(tee -a "$trial/run.log") 2>&1
for file in "$work/model.pt" "$root/acs-v154-6l6paECS/model.pt";do test -s "$file";done
while true;do
    if bash src/town15_v155.sh gpu;then break;else code=$?;fi
    [[ "$code" == 75 ]] || exit "$code"
    sleep 300
done
trap 'bash src/town15_v155.sh stop' EXIT
server="optimus-$(basename "$sim")-town15-a"
[[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$server") == "$sim" ]]
sleep 20
route=07
for run in v154 v155;do
    dest="$work/web/repeat/$run"
    mkdir -p "$dest"
    if [[ $run == v154 ]];then
        weights=$root/acs-v154-6l6paECS/model.pt
        epoch=8
    else
        weights=$work/model.pt
        epoch=6
    fi
    install -m644 "src/metis_town15_${run}.html" "$dest/index.html"
    if [[ -s "$dest/07/run.json" ]];then continue;fi
    if [[ -e "$dest/07" ]];then mv "$dest/07" "$trial/interrupted-$run-$(date +%s)";fi
    echo '{"phase":"driving","route":"07"}' > "$dest/status.json"
    mkdir "$dest/07"
    mapfile -t own < <(docker top "$server" -eo pid | tail -n +2)
    ACS133_RUN=$sim python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe(set(map(int,sys.argv[1:])));print(r,flush=True);sys.exit(0 if r.get("allowed") and r["free"]>7000 else 75)' "${own[@]}"
    if ! docker run "${base[@]}" -v "$weights:/drive.pt:ro" -v "$dest:/recording" --name "$name-$route" --network "container:$server" -e CARLA_HOST=127.0.0.1 -e CARLA_PORT=2000 \
       --gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility "$image" -u test_bev.py --acs12 \
       --checkpoint /drive.pt --route "/routes/bev-suite-v1/town15-bev-$route.json" --navigation-osm /maps/Town15-navigation.osm \
       --device cuda --replay --output "/recording/$route/run.json"; then
       # Preserve and expose failed stationary trials. Allow the next
       # independent route only after a complete, validated stall report.
       jq -e '.result=="stalled" and .model_updates>0 and .model_control_ticks>0 and .traveled_m<1' "$dest/$route/run.json" >/dev/null
       test -s "$dest/$route/camera-frames.json"
       echo "FAILED $run $route: could not drive away, retaining failure for replay"
    fi
    docker run "${base[@]}" --network none -v "$dest:/recording" --name "$name-package" -e NVIDIA_VISIBLE_DEVICES=void "$image" -u export_town15_closed_loop.py /recording --decoder-epoch "$epoch"
    echo '{"phase":"done","route":"07"}' > "$dest/status.json"
done

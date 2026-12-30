#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${ACS153_RUN:?}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == acs-v153-* ]]
trial="$work/drive"
name=optimus-$(basename "$work")-drive
image=optimus-local:bev-dinov3
mkdir -p "$trial"
version=${1:?v12 or v153}
if [[ $version == v12 ]];then
    weights=$root/acs-v12-o6VQvZ0l/epoch-004.pt
    epoch=4
else
    [[ $version == v153 ]]
    weights=$work/model.pt
    epoch=9
fi
test -s "$weights"
name=$name-laser-$version
sim="$work-laser-$version"
mkdir -p "$sim" "$work/web/laser/$version"
export ACS153_RUN="$sim" ACS153_PRIMARY=cpu ACS153_PART=1
base=(--init --rm --pull never --cap-drop ALL --read-only --tmpfs /tmp:rw,size=1g --shm-size 2g
   --user "$(id -u):$(id -g)" --memory 14g --cpus 9 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1
   -v "$PWD/src:/code:ro" -w /code -v "$PWD/routes:/routes:ro" -v "$weights:/drive.pt:ro"
   -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro"
   -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" -v "$PWD/data/bev-v1/maps:/maps:ro"
   --entrypoint python3)

bash src/town15_v153.sh cpu
trap 'bash src/town15_v153.sh stop' EXIT
server="optimus-$(basename "$sim")-town15"
[[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$server") == "$sim" ]]
sleep 16
for run in drive rolling;do
  dest="$work/web/laser/$version/$run"
  mkdir -p "$dest"
  install -m644 src/metis_town15_v153.html "$dest/index.html"
  echo '{"phase":"driving"}' > "$dest/status.json"
  for route in 07 06;do
    if [[ -e "$dest/$route/run.json" ]];then continue;fi
    if [[ -d "$dest/$route" ]];then mv "$dest/$route" "$trial/laser-$version-$run-$route-$(date +%s)";fi
    mkdir "$dest/$route"
    event=()
    if [[ $route == 06 ]];then event=(--crossing);fi
    if [[ $run == rolling ]];then event+=(--initial-speed 3);fi
    if ! docker run "${base[@]}" -v "$dest:/recording" --name "$name-$route" --network "container:$server" -e CARLA_HOST=127.0.0.1 -e CARLA_PORT=2000 \
       -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= "$image" -u test_bev.py --acs12 --native-lidar-only \
       --checkpoint /drive.pt --route "/routes/bev-suite-v1/town15-bev-$route.json" --navigation-osm /maps/Town15-navigation.osm \
       --device cpu --replay --output "/recording/$route/run.json" "${event[@]}" 2>&1 |tee -a "$dest/run.log";then
       jq -e '.result=="stalled" and .model_updates>0 and .model_control_ticks>0 and .traveled_m<1' "$dest/$route/run.json" >/dev/null
    fi
    docker run "${base[@]}" --network none -v "$dest:/recording" --name "$name-package" -e NVIDIA_VISIBLE_DEVICES=void "$image" -u export_town15_closed_loop.py /recording --decoder-epoch "$epoch"
    echo '{"phase":"partial"}' > "$dest/status.json"
  done
  echo '{"phase":"done"}' > "$dest/status.json"
done

#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${ACS154_RUN:?}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == acs-v154-* ]]
trial="$work/drive"
name=optimus-$(basename "$work")-drive
image=optimus-local:bev-dinov3
mkdir -p "$trial" "$work/web/drive"
weights=$work/model.pt

base=(--init --rm --pull never --cap-drop ALL --read-only --tmpfs /tmp:rw,size=1g --shm-size 2g
   --user "$(id -u):$(id -g)" --memory 14g --cpus 9 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1
   -v "$PWD/src:/code:ro" -w /code -v "$PWD/routes:/routes:ro" -v "$weights:/drive.pt:ro"
   -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro"
   -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" -v "$PWD/data/bev-v1/maps:/maps:ro"
   --entrypoint python3)
if [[ $1 == check ]];then
  docker run "${base[@]}" --network none --name "$name-check" -e NVIDIA_VISIBLE_DEVICES=void "$image" -u metis_town15_live.py
  exit 0
fi

select_run() {
  dest="$work/web/$1"
  mkdir -p "$dest"
  install -m644 src/metis_town15_v154.html "$dest/index.html"
}
select_run drive
status() {
   printf '{"phase":"%s","route":"%s","decoder_epoch":8}\n' "$1" "${2:-}" > "$dest/status.part"
   mv "$dest/status.part" "$dest/status.json"
}
if [[ $1 == init ]];then status waiting; select_run rolling; status waiting; exit 0;fi
package() {
  docker run "${base[@]}" --network none -v "$dest:/recording" --name "$name-package" -e NVIDIA_VISIBLE_DEVICES=void "$image" -u export_town15_closed_loop.py /recording --decoder-epoch 8
  if [[ -e $dest/06/run.json && -e $dest/07/run.json ]]; then status done;else status partial; fi
}
if [[ $1 == package ]];then select_run "${2:-drive}"; package;exit;fi
[[ $1 == drive ]]
test -s "$weights"
sim="$work-drive"
mkdir -p "$sim"
export ACS154_RUN="$sim" ACS154_PRIMARY=gpu ACS154_PART=1
mkdir -p "$work/web/rolling"
exec > >(tee -a "$dest/run.log" "$work/web/rolling/run.log") 2>&1
started=0
shutdown() {
  if ((started));then bash src/town15_v154.sh stop; started=0; fi
}
cleanup() {
  code=$?
  trap - EXIT
  if ((code));then status interrupted; fi
  shutdown
  exit "$code"
}
trap cleanup EXIT
if [[ ! -e "$work/web/drive/06/run.json" || ! -e "$work/web/drive/07/run.json" ]];then status starting;fi
bash src/town15_v154.sh gpu
started=1
server="optimus-$(basename "$sim")-town15-a"
[[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$server") == "$sim" ]]
sleep 20
for run in drive rolling;do
  select_run "$run"
  for route in 07 06;do
    if [[ -e "$dest/$route/run.json" ]];then continue;fi
    status driving "$route"
    if [[ -d "$dest/$route" ]];then mv "$dest/$route" "$trial/interrupted-$route-$(date +%s)";fi
    mkdir "$dest/$route"
    event=()
    if [[ $route == 06 ]];then event=(--crossing);fi
    if [[ $run == rolling ]];then event+=(--initial-speed 3);fi
    mapfile -t own < <(docker top "$server" -eo pid | tail -n +2)
    ACS133_RUN=$sim python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe(set(map(int,sys.argv[1:])));print(r,flush=True);sys.exit(0 if r.get("allowed") and r["free"]>7000 else 75)' "${own[@]}"
    if ! docker run "${base[@]}" -v "$trial:/evidence" -e ACS154_FIRST_CAPTURE="/evidence/$run-$route-$(date +%s).npz" -v "$dest:/recording" --name "$name-$route" --network "container:$server" -e CARLA_HOST=127.0.0.1 -e CARLA_PORT=2000 \
       --gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility "$image" -u test_bev.py --acs12 \
       --checkpoint /drive.pt --route "/routes/bev-suite-v1/town15-bev-$route.json" --navigation-osm /maps/Town15-navigation.osm \
       --device cuda --replay --output "/recording/$route/run.json" "${event[@]}"; then
       # Preserve and expose failed stationary trials. Allow the next
       # independent route only after a complete, validated stall report.
       jq -e '.result=="stalled" and .model_updates>0 and .model_control_ticks>0 and .traveled_m<1' "$dest/$route/run.json" >/dev/null
       test -s "$dest/$route/camera-frames.json"
       echo "FAILED $run $route: could not drive away, retaining failure for replay"
    fi
    package
  done
  if [[ ! -s "$dest/replay.json" ]];then package;fi
done
shutdown

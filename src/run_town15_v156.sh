#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${ACS156_RUN:?}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == acs-v156-* ]]
trial="$work/drive"
name=optimus-$(basename "$work")-drive
image=optimus-local:bev-dinov3
mkdir -p "$trial" "$work/web/drive"


base=(--init --rm --pull never --cap-drop ALL --read-only --tmpfs /tmp:rw,size=1g --shm-size 2g
   --user "$(id -u):$(id -g)" --memory 14g --cpus 9 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1
   -v "$PWD/src:/code:ro" -w /code -v "$PWD/routes:/routes:ro"
   -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro"
   -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" -v "$PWD/data/bev-v1/maps:/maps:ro"
   --entrypoint python3)

phase=${1:?}
case "$phase" in
  reference) versions=(v155 v154 mean);;
  final) versions=(v156);;
  *) exit 2;;
esac
sim="$work-$phase"
mkdir -p "$sim"
export ACS156_RUN="$sim" ACS156_PRIMARY=gpu ACS156_PART=1
exec > >(tee -a "$trial/$phase.log") 2>&1
status() {
    printf '{"phase":"%s","route":"%s","decoder_epoch":%s}\n' "$1" "${2:-}" "$epoch" > "$dest/status.part"
    mv "$dest/status.part" "$dest/status.json"
}
started=0
cleanup() {
    code=$?
    trap - EXIT
    if [[ $code != 0 && -n ${dest:-} ]];then status interrupted;fi
    if (( started ));then bash src/town15_v156.sh stop;fi
    exit "$code"
}
trap cleanup EXIT
bash src/town15_v156.sh gpu
started=1
server="optimus-$(basename "$sim")-town15-a"
[[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$server") == "$sim" ]]
sleep 20
for version in "${versions[@]}";do
  case "$version" in
    v154) weights="$root/acs-v154-6l6paECS/model.pt"; epoch=8; label='V1.54';;
    v155) weights="$root/acs-v155-DCagRkws/model.pt"; epoch=6; label='V1.55';;
    mean) weights="$root/acs-v155-DCagRkws-mean/model.pt"; epoch=6; label='V1.55 参数平均';;
    v156) weights="$work/model.pt"; epoch=2; label='V1.56';;
  esac
  test -s "$weights"
  for run in drive rolling;do
    dest="$work/web/$version/$run"
    mkdir -p "$dest"
    sed "s/MODEL_VARIANT/$label/g" src/metis_town15_v156.html > "$dest/index.html"
    for route in 07 06;do
    if [[ -e "$dest/$route/run.json" ]];then continue;fi
    status driving "$route"
    if [[ -d "$dest/$route" ]];then mv "$dest/$route" "$trial/interrupted-$version-$run-$route-$(date +%s)";fi
    mkdir "$dest/$route"
    echo "$(date -Is) $version $run $route"
    printf '{"model":"%s","mode":"%s","route":"%s"}\n' "$version" "$run" "$route" > "$work/web/current.tmp"
    mv "$work/web/current.tmp" "$work/web/current.json"
    event=()
    if [[ $route == 06 ]];then event=(--crossing);fi
    if [[ $run == rolling ]];then event+=(--initial-speed 3);fi
    mapfile -t own < <(docker top "$server" -eo pid | tail -n +2)
    ACS133_RUN=$sim python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe(set(map(int,sys.argv[1:])));print(r,flush=True);sys.exit(0 if r.get("allowed") and r["free"]>7000 else 75)' "${own[@]}"
    if ! docker run "${base[@]}" -v "$weights:/drive.pt:ro" -v "$dest:/recording" --name "$name-$route" --network "container:$server" -e CARLA_HOST=127.0.0.1 -e CARLA_PORT=2000 \
       --gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility "$image" -u test_bev.py --acs12 \
       --checkpoint /drive.pt --route "/routes/bev-suite-v1/town15-bev-$route.json" --navigation-osm /maps/Town15-navigation.osm \
       --device cuda --replay --control-ticks --output "/recording/$route/run.json" "${event[@]}"; then
       # Preserve and expose failed stationary trials. Allow the next
       # independent route only after a complete, validated stall report.
       jq -e '.result=="stalled" and .model_updates>0 and .model_control_ticks>0 and .traveled_m<1' "$dest/$route/run.json" >/dev/null
       test -s "$dest/$route/camera-frames.json"
       echo "FAILED $run $route: could not drive away, retaining failure for replay"
    fi
    docker run "${base[@]}" --network none -v "$dest:/recording" --name "$name-package" -e NVIDIA_VISIBLE_DEVICES=void "$image" -u export_town15_closed_loop.py /recording --decoder-epoch "$epoch"
    status partial
    done
    if [[ ! -s $dest/replay.json ]] || ! jq -e 'length==2' "$dest/replay.json" >/dev/null;then
        docker run "${base[@]}" --network none -v "$dest:/recording" --name "$name-package" -e NVIDIA_VISIBLE_DEVICES=void "$image" -u export_town15_closed_loop.py /recording --decoder-epoch "$epoch"
    fi
    status done
  done
done

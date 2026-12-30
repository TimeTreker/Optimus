#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${ACS155_RUN:?}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == acs-v155-* ]]
name=optimus-$(basename "$work")
stage=${1:?}
mkdir -p "$work/web"
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
case "$stage" in
    mean) [[ "$work" == *-mean ]]; args=(mean_acs_v155.py) ;;
    trace) args=(trace_acs_v155.py "${@:2}") ;;
    diagnose) args=(diagnose_acs_v155.py "${@:2}") ;;
    holdout) args=(held_acs_v155.py) ;;
    audit) args=(audit_acs_v155.py "${@:2}") ;;
    starts) args=(starts_acs_v155.py) ;;
    select) args=(select_acs_v155.py) ;;
    test) args=(-m unittest -v test_acs_v153 test_acs_v155) ;;
    cache|joint|eval|pilot|initial|warm)
        device=${2:-cpu}
        if [[ $stage == joint ]];then
            if [[ $device == cuda ]];then touch "$work/request-cuda";fi
            exec 7>"$work/joint.lock"
            flock -w 220 7 || exit 75
            if [[ -s $work/model.pt ]];then echo "Completed checkpoint present"; exit 0;fi
        fi
        if [[ "$device" == cuda ]]; then
            own=()
            if [[ $stage == cache && ${3:-} == rgb && ${ACS155_PIPELINE:-0} == 1 ]];then
                server=$name-acq-town15-a
                [[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$server") == "$work-acq" ]]
                mapfile -t own < <(docker top "$server" -eo pid | tail -n +2)
            fi
            ACS133_RUN=$work python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe(set(map(int,sys.argv[1:])) or None);print(r);sys.exit(0 if r.get("allowed") and r["free"]>17000 else 75)' "${own[@]}"
            flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
        fi
        args=(train_acs_v155.py "$stage" "$device")
        if [[ $stage == cache ]];then args=(cache_acs_v155.py "$device" "${@:3}");fi ;;
    *) exit 2 ;;
esac
if [[ $stage == cache ]];then name=$name-$3;fi
if [[ $work == *-mean ]];then
    source=${work%-mean}
    flags+=(-v "$source/model.pt:/source.pt:ro")
    for folder in rgb features corridors.json;do
        [[ -e "$source/$folder" ]]
        flags+=(-v "$source/$folder:/out55/$folder:ro")
    done
fi
docker run --init --pull never --rm --name "$name-$stage" --network none --read-only --tmpfs /tmp:rw,size=3g --shm-size 4g --cap-drop ALL --memory 48g --cpus 24 --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 "${flags[@]}" \
 -v "$PWD/src:/app:ro" -w /app -v "$work:/out55" -v "$root/acs-v154-6l6paECS:/out54:ro" -v "$root/acs-v153-PpZKLoJ9:/out53:ro" -v "$root/acs-v152-CFazHC9m/web:/base:ro" \
 -v "$root/acs-v12-o6VQvZ0l:/job:ro" -v "$root/acs-v13-pwwUtfDw:/cache:ro" \
 -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" \
 -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" \
 -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
 -v "$PWD/data/bev-v1/maps:/maps:ro" -v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro" \
 -v "$PWD/routes:/routes:ro" -v "$PWD/data/bev-semantic-sites-v2/town15-scale/paint-and-routes-1bZ6do/heldout-lock.json:/locks.json:ro" -v "$PWD/data/bev-semantic-sites-v2/town15-scale/routes.json:/paths.json:ro" -v "$root/train:/archive/train:ro" \
 -v "$root/expert/train:/experts:ro" -v "$root/town15-scene-500k-20261212-a:/out:ro" \
 --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" 2>&1 | tee -a "$work/$stage.log"

#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${ACS157_RUN:?}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == acs-v157-* ]]
name=optimus-$(basename "$work")
stage=${1:?}
mkdir -p "$work/web"
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
case "$stage" in
    check) args=(-c 'import ast,pathlib; files=list(pathlib.Path(".").glob("*v15[3-7]*.py"))+[pathlib.Path(k) for k in ["export_town15_closed_loop.py","metis_town15_live.py","test_bev.py"]]; [ast.parse(p.read_bytes(),filename=str(p)) for p in files];print("checked",len(files))');;
    schedule) args=(-c 'from data_acs_v157 import schedule;print(len(schedule(1)))');;
    census|prepare|coverage|exposure|report|results|milestone) args=("${stage}_acs_v157.py" "${@:2}") ;;
    scorecard) args=(scorecard_acs_v157.py "${@:2}") ;;
    holdout) args=(held_acs_v157.py) ;;
    ticks) args=(diagnose_acs_v157.py "${@:2}") ;;
    audit) args=(audit_acs_v157.py) ;;
    test) args=(-m unittest -v test_acs_v153 test_acs_v156 test_acs_v157) ;;
    joint|eval|pilot)
        device=${2:-cpu}
        if [[ $stage == joint ]];then
            if [[ $device == cuda ]];then touch "$work/request-cuda";fi
            exec 7>"$work/joint.lock"
            flock -w 390 7 || exit 75
            if [[ $device == cpu && -e "$work/request-cuda" ]];then
                jq -e '.stage=="joint" and .state=="waiting"' "$work/web/gpu.json" >/dev/null || exit 75
                mv "$work/request-cuda" "$work/ack-$(date +%s)"
            fi
            if [[ -s "$work/round-$(printf %02d "${3:?}").pt" ]];then echo "Completed checkpoint present"; exit 0;fi
        fi
        if [[ "$device" == cuda ]]; then
            own=()
            ACS133_RUN=$work python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe(set(map(int,sys.argv[1:])) or None);print(r);sys.exit(0 if r.get("allowed") and r["free"]>17000 else 75)' "${own[@]}"
            flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
        fi
        args=(train_acs_v157.py "$stage" "$device" "${@:3}")
        ;;
    *) exit 2 ;;
esac
docker run --init --pull never --rm --name "$name-$stage" --network none --read-only --tmpfs /tmp:rw,size=3g --shm-size 4g --cap-drop ALL --memory 48g --cpus 24 --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 "${flags[@]}" \
 -v "$PWD/src:/app:ro" -w /app -v "$work:/out57" -v "$root/acs-v156-M7v7iklN:/out56:ro" -v "$root/acs-v155-DCagRkws:/out55:ro" -v "$root/acs-v155-DCagRkws-mean:/mean:ro" -v "$root/acs-v154-6l6paECS:/out54:ro" -v "$root/acs-v153-PpZKLoJ9:/out53:ro" -v "$root/acs-v152-CFazHC9m/web:/base:ro" \
 -v "$root/acs-v12-o6VQvZ0l:/job:ro" -v "$root/acs-v13-pwwUtfDw:/cache:ro" \
 -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" \
 -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" \
 -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
 -v "$PWD/data/bev-v1/maps:/maps:ro" -v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro" \
 -v "$PWD/routes:/routes:ro" -v "$PWD/data/bev-semantic-sites-v2/town15-scale/paint-and-routes-1bZ6do/heldout-lock.json:/locks.json:ro" -v "$PWD/data/bev-semantic-sites-v2/town15-scale/routes.json:/paths.json:ro" -v "$root/train:/archive/train:ro" \
 -v "$root/expert/train:/experts:ro" -v "$root/town15-scene-500k-20261212-a:/out:ro" \
 --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" 2>&1 | tee -a "$work/$stage.log"

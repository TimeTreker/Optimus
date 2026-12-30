#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${ACS153_RUN:?}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == acs-v153-* ]]
name=optimus-$(basename "$work")
stage=${1:?}
mkdir -p "$work/web"
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
case "$stage" in
    prepare) args=(route_acs_v153.py) ;;
    audit) args=(audit_acs_v153.py) ;;
    routing) args=(inspect_acs_v153.py) ;;
    test) args=(-m unittest -v test_acs_v153) ;;
    warm|joint|eval|pilot|baseline|baselinegpu|warmdev)
        device=${2:-cpu}
        if [[ "$device" == cuda ]]; then
            ACS133_RUN=$work python3 -B -c 'import sys; sys.path.insert(0,"src"); from monitor_metis_joint import probe; sys.exit(0 if probe()["allowed"] else 75)'
            flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
        fi
        args=(train_acs_v153.py "${stage%gpu}" "$device") ;;
    *) exit 2 ;;
esac
docker run --init --pull never --rm --name "$name-$stage" --network none --read-only --tmpfs /tmp:rw,size=3g --shm-size 4g --cap-drop ALL --memory 48g --cpus 24 --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 "${flags[@]}" \
 -v "$PWD/src:/app:ro" -w /app -v "$work:/out53" \
 -v "$root/acs-v12-o6VQvZ0l:/job:ro" -v "$root/acs-v13-pwwUtfDw:/cache:ro" \
 -v "$root/full-town15-fit-rmDauu/manifest.json:/rig.json:ro" \
 -v "$root/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro" \
 -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
 -v "$PWD/data/bev-v1/maps:/maps:ro" -v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro" \
 -v "$PWD/routes:/routes:ro" -v "$root/train:/archive/train:ro" \
 -v "$root/expert/train:/experts:ro" -v "$root/town15-scene-500k-20261212-a:/out:ro" \
 --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" 2>&1 | tee -a "$work/$stage.log"

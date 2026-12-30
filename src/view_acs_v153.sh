#!/usr/bin/env bash
# Local-only report with read-only V1.2 baseline.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS153_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v153-* ]]
root=/mnt/DATA/optimus-town15
baseline=$root/acs-v152-CFazHC9m/web
image=optimus-local:bev-dinov3
name=optimus-$(basename "$work")
mode=${1:?}
mkdir -p "$work/web/baseline/drive" "$work/web/baseline/rolling"
# Activate the same desktop process allow-list as the V1.33 monitor.
export ACS133_RUN="$work"
if [[ "$mode" == serve ]]; then

    install -m 644 "$PWD/src/acs_v153.html" "$work/web/index.html"
    install -m 644 "$PWD/docs/acs-bev-v1.53.svg" "$work/web/architecture.svg"
    echo '<meta http-equiv="refresh" content="0;url=../">' > "$work/web/baseline/index.html"
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only --cap-drop ALL \
      --memory 1g --cpus 3 --user "$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -p 127.0.0.1::8000 \
      -v "$work/web:/public:ro" -v "$baseline/drive:/public/baseline/drive:ro" -v "$baseline/rolling:/public/baseline/rolling:ro" --entrypoint python3 "$image" -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0
fi
if [[ "$mode" == browser ]]; then
    shift
    docker run --rm --init --pull never --network "container:$name-viewer" --cpus 3 --memory 3g --shm-size 512m \
      --user "$(id -u):$(id -g)" -e HOME=/tmp -e MOZ_HEADLESS=1 -e PYTHONDONTWRITEBYTECODE=1 \
      -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
      -v /snap/firefox/8929/usr/lib/firefox:/ff:ro -v /snap/gnome-46-2404/current/usr/lib/x86_64-linux-gnu:/gnome:ro \
      -v /snap/core24/current/usr/lib/x86_64-linux-gnu:/core:ro -v /snap/mesa-2404/current/usr/lib/x86_64-linux-gnu:/mesa:ro \
      -v /usr/share/fonts:/usr/share/fonts:ro -v /usr/share/locale:/usr/share/locale:ro \
      -v "$work:/work" -v "$PWD/src:/code:ro" -w /work --entrypoint python3 "$image" -u /code/check_acs_v153_viewer.py "$@"
    exit 0
fi

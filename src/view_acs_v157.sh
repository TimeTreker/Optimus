#!/usr/bin/env bash
# Local-only report with read-only experiments.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS157_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v157-* ]]
image=optimus-local:bev-dinov3
name=optimus-$(basename "$work")
mode=${1:?}
mkdir -p "$work/web"
if [[ "$mode" == serve ]]; then

    root=/mnt/DATA/optimus-town15/acs-v156-M7v7iklN/web
    mkdir -p "$work/web/v155" "$work/web/v156"
    jq -s '{v155:.[0].v155,v156:.[1].v156}' "$root/reference.json" "$root/final.json" > "$work/web/reference.json"
    install -m 644 "$PWD/src/acs_v157.html" "$work/web/index.html"
    install -m 644 "$PWD/docs/acs-bev-v1.53.svg" "$work/web/architecture.svg"
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only --cap-drop ALL \
      --memory 1g --cpus 3 --user "$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -p 127.0.0.1::8000 \
      -v "$work/web:/public:ro" -v "$root/v155:/public/v155:ro" -v "$root/v156:/public/v156:ro" --entrypoint python3 "$image" -B -m http.server 8000 --directory /public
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
      -v "$work:/work" -v "$PWD/src:/code:ro" -w /work --entrypoint python3 "$image" -u /code/check_acs_v157_viewer.py "$@"
    exit 0
fi

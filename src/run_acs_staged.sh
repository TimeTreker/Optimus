#!/usr/bin/env bash
# Only the new run is writable. V1.2 data and weights are always read-only.
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS_STAGED_RUN:?set the new experiment directory}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-staged-* ]]
name=optimus-$(basename "$work")
base=/mnt/DATA/optimus-town15/acs-v12-o6VQvZ0l
stage=${1:?pilot, groups, one, test, reference, cpu, cuda, train, serve, replay}
mkdir -p "$work/web"
flags=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
network=(--network none)
access=rw
resources=(--cpus 30 --memory 48g)
case "$stage" in
  replay)
    origin=$(cat "$work/viewer-url.txt")
    [[ "$origin" =~ ^127\.0\.0\.1:[0-9]+$ ]]
    network=(-d -p 127.0.0.1::8000 -e STAGED_ORIGIN="http://$origin")
    access=ro
    resources=(--cpus 6 --memory 10g --cpuset-cpus 30-35)
    args=(replay_acs_staged.py) ;;
  train)
    test -s "$work/web/pilot.json"
    exec systemd-run --user --collect --unit="$name" --working-directory="$PWD" \
      --setenv="ACS_STAGED_RUN=$work" --property=TimeoutStopSec=360 --property=KillMode=mixed \
      /usr/bin/python3 -Bu "$PWD/src/monitor_acs_staged.py" ;;
  serve)
    docker run --init --rm -d --pull never --name "$name-viewer" --read-only --cap-drop ALL \
      --memory 768m --cpus 2 --user "$(id -u):$(id -g)" "${flags[@]}" -p 127.0.0.1::8000 \
      -v "$PWD/src/acs_staged.html:/public/index.html:ro" -v "$work/web:/public/log:ro" \
      -v "$base/web:/public/v12:ro" --entrypoint python3 optimus-local:bev-dinov3 \
      -B -m http.server 8000 --directory /public
    docker port "$name-viewer" 8000 | tee "$work/viewer-url.txt"
    exit 0 ;;
  pilot) test ! -e "$work/latest-1.pt"; args=(acs_staged.py) ;;
  groups) args=(acs_shards.py) ;;
  one)
    # An isolated backbone trial always gets its own empty experiment.
    [[ ${2:-} =~ ^([1-9]|[1-3][0-9]|4[0-5])$ ]]
    test ! -e "$work/worker.lock"
    test ! -e "$work/latest-1.pt"
    test ! -e "$work/only-group"
    args=(acs_shards.py)
    ;;
  v14-test) args=(-m unittest -v test_acs_v14) ;;
  group-test) args=(-m unittest -v test_acs_group_review) ;;
  test) args=(-m unittest -v test_acs_staged) ;;
  reference) args=(acs_staged_review.py) ;;
  cpu|cuda)
    test -s "$work/web/pilot.json"
    if [[ "$stage" == cuda ]]; then
      python3 -B -c 'import sys; sys.path.insert(0,"src");from monitor_metis_joint import probe;sys.exit(0 if probe()["allowed"] else 75)'
      flags=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
    fi
    args=(train_acs_staged.py "$stage") ;;
  *) exit 2 ;;
esac
docker run --name "$name-$stage" "${flags[@]}" --init --rm --pull never --read-only "${network[@]}" \
  --tmpfs /tmp:rw,nosuid,size=3g --shm-size 3g "${resources[@]}" --cap-drop ALL \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e CUDA_CACHE_PATH=/tmp \
  -v "$PWD/src:/app:ro" -w /app -v "$work:/job:$access" -v "$base:/v12:ro" \
  -v "$base/manifest.json:/job/manifest.json:ro" -v "$base/ego.json:/job/ego.json:ro" \
  -v "$base/ego:/job/ego:ro" -v "$base/navigation.json:/job/navigation.json:ro" \
  -v "$base/local-navigation.npz:/job/local-navigation.npz:ro" \
  -v /mnt/DATA/optimus-town15/acs-native-jHRyq6NW/web/nav-v1/summary.json:/baseline/web/nav-v1/summary.json:ro \
  -v /mnt/DATA/optimus-town15/acs-native-jHRyq6NW/nav-v1:/baseline/nav-v1:ro \
  -v /mnt/DATA/optimus-town15/full-town15-fit-rmDauu:/expert-labels:ro \
  -v /mnt/DATA/optimus-town15/town15-scene-500k-20261212-a:/out:ro \
  -v /mnt/DATA/optimus-town15/train:/archive/train:ro \
  -v /mnt/DATA/optimus-town15/expert/train:/experts:ro \
  -v "$PWD/data/pretrained/dinov3-vits16-timm:/weights:ro" \
  -v /mnt/DATA/optimus-town15/full-town15-fit-rmDauu/manifest.json:/rig.json:ro \
  -v /mnt/DATA/optimus-town15/acs-p1-hwWIcGm0/fit/best.pt:/points.pt:ro \
  --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" 2>&1 | tee -a "$work/$stage.log"

if [[ "$stage" == one ]]; then
    (set -o noclobber; printf '%s\n' "$2" > "$work/only-group")
fi
if [[ "$stage" == replay ]]; then
    addr=$(docker port "$name-replay" 8000)
    python3 - "$base/manifest.json" "$addr" "$work/web/infer.json" <<'CATALOG'
import json,sys,pathlib
manifest=json.load(open(sys.argv[1]))
groups={key:[{'tag':e['tag'],'n':e['n']} for e in manifest['train']+manifest['dev'] if e['name']==key] for key in ('dev','scale','expert')}
dest=pathlib.Path(sys.argv[3])
dest.with_suffix('.tmp').write_text(json.dumps(dict(addr=sys.argv[2],groups=groups)))
dest.with_suffix('.tmp').replace(dest)
CATALOG
fi

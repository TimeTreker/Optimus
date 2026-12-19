#!/usr/bin/env bash
# Run from the Optimus checkout. A fresh run requires an empty output directory.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/mnt/DATA/optimus-town15
out=$(realpath -e "${LOCATION_RUN:?set LOCATION_RUN to an independent location-topology-XXXXXXXX directory}")
[[ $(dirname "$out") == "$root" && $(basename "$out") == location-topology-* ]]
stage=${1:?prepare, test, replay, score, service or viewer}
shift
image=optimus-local:bev-dinov3
base=(docker run --init --rm --pull never --read-only --tmpfs /tmp:rw,nosuid,size=512m
  --cap-drop ALL --user "$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1
  --entrypoint python3)
code=(-v "$PWD/src:/app:ro" -w /app)
offline=(--network none --cpus 12 --memory 12g)
case "$stage" in
  prepare)
    [[ ! -e "$out/manifest.json" && ! -e "$out/roads.json" ]]
    mkdir -p "$out/predictions"
    exec "${base[@]}" "${code[@]}" "${offline[@]}" -v "$PWD/data/bev-v1/maps:/maps:ro" \
     -v "$root/town15-scene-500k-20261212-a:/out:ro" -v "$root/train:/archive/train:ro" \
     -v "$root/metis-joint-NeUVN37X/viewer:/pred:ro" -v "$root/metis-horizon-5hROzp1h/prepare.json:/split.json:ro" \
     -v "$out:/work" "$image" -u prepare_location_topology.py sd data ;;
  test)
    exec "${base[@]}" "${code[@]}" "${offline[@]}" -v "$out/roads.json:/roads.json:ro" \
      "$image" -u -m unittest -v test_topology_location ;;
  replay)
    [[ ${1:-} =~ ^[a-zA-Z0-9_-]+$ && ! -e "$out/predictions/$1" ]]
    exec "${base[@]}" "${code[@]}" "${offline[@]}" \
      -v "$PWD/data/bev-v1/maps/Town15-navigation.osm:/osm:ro" -v "$out/inputs:/inputs:ro" \
      -v "$out/manifest.json:/manifest.json:ro" -v "$out/roads.json:/roads.json:ro" \
      -v "$out/predictions:/results" "$image" -u replay_topology_location.py "$@" ;;
  score)
    [[ ${1:-} =~ ^[a-zA-Z0-9_-]+$ && ! -e "$out/web-$1" ]]
    exec "${base[@]}" "${code[@]}" "${offline[@]}" -v "$out:/work" \
      "$image" -u score_topology_location.py "$1" ;;
  service|viewer)
    name="optimus-$(basename "$out")-$stage"
    if [[ $stage == service ]]; then
      [[ -f "$out/roads.json" ]]
      args=("${code[@]}" -v "$out/roads.json:/roads.json:ro" "$image" -u topology_location.py --port 8000)
    else
      [[ -f "$out/web-v4/summary.json" && -f "$out/web-v2/summary.json" ]]
      args=(-v "$PWD/src/location_topology.html:/public/index.html:ro"
            -v "$out/web-v2:/public/v2:ro" -v "$out/web-v4:/public/v4:ro"
            -v "$out/inputs:/public/inputs:ro" -v "$out/roads.json:/public/roads.json:ro"
            "$image" -u -m http.server 8000 --directory /public)
    fi
    "${base[@]}" --cpus 2 --memory 1g --name "$name" -d -p 127.0.0.1::8000 "${args[@]}"
    port=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$name")
    echo "http://127.0.0.1:$port/" ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

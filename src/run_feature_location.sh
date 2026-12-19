#!/usr/bin/env bash
# Run from the Optimus checkout. Every model, scoring process and viewer runs in Docker.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/mnt/DATA/optimus-town15
v4=$root/location-topology-9RT8mdmd
horizon=$root/metis-horizon-5hROzp1h
joint=$root/metis-joint-NeUVN37X
archive=$root/metis-joint-pFWDy6mt
quality=$root/metis-map-v2-CcaR5B3f
work=$(realpath -e "${LOCATION_RUN:?set LOCATION_RUN to a new directory under /mnt/DATA/optimus-town15}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == location-feature-* ]]
name=optimus-$(basename "$work")-viewer
docker_opts=(--init --rm --pull never --read-only --cap-drop ALL --user "$(id -u):$(id -g)"
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1)
cpu=(--network none --tmpfs /tmp:rw,nosuid,size=1g --cpus 12 --memory 22g
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1
  -v "$PWD/src:/app:ro" -w /app -v "$work:/runexp" -v "$v4/manifest.json:/manifest.json:ro"
  -v "$v4/roads.json:/roads.json:ro")
inputs=(-v "$v4/inputs:/inputs:ro")
encoder=(-v "$horizon/shards:/shards:ro" -v "$joint/base.pt:/base.pt:ro")
case "${1:-}" in
  test) args=(-m unittest -v test_feature_location test_topology_location) ;;
  pilot|fit)
    cpu+=("${encoder[@]}" -v "$horizon/prepare.json:/split.json:ro"
      -v "$root/town15-scene-500k-20261212-a:/out:ro" -v "$root/train:/archive/train:ro"
      -v "$PWD/data/bev-v1/maps/Town15.xodr:/town.xodr:ro")
    args=(train_sd_location.py "$1") ;;
  quality)
    cpu+=(-v "$quality/features:/quality:ro" -v "$quality/split.json:/origsplit.json:ro")
    args=(location_quality.py) ;;
  smoke|export)
    cpu+=("${encoder[@]}" "${inputs[@]}" -v "$archive/viewer/guarded:/guarded:ro")
    args=(export_location_features.py match road)
    if [[ $1 == smoke ]]; then args+=(pilot); fi ;;
  sanity|first|guarded|consensus)
    cpu+=("${inputs[@]}" -v "$v4/predictions/v4:/previous:ro")
    args=(replay_feature_location.py "$1" evidence)
    if [[ $1 == sanity ]]; then args=(replay_feature_location.py sanity smoke pilot consensus); fi
    if [[ $1 == first ]]; then args+=(initial); fi
    if [[ $1 == consensus ]]; then args+=(consensus); fi ;;
  score)
    cpu+=("${inputs[@]}" -v "$v4/predictions/v4:/previous:ro"
      -v "$v4/references:/references:ro" -v "$joint/viewer/base:/labels:ro")
    args=(score_feature_location.py review evidence first guarded consensus) ;;
  cases) args=(feature_location_cases.py review first guarded consensus) ;;
  serve)
    test -s "$work/review/consensus/summary.json"
    test -s "$work/review/consensus/blind3-pairs.json"
    docker run "${docker_opts[@]}" -d --name "$name" --cpus 2 --memory 1g -p 127.0.0.1::8000 \
      -v "$PWD/src/feature_location.html:/public/index.html:ro" -v "$v4/roads.json:/public/roads.json:ro" \
      -v "$work/review:/public/results:ro" --entrypoint python3 optimus-local:bev-dinov3 \
      -B -m http.server 8000 --directory /public
    docker port "$name" 8000
    exit 0 ;;
  *) echo 'test pilot fit quality smoke sanity export first guarded consensus score cases serve' >&2; exit 2 ;;
esac
exec docker run "${docker_opts[@]}" "${cpu[@]}" --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}"

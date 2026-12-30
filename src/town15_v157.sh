#!/usr/bin/env bash
set -euo pipefail
cd /home/chromie/github/Optimus
work=$(realpath -e "${ACS157_RUN:?}")
[[ $(dirname "$work") == /mnt/DATA/optimus-town15 && $(basename "$work") == acs-v157-* ]]
name=optimus-$(basename "$work")-town15
part=${ACS157_PART:-1}
[[ $part == 1 || $part == 2 ]]
other=$name-a
if [[ $part == 2 ]]; then name=$name-b; else other=$name-b; if [[ ${ACS157_PRIMARY:-cpu} == gpu ]]; then name=$name-a; fi;fi
case "$1" in
 cpu|gpu)
    export ACS133_RUN=$work
    if [[ $1 == gpu ]];then
    own=()
    if [[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$other" 2>/dev/null || true) == "$work" ]];then
        mapfile -t own < <(docker top "$other" -eo pid | tail -n +2)
    fi
    python3 -B -c 'import sys;sys.path.insert(0,"src");from monitor_metis_joint import probe;r=probe(set(map(int,sys.argv[1:])) or None);print(r);sys.exit(0 if r.get("allowed") and r["free"]>15000 else 75)' "${own[@]}"
    flags=(--cpus 32 --memory 23g --device nvidia.com/gpu=all)
    render=(-RenderOffScreen)
    else
        flags=(--cpus 16 --memory 19g -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
        render=(-nullrhi)
    fi
    image=carla-local:1.0-ubuntu24.04
    docker run -d --init --name "$name" --label "optimus.owned=$work" --network none --shm-size=2g --pull never "${flags[@]}" "$image" \
      bash CarlaUnreal.sh "${render[@]}" -ResX=320 -ResY=180 -nosound -notrace -quality-level=Low -carla-rpc-port=2000 -carla-streaming-port=2001 -noraytracing /Game/Carla/Maps/Town15/Town15 \
      '-ini:Engine:[/Script/EngineSettings.GameMapsSettings]:GameDefaultMap=/Game/Carla/Maps/Town15/Town15,[/Script/EngineSettings.GameMapsSettings]:ServerDefaultMap=/Game/Carla/Maps/Town15/Town15' \
      '-ini:Engine:[/Script/Engine.RendererSettings]:r.RayTracing=False,[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=384' \
      '-ExecCmds=r.Streaming.PoolSize 384,r.Nanite.Streaming.StreamingPoolSize 72,r.RenderTargetPoolMin 48,r.Shadow.Virtual.MaxPhysicalPages 512'
    ;;
 stop)
    [[ $(docker inspect -f '{{index .Config.Labels "optimus.owned"}}' "$name") == "$work" ]]
    docker stop -t 15 "$name"
    docker logs "$name" > "$work/town15-$(date +%s).log" 2>&1
    docker rm "$name" ;;
 *) exit 2 ;;
esac

#!/usr/bin/env bash
# Offline. Never mount a writable copy of the source or the input recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/mnt/DATA/optimus-town15
work=$(realpath -e "${METIS_JOINT_RUN:?create a new metis-joint-XXXXXXXX directory first}")
[[ $(dirname "$work") == "$root" && $(basename "$work") == metis-joint-* ]]
scale="$PWD/data/bev-semantic-sites-v2/town15-scale"
prior="$root/metis-head-b-POrxIOh8"
mkdir -p "$work/viewer"
stage=${1:?supply joint stage}
shift
detached=()
horizon=$(realpath -e "${METIS_HORIZON_RUN:?provide the previous six-epoch horizon run}")
[[ $(dirname "$horizon") == "$root" && $(basename "$horizon") == metis-horizon-* ]]
devices=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
network=(--network none)
access=rw
resources=(--cpus 16 --memory 42g)
case "$stage" in
    e7-test|e7-pilot|e7-compare)
        resources=(--cap-drop ALL --cpus 7 --memory 24g -v "$root/metis-joint-pFWDy6mt:/reference:ro")
        args=(check_acs_async.py "$stage")
        if [[ $stage == e7-test ]]; then
            args=(-m unittest -v test_acs_async test_acs_full test_acs_bev test_metis_joint)
        fi ;;
    acs-full-pilot|acs-full-test)
        resources=(--cap-drop ALL --cpus 11 --memory 28g -v "$root/metis-joint-pFWDy6mt:/reference:ro")
        args=(train_acs_full.py pilot)
        if [[ $stage == acs-full-test ]]; then
            args=(-m unittest -v test_acs_full test_acs_bev test_metis_joint)
        fi ;;
    acs-targets|acs-rolling|acs-preview|acs-pilot|acs-pair|acs-serve|acs-check|acs-score)
        resources=(--cap-drop ALL --cpus 9 --memory 24g
            -v "$root/metis-joint-pFWDy6mt:/reference:ro"
            -v "$root/metis-joint-NeUVN37X/viewer:/paired:ro")
        case "$stage" in
            acs-targets) args=(acs_points.py) ;;
            acs-preview) args=(score_acs_bev.py) ;;
            acs-rolling) args=(preview_acs_bev.py); detached=(-d) ;;
            acs-check) args=(-m unittest -v test_acs_bev) ;;
            acs-pilot) args=(train_acs_bev.py pilot) ;;
            acs-pair|acs-score)
                args=(train_acs_bev.py "${stage#acs-}")
                if [[ ${1:-cpu} == cuda ]]; then
                    python3 -B -c 'import sys; sys.path.insert(0,"src"); from monitor_metis_joint import probe; sys.exit(0 if probe()["allowed"] else 75)'
                    devices=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
                fi ;;
            acs-serve)
                args=(serve_acs_bev.py)
                access=ro
                detached=(-d)
                network=(-p "127.0.0.1:${METIS_ACS_PORT:-}:8000")
                resources+=(--cpus 2 --memory 3g) ;;
        esac
        ;;
    nfeature|ndensity|nsubpilot|nsub|nsparse|nalign|nalignpilot|naudit|nscore|ncheck|nserve|nsmoke|nview|ntest)
        parent=$(realpath -e "${METIS_N_PARENT:?choose the previous camera experiment}")
        previous=$(realpath -e "${METIS_M_PREV:?choose the previous query experiment}")
        base=$(realpath -e "${METIS_M_BASE:?choose original experiment}")
        for source in "$parent" "$previous" "$base"; do
            [[ $(dirname "$source") == "$root" && $(basename "$source") == metis-joint-* ]]
        done
        resources=(--cap-drop ALL -v "$parent:/parent:ro" -v "$previous:/previous:ro" -v "$base/viewer:/original:ro")
        case "$stage" in
            nfeature) args=(pilot_feature_slam.py) ;;
            ndensity) args=(pair_lidar_alignment.py) ;;
            nsubpilot) args=(score_local_map.py pilot) ;;
            nsub) args=(score_local_map.py full) ;;
            nsparse) args=(alignment_density.py) ;;
            nalignpilot) args=(score_lidar_alignment.py pilot) ;;
            nalign) args=(score_lidar_alignment.py full) ;;
            naudit) args=(audit_map_losses.py) ;;
            nview) args=(diagnose_context_age.py) ;;
            ntest) args=(-m unittest -v test_local_lidar_map test_guarded_map test_metis_camera_map test_metis_joint test_metis_detail) ;;
            nscore)
                resources+=(--cpus 31 --memory 54g)
                detached=(-d)
                args=(score_metis_query.py guarded)
                ;;
            ncheck) args=(check_guarded_map.py) ;;
            nsmoke) args=(test_guarded_eval.py) ;;
            nserve)
                access=ro
                detached=(-d)
                network=(-p "127.0.0.1:${METIS_N_PORT:-}:8000")
                resources+=(--cpus 3 --memory 5g)
                args=(serve_guarded_map.py)
                ;;
        esac
        ;;
    mserve|mcheck|mpanel|mcal|mprobe|mcamera|mcontext|msmoke)
        prev=$(realpath -e "${METIS_M_PREV:?choose high resolution query experiment}")
        single=$(realpath -e "${METIS_M_SINGLE:?choose camera experiment without inter-view attention}")
        base=$(realpath -e "${METIS_M_BASE:?choose original experiment}")
        for source in "$prev" "$single" "$base"; do
            [[ $(dirname "$source") == "$root" && $(basename "$source") == metis-joint-* ]]
        done
        resources=(--cap-drop ALL -v "$prev:/previous:ro" -v "$single:/isolated:ro" -v "$base/viewer:/original:ro")
        case "$stage" in
            mserve)
                access=ro
                detached=(-d)
                network=(-p "127.0.0.1:${METIS_CAMERA_PORT:-}:8000")
                resources+=(--cpus 3 --memory 5g)
                args=(serve_metis_camera.py)
                ;;
            mprobe|mcheck|msmoke)
                resources+=(--cpus 4 --memory 9g)
                args=(check_metis_camera.py)
                if [[ $stage == msmoke ]]; then args=(test_metis_camera_eval.py); fi
                if [[ $stage == mprobe ]]; then args=(score_camera_calibration.py pilot); fi
                ;;
            mpanel)
                resources+=(--cpus 5 --memory 14g)
                args=(diagnose_view_context.py)
                ;;
            mcal)
                resources+=(--cpus 13 --memory 28g)
                detached=(-d)
                args=(score_camera_calibration.py full)
                ;;
            mcamera|mcontext)
                resources+=(--cpus 17 --memory 37g)
                detached=(-d)
                args=(score_metis_query.py "${stage#m}")
                ;;
        esac
        ;;
    mtest)
        resources=(--cpus 4 --memory 8g --cap-drop ALL)
        args=(-m unittest -v test_metis_camera_map test_metis_detail test_metis_joint)
        ;;
    qhistory)
        detached=(-d)
        resources=(--cpus 1 --memory 3g --cap-drop ALL)
        args=(metis_camera_history.py)
        ;;
    qcoverage)
        resources=(--cpus 1 --memory 3g --cap-drop ALL)
        args=(metis_camera_coverage.py)
        ;;
    qestimate)
        detached=(-d)
        resources=(--cpus 2 --memory 6g --cap-drop ALL)
        args=(check_metis_camera_estimates.py)
        ;;
    qsensors|qmount)
        detached=(-d)
        resources=(--cpus 3 --memory 7g --cap-drop ALL)
        args=(diagnose_metis_calibration.py start)
        if [[ $stage == qmount ]]; then args=(diagnose_metis_calibration.py query); fi
        ;;
    qserve|qcheck|qtest)
        original=$(realpath -e "${METIS_Q_PARENT:?choose original joint run}")
        zero=$(realpath -e "${METIS_Q_ZERO:?choose protected run}")
        for source in "$original" "$zero"; do
            [[ $(dirname "$source") == "$root" && $(basename "$source") == metis-joint-* ]]
        done
        resources=(--cpus 4 --memory 7g --cap-drop ALL -v "$original/viewer:/original:ro" -v "$zero/viewer:/zero:ro")
        if [[ $stage == qserve ]]; then
            access=ro
            detached=(-d)
            network=(-p "127.0.0.1:${METIS_QUERY_PORT:-}:8000")
            args=(serve_metis_query.py)
        elif [[ $stage == qtest ]]; then
            args=(-m unittest -v test_metis_joint test_metis_detail test_metis_query)
        else
            args=(check_metis_query.py)
        fi
        ;;
    qbase|qprotected|qquery)
        resources=(--cpus 23 --memory 46g --cap-drop ALL)
        detached=(-d)
        if [[ $stage == qprotected ]]; then
            zero=$(realpath -e "${METIS_Q_ZERO:?choose protected run}")
            [[ $(dirname "$zero") == "$root" && $(basename "$zero") == metis-joint-* ]]
            resources+=(-v "$zero:/control:ro")
        fi
        args=(score_metis_query.py "${stage#q}")
        ;;
    detailcompare)
        initial=$(realpath -e "${METIS_DETAIL_INITIAL:?set the first gated run}")
        [[ $(dirname "$initial") == "$root" && $(basename "$initial") == metis-joint-* ]]
        [[ -f "$initial/viewer/comparison.json" && -f "$work/viewer/comparison.json" ]]
        access=ro
        resources=(--cpus 2 --memory 4g --cap-drop ALL
            -v "$initial/viewer/comparison.json:/first.json:ro" -v "$work/viewer:/publish:rw")
        args=(evaluate_metis_detail.py "$stage")
        ;;
    detailserve)
        fixed=$(realpath -e "${METIS_DETAIL_FIXED:?choose the matched control}")
        [[ $(dirname "$fixed") == "$root" && $(basename "$fixed") == metis-joint-* ]]
        name="optimus-$(basename "$work")-detail"
        docker run --init --rm --pull never --name "$name" -d --read-only --cap-drop ALL \
            --user "$(id -u):$(id -g)" --cpus 2 --memory 384m -e NVIDIA_VISIBLE_DEVICES=void \
            -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -p "127.0.0.1:${METIS_DETAIL_PORT:-}:8000" \
            -v "$work/viewer:/gated:ro" -v "$fixed/viewer:/fixed:ro" \
            -v "$PWD/src:/project:ro" --entrypoint python3 optimus-local:bev-dinov3 /project/serve_metis_detail.py
        port=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$name")
        echo "http://127.0.0.1:$port/" | tee "$work/detail-url.txt"
        exit 0
        ;;
    detailpilot|detailprobe|detailreport|detailablate)
        access=ro
        references=$(realpath -e "${METIS_DETAIL_REF:?choose a reconstruction run}")
        fixed=$(realpath -e "${METIS_DETAIL_FIXED:?choose the matched control}")
        for source in "$references" "$fixed"; do
            [[ $(dirname "$source") == "$root" && $(basename "$source") == metis-joint-* ]]
        done
        trial="$work/detail-v1"
        if [[ "$stage" == detailpilot ]]; then trial="$work/detail-pilot"; fi
        mkdir -p "$trial"
        resources=(--cpus 13 --memory 27g --cap-drop ALL -v "$trial:/trial:rw"
            -v "$references/reconstruction-v1:/probe:ro" -v "$fixed:/fixed:ro" -v "$work/viewer:/publish:rw")
        args=(evaluate_metis_detail.py "$stage")
        if [[ "$stage" == detailablate ]]; then args=(audit_metis_detail.py); fi
        ;;
    forkpilot|pairedrun)
        resources=(--cpus 10 --memory 22g --cap-drop ALL)
        args=(train_metis_detail.py "$stage")
        ;;
    reconpilot|recondata|reconfit|reconcheck|reconspatial|reconspatialfit|reconall|reconaudit)
        access=ro
        dir="$work/reconstruction-v1"
        mkdir -p "$dir"
        resources=(--cpus 18 --memory 34g --cap-drop ALL -v "$dir:/probe:rw")
        args=(metis_reconstruction.py "$stage")
        ;;
    sdmap|sdcheck)
        access=ro
        sd="$work/sd-review-v1"
        mkdir -p "$sd"
        mode=ro
        if [[ $stage == sdmap ]]; then mode=rw; fi
        resources=(--cpus 3 --memory 5g --cap-drop ALL -v "$sd:/sd:$mode")
        args=(export_town15_sd.py "$stage")
        ;;
    library|studio|infercheck|inferdemo)
        access=ro
        mkdir -p "$work/inference-v1"
        resources=(--cpus 8 --memory 14g --cap-drop ALL -v "$work/inference-v1:/inference:rw")
        args=(metis_inference.py "$stage")
        if [[ $stage == library || $stage == studio ]]; then
            args=(metis_recordings.py library)
            if [[ -f "$work/acs-full.json" ]]; then
                resources+=(-v "$root/metis-joint-jbcXOHXA/sd-review-v1:/sd-shared:ro"
                            -v "$root/metis-joint-jbcXOHXA/replay-deps-v1:/e6-replay-deps:ro")
            fi
            detached=(-d)
            network=(-p "127.0.0.1:${METIS_LIBRARY_PORT:-}:8000")
        fi ;;
    bagtest|bagdemo)
        args=(metis_recordings.py "$stage")
        resources=(--cpus 3 --memory 5g --cap-drop ALL)
        ;;
    serve)
        if [[ ! -f "$work/viewer/index.html" ]]; then
            cp src/metis_joint.html "$work/viewer/index.html"
            cp src/metis_joint_projection.html "$work/viewer/projection.html"
            cp src/metis_joint_projection.js "$work/viewer/projection.js"
        fi
        name="optimus-$(basename "$work")-viewer"
        docker run --init --rm --pull never --name "$name" -d --read-only --cap-drop ALL \
          --user "$(id -u):$(id -g)" --cpus 1 --memory 256m -e NVIDIA_VISIBLE_DEVICES=void \
          -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -p 127.0.0.1::8000 \
          -v "$work/viewer:/viewer:ro" --entrypoint python3 optimus-local:bev-dinov3 \
          -m http.server 8000 --bind 0.0.0.0 --directory /viewer
        port=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "$name")
        echo "http://127.0.0.1:$port/" | tee "$work/viewer-url.txt"
        exit 0 ;;
    pilot) args=(train_metis_joint.py pilot) ;;
    project) args=(export_joint_projection.py) ;;
    test) args=(-m unittest -v test_metis_joint test_metis_detail) ;;
    check) exec python3 -B src/monitor_metis_joint.py check ;;
    train)
        [[ -s "$work/viewer/pilot.json" ]]
        exec systemd-run --user --unit="optimus-$(basename "$work")" --collect \
          --working-directory="$PWD" --setenv="METIS_JOINT_RUN=$work" --setenv="METIS_HORIZON_RUN=$horizon" \
          --property=TimeoutStopSec=180 --property=KillMode=mixed \
          /usr/bin/python3 -Bu "$PWD/src/monitor_metis_joint.py" train ;;
    cpu|cuda)
        [[ -s "$work/viewer/pilot.json" ]]
        args=(train_metis_joint.py "$stage")
        if [[ -f "$work/acs-full.json" ]]; then
          args=(train_acs_full.py "$stage")
          resources+=(--cap-drop ALL -v "$root/metis-joint-pFWDy6mt:/reference:ro")
        fi
        if [[ "$stage" == cuda ]]; then
          python3 -B -c 'import sys; sys.path.insert(0,"src"); from monitor_metis_joint import probe; sys.exit(0 if probe()["allowed"] else 75)'
          devices=(--gpus device=0 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
        fi ;;
    *) exit 2 ;;
esac
docker run "${detached[@]}" --init --rm --pull never --name "optimus-$(basename "$work")-$stage" "${network[@]}" --read-only --tmpfs /tmp:rw,nosuid,size=1g \
  "${resources[@]}" --shm-size 1g --user "$(id -u):$(id -g)" \
  "${devices[@]}" -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_KERNEL_CACHE_PATH=/tmp -e CUDA_CACHE_PATH=/tmp -e XDG_CACHE_HOME=/tmp \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD/src:/project:ro" -w /project -v "$PWD/data/bev-v1/maps:/maps:ro" \
  -v "$scale/operating-e2e:/prior:ro" -v "$scale/paint-and-routes-1bZ6do/heldout-lock.json:/locks.json:ro" \
  -v "$root/town15-scene-500k-20261212-a:/out:ro" -v "$root/full-town15-fit-rmDauu:/cache:ro" \
  -v "$root/town15-fusion5k-vFYX6B:/run5:ro" -v "$root/town15-local-memory-5k-Jud43B:/mem:ro" \
  -v "$root/town15-sd-memory5k-yprwQ7/evidence.npy:/evidence.npy:ro" \
  -v "$root/town15-sd-memory5k-yprwQ7/cache.json:/evidence.json:ro" \
  -v "$root/town15-geometry-v4-xWjDrV:/v4:ro" -v "$root/train:/archive/train:ro" \
  -v "$root/town15-topology-v11-EyMMHs:/v11:ro" \
  -v "$root/metis-map-v1-im92Rpa9:/v1:ro" \
  -v "$root/expert/train:/experts:ro" -v "$PWD/data/bev-semantic-sites-v2/test:/sites:ro" \
  -v "$root/metis-map-v2-CcaR5B3f:/v2:ro" \
  -v "$root/metis-map-v3-mYPfSVH2:/v3:ro" \
  -v "/mnt/DATA/optimus-town15/metis-map-v4-cZ1z0QUz:/baseline:ro" \
  -v "/mnt/DATA/optimus-town15/metis-map-v5-yla8lf5R:/five:ro" \
  -v "/mnt/DATA/optimus-town15/metis-map-v6-phgqWKJn:/six:ro" \
  -v "$root/metis-map-v7-idVL2VIO:/seven:ro" \
  -v "$root/metis-native-LJnJll51:/native:ro" \
  -v "$prior:/results:ro" -v "$root/metis-extent-xWSMRwKT:/extent:ro" -v "$horizon:/horizon:ro" -v "$work:/joint:$access" --entrypoint python3 optimus-local:bev-dinov3 -u "${args[@]}" "$@" 2>&1 | tee -a "$work/$stage.log"
if [[ $stage == library ]]; then
    if [[ -f "$work/acs-full.json" ]]; then
        docker exec "optimus-$(basename "$work")-library" python3 -B -c '
from urllib.request import urlopen
import time
for attempt in range(90):
    try:
        with urlopen("http://127.0.0.1:8000/api/clips",timeout=5) as response:
            if response.status == 200 and response.read():
                break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit("E6 clip catalog unavailable")
'
    fi
    port=$(docker inspect -f '{{(index (index .NetworkSettings.Ports "8000/tcp") 0).HostPort}}' "optimus-$(basename "$work")-library")
    printf '{"url":"http://127.0.0.1:%s/"}\n' "$port" > "$work/viewer/library.json.tmp"
    mv "$work/viewer/library.json.tmp" "$work/viewer/library.json"
    echo "http://127.0.0.1:$port/"
fi

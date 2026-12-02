#!/bin/sh
set -eu
base=$1; prior=$2; phase=$3; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
vision="$base/s5-emmc-2026-11-23.ZcXVOr/npu"
mixed="$base/s5-resident-2026-11-24.1YZuKC/inputs/omni-mixed-single-dev.png"
mixedref="$base/s5-head-integration-2026-11-26.ss30kNw3/runs/mixed-mnn/img_vec.bin"
replay="$base/s5-gpu-profile-2026-11-28.dgiPX9VZ/mnn_image_replay_trace"
basecache="$prior/runs/screen-group/mnn_cachefile.bin"
run() {
  label=$1; mode=$2; page=$3; cache=$4
  if [ "$mode" = group ]; then runtime="$prior/v2/lib/group"; else runtime="$root/normal/selected"; fi
  if [ "$page" = notice ]; then image="$vision/vision-input.png"; feature="$bundle/archive_img_vec.bin"; else image="$mixed"; feature="$mixedref"; fi
  echo "OCR=$label"
  python3 "$bundle/run_board.py" --timeout 180 "$root/runs/$label" sh "$prior/live_one.sh" "$base" "$runtime" "$image" "$feature" "$cache"
}
case "$phase" in
 screen)
   run screen-selected selected notice "$basecache"
   ;;
 validate)
   chosen=$4
   candidatecache="$root/selected-cache/$chosen/mnn_cachefile.bin"
   for page in notice mixed; do
     for round in a b; do
       case "$round" in a) order="group selected";; b) order="selected group";;esac
       for mode in $order; do
         if [ "$mode" = group ]; then cache="$basecache"; else cache="$candidatecache"; fi
         run "live-$page-$round-$mode" "$mode" "$page" "$cache"
       done
     done
   done
   ;;
 profile)
   chosen=$4
   for mode in group selected; do
     if [ "$mode" = group ]; then runtime="$prior/profile-lib/group"; cache="$basecache"; else runtime="$root/profile/selected"; cache="$root/selected-cache/$chosen/mnn_cachefile.bin"; fi
     echo "FULL_PROFILE=$mode"
     LD_LIBRARY_PATH="$runtime:$bundle" python3 "$bundle/run_board.py" --timeout 180 "$root/runs/full-profile-$mode" sh -c '
       cp "$1" mnn_cachefile.bin; shift; exec taskset -c 4-7 "$@"
     ' run "$cache" "$replay" "$bundle/model-replay/opencl.json" "$bundle/request.json" "$bundle/archive_img_vec.bin" . --profile-gpu
   done
   ;;
 *) exit 2;;
esac
echo STAGE_COMPLETE

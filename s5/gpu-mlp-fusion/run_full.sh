#!/bin/sh
set -eu
base=$1; prev=$2; phase=$3; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
vision="$base/s5-emmc-2026-11-23.ZcXVOr/npu"
mixed="$base/s5-resident-2026-11-24.1YZuKC/inputs/omni-mixed-single-dev.png"
mixedref="$base/s5-head-integration-2026-11-26.ss30kNw3/runs/mixed-mnn/img_vec.bin"
oldcache="$prev/selected-cache/32/mnn_cachefile.bin"
run() {
  label=$1; mode=$2; page=$3; cache=$4; runtime=$5; flag=$6
  if [ "$mode" = base ]; then config="$bundle/model-replay/opencl.json"; else config="$root/model/opencl-$mode.json"; fi
  if [ "$page" = notice ]; then image="$vision/vision-input.png"; feature="$bundle/archive_img_vec.bin"; else image="$mixed"; feature="$mixedref"; fi
  echo "OCR=$label"
  python3 "$bundle/run_board.py" --timeout 180 "$root/runs/$label" sh "$root/live_one.sh" "$base" "$runtime" "$config" "$image" "$feature" "$cache" "$flag"
}
case "$phase" in
 screen)
   for mode in base extra; do run "screen-$mode" "$mode" notice "$oldcache" "$root/normal" --trace-tokens; done
   ;;
 validate)
   for page in notice mixed; do
     for round in a b; do
       case "$round" in a) order="base extra";; b) order="extra base";;esac
       for mode in $order; do run "live-$page-$round-$mode" "$mode" "$page" "$root/cache-$mode/32/mnn_cachefile.bin" "$root/normal" --trace-tokens; done
     done
   done
   ;;
 profile)
   for mode in base extra; do run "full-profile-$mode" "$mode" notice "$root/cache-$mode/32/mnn_cachefile.bin" "$root/profile" --profile-gpu; done
   ;;
 *) exit 2;;
esac
echo STAGE_COMPLETE

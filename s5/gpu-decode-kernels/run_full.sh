#!/bin/sh
set -eu
base=$1; stage=$2; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
vision="$base/s5-emmc-2026-11-23.ZcXVOr/npu"
notice="$vision/vision-input.png"
mixed="$base/s5-resident-2026-11-24.1YZuKC/inputs/omni-mixed-single-dev.png"
mixedref="$base/s5-head-integration-2026-11-26.ss30kNw3/runs/mixed-mnn/img_vec.bin"
run() {
  label=$1;variant=$2;page=$3;cache=$4
  if [ "$variant" = base ]; then runtime="$bundle"; else runtime="$root/v2/lib/$variant"; fi
  if [ "$page" = notice ]; then image="$notice"; feature="$bundle/archive_img_vec.bin"; else image="$mixed"; feature="$mixedref"; fi
  echo OCR="$label"
  python3 "$bundle/run_board.py" --timeout 180 "$root/runs/$label" sh "$root/live_one.sh" "$base" "$runtime" "$image" "$feature" "$cache"
}
case "$stage" in
 screen)
    oldcache="$bundle/fixed-opencl/mnn_cachefile.bin"
    # First run can compile/tune the changed source. It is a correctness screen,
    # never a warmed performance sample.
    for mode in base vector group; do run "screen-$mode" "$mode" notice "$oldcache"; done
    ;;
 validate)
    selected=$3
    case "$selected" in vector|group) ;;*) exit 2;;esac
    for page in notice mixed; do
      for round in a b; do
        case "$round" in a) order="base $selected";; b) order="$selected base";;esac
        for mode in $order; do run "live-$page-$round-$mode" "$mode" "$page" "$root/runs/screen-$mode/mnn_cachefile.bin"; done
      done
    done
    ;;
 validate-group)
    # Separate labels so the previous Vector ABBA experiment stays intact.
    for page in notice mixed; do
      for round in a b; do
        case "$round" in a) order="base group";; b) order="group base";;esac
        for mode in $order; do run "live-group-$page-$round-$mode" "$mode" "$page" "$root/runs/screen-$mode/mnn_cachefile.bin"; done
      done
    done
    ;;
 mixed-diagnostic)
    for mode in base group vector; do run "mixed-check-$mode" "$mode" mixed "$root/runs/screen-$mode/mnn_cachefile.bin"; done
    ;;
 group-mixed)
    run "mixed-check-group" group mixed "$root/runs/screen-group/mnn_cachefile.bin"
    ;;
 profile)
    # Diagnostic only, same fixed features and each variant's post-screen cache.
    # Full-model device Event timings are separate from deployment wall timings.
    replay="$base/s5-gpu-profile-2026-11-28.dgiPX9VZ/mnn_image_replay_trace"
    for mode in base vector group; do
      case "$mode" in
        base) runtime="$base/s5-gpu-profile-2026-11-28.dgiPX9VZ/profile-lib";;
        *) runtime="$root/profile-lib/$mode";;
      esac
      echo "PROFILE FULL $mode"
      LD_LIBRARY_PATH="$runtime:$bundle" python3 "$bundle/run_board.py" --timeout 180 "$root/runs/full-profile-$mode" sh -c '
        cp "$1" mnn_cachefile.bin; shift; exec taskset -c 4-7 "$@"
      ' run "$root/runs/screen-$mode/mnn_cachefile.bin" "$replay" "$bundle/model-replay/opencl.json" "$bundle/request.json" "$bundle/archive_img_vec.bin" . --profile-gpu
    done
    ;;
 *) exit 2;;
esac
echo STAGE_COMPLETE

#!/bin/sh
# Same R17 resident frontend and request; CPU sampler vs validated OpenCL.
set -eu
base=$1; phase=$2; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
vision="$base/s5-emmc-2026-11-23.ZcXVOr/npu"
r17="$base/s5-resample-quality-2026-11-30.9XVNP3w6"
cpu="$base/s5-cpu-q4-prefetch-2026-12-01.XsO9wIU4/lib/sampler"
gpu="$base/s5-gpu-decode-memory-2026-12-01.QJU7S4VT/normal/selected"
seed="$base/s5-gpu-decode-memory-2026-12-01.QJU7S4VT/selected-cache/32/mnn_cachefile.bin"
mkdir -p "$root/runs"
run() {
    label=$1; backend=$2; schedule=$3; prep=$4; shift 4
    if [ "$backend" = cpu ]; then runtime="$cpu"; config="$bundle/model-replay/cpu.json"; cache=-;
    else
        runtime="$gpu"; config="$bundle/model-replay/opencl.json"; cache="$seed"
        if [ -f "$root/runs/pilot-gpu/mnn_cachefile.bin" ]; then cache="$root/runs/pilot-gpu/mnn_cachefile.bin"; fi
    fi
    export LD_LIBRARY_PATH="$runtime:$bundle:$vision/lib"
    ldd "$root/edgedoc_pipeline" >"$root/ldd-$label.txt"
    printf 'RUN=%s backend=%s schedule=%s preprocessing=%s\n' "$label" "$backend" "$schedule" "$prep"
    status=0
    python3 "$bundle/run_board.py" --timeout 300 "$root/runs/$label" sh -c '
        if [ "$1" != "-" ]; then cp "$1" mnn_cachefile.bin; fi
        shift; exec "$@"
    ' run "$cache" "$root/edgedoc_pipeline" "$schedule" "$prep" "$config" "$bundle/request.json" \
        "$vision/xiaomi_vision_rk3588.rknn" "$r17/resample.cl" result "$@" || status=$?
    printf '%s\n' "$status" >"$root/runs/$label/exit-status.txt"
    # A length cap is an OCR result, not a successful natural EOG. Preserve it.
    [ "$status" -eq 0 ] || [ "$status" -eq 2 ]
}
case "$phase" in
 pilot)
    # CPU preprocessing avoids confusing a frontend GPU FD with language GPU.
    notice="$r17/inputs/notice.png"
    run pilot-cpu cpu serial cpu-aa-cubic "$notice" "$notice"
    run pilot-gpu gpu serial cpu-aa-cubic "$notice" "$notice"
    ;;
 validate|serial-diagnostic)
    set -- "$root/inputs/cord-024-holdout.jpg" "$root/inputs/omni-en-single-holdout.jpg" \
       "$root/inputs/omni-zh-single-holdout.jpg" "$root/inputs/cord-070-holdout.jpg" "$root/inputs/omni-zh-double-holdout.jpg"
    if [ "$phase" = validate ]; then
      # ABBA, fixed page order and same GPU AA cubic frontend on each run.
      for round in a b; do
          case "$round" in a) order="cpu gpu";; b) order="gpu cpu";;esac
          for backend in $order; do run "pipeline-$round-$backend" "$backend" pipeline gpu-aa-cubic "$@"; done
      done
    else
      # Separate diagnostic, not pooled with two-round pipeline medians.
      run serial-cpu cpu serial gpu-aa-cubic "$@"
      run serial-gpu gpu serial gpu-aa-cubic "$@"
    fi
    ;;
 *) exit 2;;
esac
echo STAGE_COMPLETE

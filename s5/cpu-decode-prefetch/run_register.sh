#!/bin/sh
# Compare the register-accumulation variant without prefetch or sampler changes.
set -eu
[ "$#" -eq 1 ] || { echo 'usage: run_register.sh EXISTING_ROOT' >&2; exit 2; }
base=$1
root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
head="$base/s5-lm-head-2026-11-26.Ue2nidO0"
linear="$base/s5-mnn-linear-2026-11-24.CQVuiW"
pipeline="$base/s5-resample-quality-2026-11-30.9XVNP3w6"
vision="$base/s5-emmc-2026-11-23.ZcXVOr/npu"
setlib() {
  if [ "$1" = base ]; then export LD_LIBRARY_PATH="$bundle:$vision/lib";
  else export LD_LIBRARY_PATH="$root/lib/$1:$bundle:$vision/lib"; fi
}
for kind in head up; do
  if [ "$kind" = head ]; then binary="$head/mnn_lm_head_wait_bench"; operands="$head/operands"; model=lm_head;
  else binary="$linear/mnn_linear_bench_single"; operands="$linear/operands"; model=up_proj; fi
  for round in a b c; do
    case "$round" in a|c) order='base register';; b) order='register base';; esac
    for variant in $order; do
      setlib "$variant"; label="reg-$kind-$round-$variant"
      echo RUN="$label"
      python3 "$bundle/run_board.py" --timeout 90 "$root/runs/$label" taskset -c 4-7 "$binary" cpu \
        "$operands/$model.mnn" "$operands/input.f32" forward single
    done
    cmp "$root/runs/reg-$kind-$round-base/rows-1.f32" "$root/runs/reg-$kind-$round-register/rows-1.f32"
  done
done
run_pipeline() {
  label=$1; variant=$2; shift 2
  setlib "$variant"
  ldd "$pipeline/edgedoc_pipeline" >"$root/ldd-$variant.txt"
  python3 "$bundle/run_board.py" --timeout 180 "$root/runs/$label" "$pipeline/edgedoc_pipeline" pipeline gpu-aa-cubic \
    "$bundle/model-replay/cpu.json" "$bundle/request.json" "$vision/xiaomi_vision_rk3588.rknn" \
    "$pipeline/resample.cl" result "$@"
}
notice="$pipeline/inputs/notice.png"; receipt="$pipeline/inputs/receipt.jpg"; mixed="$pipeline/inputs/mixed.jpg"
# Trace is an intentionally instrumented separate library, not included in speed measurements.
run_pipeline trace-live trace "$notice"
grep EDGEDOC_Q4_TRACE "$root/runs/trace-live/stderr.log"
for round in a b; do
  case "$round" in a) order='base register';; b) order='register base';; esac
  for variant in $order; do
    echo PIPELINE="$round-$variant"
    run_pipeline "pipe-$round-$variant" "$variant" "$notice" "$receipt" "$mixed"
  done
  for i in 1 2 3; do
    for ext in md tokens.json; do
      cmp "$root/runs/pipe-$round-base/result/page-$i.$ext" "$root/runs/pipe-$round-register/result/page-$i.$ext"
    done
  done
done
echo REGISTER_PIPELINE_COMPLETE

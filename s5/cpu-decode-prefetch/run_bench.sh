#!/bin/sh
# Run only inside a new experiment directory. Do not change the installed MNN.
set -eu
[ "$#" -eq 1 ] || { echo 'usage: run_bench.sh EXISTING_ROOT' >&2; exit 2; }
base=$1
root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
head="$base/s5-lm-head-2026-11-26.Ue2nidO0"
linear="$base/s5-mnn-linear-2026-11-24.CQVuiW"
run_one() {
  kind=$1; round=$2; variant=$3
  if [ "$variant" = base ]; then export LD_LIBRARY_PATH="$bundle"; else export LD_LIBRARY_PATH="$root/lib/$variant"; fi
  if [ "$kind" = head ]; then
    binary="$head/mnn_lm_head_wait_bench"; operands="$head/operands"; model=lm_head
  else
    binary="$linear/mnn_linear_bench_single"; operands="$linear/operands"; model=up_proj
  fi
  label="$kind-$round-$variant"
  echo RUN="$label"
  python3 "$bundle/run_board.py" --timeout 90 "$root/runs/$label" taskset -c 4-7 \
    "$binary" cpu "$operands/$model.mnn" "$operands/input.f32" forward single
  sha256sum "$root/runs/$label/rows-1.f32"
}
for kind in head up; do
  for round in a b c; do
    case "$round" in a) order='base near far';; b) order='far near base';; c) order='near base far';; esac
    for variant in $order; do run_one "$kind" "$round" "$variant"; done
    for variant in near far; do cmp "$root/runs/$kind-$round-base/rows-1.f32" "$root/runs/$kind-$round-$variant/rows-1.f32"; done
  done
done
echo ALL_BENCH_OUTPUTS_IDENTICAL

#!/bin/sh
set -eu
[ "$#" -eq 1 ] || { echo 'usage: run_sampler.sh EXISTING_ROOT' >&2; exit 2; }
base=$1
root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
pipeline="$base/s5-resample-quality-2026-11-30.9XVNP3w6"
vision="$base/s5-emmc-2026-11-23.ZcXVOr/npu"
g++ -std=c++11 -O3 -march=armv8-a+simd -Wall -Wextra -Werror greedy_bench.cpp -o greedy_bench > greedy-build.log 2>&1
for r in a b c; do
  taskset -c 4 ./greedy_bench "$root/runs/head-a-base/rows-1.f32" >"greedy-$r.csv" 2>"greedy-$r.log"
  cat "greedy-$r.log"
done
run_pipeline() {
  label=$1; variant=$2
  if [ "$variant" = base ]; then export LD_LIBRARY_PATH="$bundle:$vision/lib";
  else export LD_LIBRARY_PATH="$root/lib/sampler:$bundle:$vision/lib"; fi
  ldd "$pipeline/edgedoc_pipeline" >"$root/ldd-sampling-$variant.txt"
  python3 "$bundle/run_board.py" --timeout 180 "$root/runs/$label" "$pipeline/edgedoc_pipeline" pipeline gpu-aa-cubic \
    "$bundle/model-replay/cpu.json" "$bundle/request.json" "$vision/xiaomi_vision_rk3588.rknn" \
    "$pipeline/resample.cl" result "$pipeline/inputs/notice.png" "$pipeline/inputs/receipt.jpg" "$pipeline/inputs/mixed.jpg"
}
for round in a b; do
  case "$round" in a) order='base sampler';; b) order='sampler base';; esac
  for variant in $order; do
    echo SAMPLER_PIPELINE="$round-$variant"
    run_pipeline "sample-$round-$variant" "$variant"
  done
  for i in 1 2 3; do
    for ext in md tokens.json; do
      cmp "$root/runs/sample-$round-base/result/page-$i.$ext" "$root/runs/sample-$round-sampler/result/page-$i.$ext"
    done
  done
done
echo SAMPLER_PIPELINE_COMPLETE

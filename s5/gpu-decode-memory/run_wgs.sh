#!/bin/sh
# Same native runtime and real lm_head graph. Only synthetic preference in a
# COPY of the MNN tuning cache changes. Actual Event measurements are separate.
set -eu
base=$1; prior=$2; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
head="$base/s5-lm-head-2026-11-26.Ue2nidO0/operands/lm_head.mnn"
for round in a b; do
  case "$round" in
    a) variants="group stripe16 stripe8"; sizes="8 16 32 64 128 256";;
    b) variants="stripe8 stripe16 group"; sizes="256 128 64 32 16 8";;
  esac
  for mode in $variants; do
    case "$mode" in group) runtime="$prior/profile-lib/group";; *) runtime="$root/profile/$mode";; esac
    for wgs in $sizes; do
      label="wgs-$round-$mode-$wgs"; echo "WGS=$label"
      LD_LIBRARY_PATH="$runtime:$bundle" python3 "$bundle/run_board.py" --timeout 100 "$root/runs/$label" sh -c '
        cp "$1" mnn_cachefile.bin; shift; exec taskset -c 4-7 "$@"
      ' run "$root/wgs-cache/$mode/$wgs/mnn_cachefile.bin" "$root/bench_warm" opencl "$head" "$root/head/input.f32" 1024 248320 trace
    done
  done
done
echo WGS_COMPLETE

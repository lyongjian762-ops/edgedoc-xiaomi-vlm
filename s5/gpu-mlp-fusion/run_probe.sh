#!/bin/sh
set -eu
base=$1; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
mkdir -p "$root/runs"
for rows in 1 8; do
  for round in a b; do
    case "$round" in a) order="base split extra";; b) order="extra split base";;esac
    for mode in $order; do
      label="probe-$rows-$round-$mode"; echo "$label"
      cache=-
      if [ "$round" = b ] && [ -f "$root/runs/probe-$rows-a-$mode/mnn_cachefile.bin" ]; then cache="$root/runs/probe-$rows-a-$mode/mnn_cachefile.bin"; fi
      result=0
      EDGEDOC_ROWS="$rows" LD_LIBRARY_PATH="$root/profile:$bundle" python3 "$bundle/run_board.py" --timeout 120 "$root/runs/$label" sh -c '
        if [ "$1" != "-" ]; then cp "$1" mnn_cachefile.bin; fi; shift; exec taskset -c 4-7 "$@"
      ' run "$cache" "$root/bench" opencl "$root/fixture/$mode/mlp.mnn" "$root/fixture/input.f32" 1024 3584 trace || result=$?
      printf '%s\n' "$result" >"$root/runs/$label/exit-status.txt"
      if [ "$result" != 0 ]; then echo "FAILED $label; preserving diagnostics"; fi
    done
  done
done
echo PROBE_COMPLETE

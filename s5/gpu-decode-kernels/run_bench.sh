#!/bin/sh
set -eu
base=$1; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
for layer in qkv gate up down; do
  case "$layer" in qkv) inc=1024;outc=6144;; gate|up) inc=1024;outc=3584;; down) inc=3584;outc=1024;; esac
  for round in a b; do
    case "$round" in a) order='cpu base vector group';; b) order='group vector base cpu';; esac
    for variant in $order; do
      label="$layer-$round-$variant"; echo "RUN $label"
      backend=opencl
      if [ "$variant" = cpu ]; then backend=cpu; export LD_LIBRARY_PATH="$bundle";
      elif [ "$variant" = base ]; then export LD_LIBRARY_PATH="$bundle";
      else export LD_LIBRARY_PATH="$root/lib/$variant:$bundle"; fi
      # The wrapper creates a fresh directory. On B use only the cache produced
      # by the same runtime/shape in A, never share program binaries across edits.
      status=0
      python3 "$bundle/run_board.py" --timeout 120 "$root/runs/$label" sh -c '
        if [ "$1" != "-" ]; then cp "$1" mnn_cachefile.bin; fi
        shift; exec taskset -c 4-7 "$@"
      ' run "$(if [ "$round" = b ] && [ "$backend" = opencl ] && [ -f "$root/runs/$layer-a-$variant/mnn_cachefile.bin" ]; then echo "$root/runs/$layer-a-$variant/mnn_cachefile.bin"; else echo -; fi)" \
        "$root/bench" "$backend" "$root/fixtures/$layer/projection.mnn" "$root/fixtures/$layer/input.f32" "$inc" "$outc" || status=$?
      printf '%s\n' "$status" > "$root/runs/$label/exit-status.txt"
      if [ "$status" != 0 ]; then echo "FAILED $label; preserved logs"; fi
    done
  done
done
echo BENCH_COMPLETE

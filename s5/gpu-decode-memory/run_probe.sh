#!/bin/sh
# Two reversed-order rounds, independent per-variant tuning caches.
set -eu
base=$1; prior=$2; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
oldhead="$base/s5-lm-head-2026-11-26.Ue2nidO0/operands"
[ -f "$oldhead/lm_head.mnn.weight" ]
mkdir -p "$root/runs"
for layer in head qkv gate up down; do
  case "$layer" in
    head) inc=1024; outc=248320; graph="$oldhead/lm_head.mnn"; input="$root/head/input.f32";;
    qkv) inc=1024; outc=6144; graph="$prior/fixtures/qkv/projection.mnn"; input="$prior/fixtures/qkv/input.f32";;
    gate|up) inc=1024; outc=3584; graph="$prior/fixtures/$layer/projection.mnn"; input="$prior/fixtures/$layer/input.f32";;
    down) inc=3584; outc=1024; graph="$prior/fixtures/down/projection.mnn"; input="$prior/fixtures/down/input.f32";;
  esac
  for round in a b; do
    case "$round" in a) order="group stripe16 stripe8";; b) order="stripe8 stripe16 group";; esac
    for mode in $order; do
      case "$mode" in group) runtime="$prior/profile-lib/group";; *) runtime="$root/profile/$mode";; esac
      label="$layer-$round-$mode"
      echo "PROBE=$label"
      cache=-
      if [ "$round" = b ] && [ -f "$root/runs/$layer-a-$mode/mnn_cachefile.bin" ]; then cache="$root/runs/$layer-a-$mode/mnn_cachefile.bin"; fi
      status=0
      LD_LIBRARY_PATH="$runtime:$bundle" python3 "$bundle/run_board.py" --timeout 120 "$root/runs/$label" sh -c '
        if [ "$1" != "-" ]; then cp "$1" mnn_cachefile.bin; fi; shift; exec taskset -c 4-7 "$@"
      ' run "$cache" "$prior/bench" opencl "$graph" "$input" "$inc" "$outc" trace || status=$?
      printf '%s\n' "$status" >"$root/runs/$label/exit-status.txt"
      if [ "$status" != 0 ]; then echo "FAILED $label; preserved logs"; fi
    done
  done
done
echo PROBES_COMPLETE

#!/bin/sh
set -eu
base=$1; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
profile="$base/s5-gpu-profile-2026-11-28.dgiPX9VZ/profile-lib"
for layer in qkv gate up down; do
  case "$layer" in qkv) inc=1024;outc=6144;; gate|up) inc=1024;outc=3584;; down) inc=3584;outc=1024;; esac
  for variant in base vector group; do
    label="profile-$layer-$variant"; echo "PROFILE $layer $variant"
    if [ "$variant" = base ]; then export LD_LIBRARY_PATH="$profile:$bundle";
    else export LD_LIBRARY_PATH="$root/profile-lib/$variant:$bundle"; fi
    python3 "$bundle/run_board.py" --timeout 100 "$root/runs/$label" sh -c 'cp "$1" mnn_cachefile.bin; shift; exec taskset -c 4-7 "$@"' run \
      "$root/v2/runs/$layer-a-$variant/mnn_cachefile.bin" "$root/bench" opencl \
      "$root/fixtures/$layer/projection.mnn" "$root/fixtures/$layer/input.f32" "$inc" "$outc" trace
  done
done
echo PROFILES_COMPLETE

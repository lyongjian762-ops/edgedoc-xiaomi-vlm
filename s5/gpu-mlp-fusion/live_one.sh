#!/bin/sh
set -eu
base=$1; runtime=$2; config=$3; image=$4; reference=$5; cache=$6; flag=$7
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
vision="$base/s5-emmc-2026-11-23.ZcXVOr/npu"
replay="$base/s5-gpu-profile-2026-11-28.dgiPX9VZ/mnn_image_replay_trace"
cp "$cache" mnn_cachefile.bin
LD_LIBRARY_PATH="$vision/lib" "$vision/imgenc" "$vision/xiaomi_vision_rk3588.rknn" "$image" 3 >vision.stdout.log 2>vision.stderr.log
cmp img_vec.bin "$reference"
export LD_LIBRARY_PATH="$runtime:$bundle"
ldd "$replay" >ldd.txt
exec taskset -c 4-7 "$replay" "$config" "$bundle/request.json" "$PWD/img_vec.bin" . "$flag"

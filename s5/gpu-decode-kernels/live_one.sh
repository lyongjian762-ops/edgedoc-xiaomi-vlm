#!/bin/sh
# Fresh RKNN features -> MNN OpenCL language, original runner, original prompt.
set -eu
[ "$#" -eq 5 ] || { echo 'usage: live_one.sh EXISTING_ROOT RUNTIME_DIR INPUT_IMAGE REFERENCE_FEATURE CACHE_FILE' >&2; exit 2; }
base=$1; runtime=$2; image=$3; reference=$4; cache=$5
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
vision="$base/s5-emmc-2026-11-23.ZcXVOr/npu"
replay="$base/s5-gpu-profile-2026-11-28.dgiPX9VZ/mnn_image_replay_trace"
cp "$cache" mnn_cachefile.bin
LD_LIBRARY_PATH="$vision/lib" "$vision/imgenc" "$vision/xiaomi_vision_rk3588.rknn" "$image" 3 >vision.stdout.log 2>vision.stderr.log
cmp img_vec.bin "$reference"
export LD_LIBRARY_PATH="$runtime:$bundle"
ldd "$replay" >ldd.txt
exec taskset -c 4-7 "$replay" "$bundle/model-replay/opencl.json" "$bundle/request.json" "$PWD/img_vec.bin" . --trace-tokens

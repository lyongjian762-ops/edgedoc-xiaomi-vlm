#!/bin/sh
# Launch in a fresh run directory; never overwrite the original MNN tuning cache.
set -eu
if [ "$#" -ne 6 ]; then
    echo "Usage: run_trace.sh BUNDLE REPLAY RUNTIME_DIR BACKEND FEATURE_FILE FLAG" >&2
    exit 2
fi
bundle=$1
replay=$2
runtime=$3
backend=$4
features=$5
flag=$6
case "$backend" in
    opencl) cp "$bundle/fixed-opencl/mnn_cachefile.bin" mnn_cachefile.bin ;;
    cpu) ;;
    *) echo "unsupported backend $backend" >&2; exit 2 ;;
esac
export LD_LIBRARY_PATH="$runtime:$bundle"
exec taskset -c 4-7 "$replay" "$bundle/model-replay/$backend.json" "$bundle/request.json" "$features" . "$flag"

#!/bin/sh
# Run with a fresh output directory; reuse only the explicitly selected tuning cache.
set -eu
if [ "$#" -ne 7 ]; then
    echo "Usage: run_quant.sh BUNDLE REPLAY MODEL_DIR BACKEND FEATURES CACHE FLAG" >&2
    exit 2
fi
bundle=$1
replay=$2
model=$3
backend=$4
features=$5
cache=$6
flag=$7
case "$backend" in
    opencl) if [ "$cache" != none ]; then cp "$cache" mnn_cachefile.bin; fi ;;
    cpu) ;;
    *) echo "unsupported backend $backend" >&2; exit 2 ;;
esac
if [ -n "${EDGEDOC_MNN_RUNTIME_DIR:-}" ]; then
    export LD_LIBRARY_PATH="$EDGEDOC_MNN_RUNTIME_DIR:$bundle"
else
    export LD_LIBRARY_PATH="$bundle"
fi
exec taskset -c 4-7 "$replay" "$model/$backend.json" "$bundle/request.json" "$features" . "$flag"

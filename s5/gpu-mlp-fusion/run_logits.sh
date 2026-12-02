#!/bin/sh
# Not a performance test. Identical archived mixed-page RKNN vectors; cap
# generation at 12 solely to sample the prefix containing the earlier divergence.
set -eu
base=$1; root=$PWD
bundle="$base/s5-npu-mnn-2026-11-24.eAgvzp"
feature="$base/s5-head-integration-2026-11-26.ss30kNw3/runs/mixed-mnn/img_vec.bin"
mkdir -p "$root/logit-diagnostic"
python3 -c 'import json,sys; x=json.load(open(sys.argv[1])); x["max_tokens"]=12; json.dump(x,open(sys.argv[2],"w"),indent=2)' "$bundle/request.json" "$root/logit-diagnostic/request-12.json"
for round in a b; do
  case "$round" in a) order="base extra";; b) order="extra base";;esac
  for mode in $order; do
    if [ "$mode" = base ]; then config="$bundle/model-replay/opencl.json"; else config="$root/model/opencl-extra.json"; fi
    label="$root/logit-diagnostic/$round-$mode"; echo "LOGITS=$label"
    status=0
    LD_LIBRARY_PATH="$root/normal:$bundle" python3 "$bundle/run_board.py" --timeout 120 "$label" sh -c '
      cp "$1" mnn_cachefile.bin; shift; exec taskset -c 4-7 "$@"
    ' run "$root/cache-$mode/32/mnn_cachefile.bin" "$root/replay-logits" "$config" "$root/logit-diagnostic/request-12.json" "$feature" . --trace-tokens || status=$?
    # Runner return code 2 is the expected diagnostic length limit.
    [ "$status" = 2 ] || { echo "unexpected diagnostic exit $status"; exit 1; }
  done
done

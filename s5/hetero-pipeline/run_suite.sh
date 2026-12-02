#!/bin/sh
# Run only after the raw notice CPU/GPU single-page acceptance cases succeeded.
set -eu
[ "$#" -eq 2 ] || { echo 'Usage: run_suite.sh MNN_BUNDLE VISION_BUNDLE' >&2; exit 2; }
bundle=$1
vision=$2
root=$PWD
export LD_LIBRARY_PATH="$bundle:$vision/lib"
run() {
    label=$1; mode=$2; prep=$3; shift 3
    python3 "$bundle/run_board.py" --timeout 160 "$root/runs/$label" "$root/edgedoc_pipeline" "$mode" "$prep" \
        "$bundle/model-replay/cpu.json" "$bundle/request.json" "$vision/xiaomi_vision_rk3588.rknn" \
        "$root/resize_rgb.cl" result "$@"
}
notice="$root/inputs/notice.png"
receipt="$root/inputs/receipt.jpg"
mixed="$root/inputs/mixed.jpg"
bad="$root/inputs/bad.jpg"
# An unchanged 448px input is a direct regression against the previously recorded visual features.
run fixed-reference serial gpu "$vision/vision-input.png"
run receipt-single serial gpu "$receipt"
run mixed-single serial gpu "$mixed"
# Both modes have the same two threads, two models, affinity and GPU resize code.
# Serial allows one live slot, pipeline allows two, with the consumer releasing slots after inference.
run serial-a serial gpu "$notice" "$receipt" "$mixed"
run pipeline-a pipeline gpu "$notice" "$receipt" "$mixed"
run pipeline-b pipeline gpu "$notice" "$receipt" "$mixed"
run serial-b serial gpu "$notice" "$receipt" "$mixed"
# A malformed image is a page-local error and must not prevent the last A from being recognized.
set +e
run boundary-pipeline pipeline gpu "$notice" "$receipt" "$bad" "$notice"
status=$?
set -e
printf '%s\n' "$status" > "$root/runs/boundary-pipeline/exit-status.txt"
[ "$status" -eq 3 ]
echo SUITE_COMPLETE

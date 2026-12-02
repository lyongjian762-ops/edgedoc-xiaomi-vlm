#!/bin/sh
# Run in a new isolated board directory. Keep all output and process telemetry.
set -eu
[ "$#" -eq 4 ] || { echo 'Usage: run_resample_suite.sh MNN_BUNDLE VISION_BUNDLE screen|validate FILTER' >&2; exit 2; }
bundle=$1; vision=$2; stage=$3; selected=$4
root=$PWD
export LD_LIBRARY_PATH="$bundle:$vision/lib"
run() {
    label=$1; mode=$2; prep=$3; shift 3
    kernel="$root/resample.cl"
    [ "$prep" != gpu ] || kernel="$root/resize_rgb.cl"
    status=0
    python3 "$bundle/run_board.py" --timeout 300 "$root/runs/$label" "$root/edgedoc_pipeline" "$mode" "$prep" \
        "$bundle/model-replay/cpu.json" "$bundle/request.json" "$vision/xiaomi_vision_rk3588.rknn" \
        "$kernel" result "$@" || status=$?
    printf '%s\n' "$status" > "$root/runs/$label/exit-status.txt"
    # Retain a max-token-limited generation as a quality outcome, not a crash.
    [ "$status" -eq 0 ] || [ "$status" -eq 2 ]
}
mixed="$root/inputs/mixed.jpg"
receipt="$root/inputs/receipt.jpg"
notice="$root/inputs/notice.png"
en="$root/inputs/omni-en-single.jpg"
zh1="$root/inputs/omni-zh-single.jpg"
zh2="$root/inputs/omni-zh-double.jpg"
case "$stage" in
    screen)
        for prep in cpu cpu-area cpu-cubic cpu-lanczos cpu-aa-cubic gpu-aa-cubic cpu-aa-lanczos gpu-aa-lanczos; do
            echo "SCREEN=$prep"
            run "mixed-$prep" serial "$prep" "$mixed"
        done;;
    validate)
        case "$selected" in aa-cubic|aa-lanczos) ;; *) echo 'invalid selected GPU filter' >&2; exit 2;; esac
        echo "SELECTED=$selected"
        # Mixed is already screened. Remaining four dev pages compare identical
        # raw inputs and both CPU and GPU selected filtering, plus baseline.
        run dev-baseline pipeline gpu "$receipt" "$en" "$zh1" "$zh2"
        run dev-selected-cpu pipeline "cpu-$selected" "$receipt" "$en" "$zh1" "$zh2"
        run dev-selected-gpu pipeline "gpu-$selected" "$receipt" "$en" "$zh1" "$zh2"
        # Use a known three-page workload for throughput (same pixels/tokens).
        run serial-a serial "gpu-$selected" "$notice" "$receipt" "$mixed"
        run pipeline-a pipeline "gpu-$selected" "$notice" "$receipt" "$mixed"
        run pipeline-b pipeline "gpu-$selected" "$notice" "$receipt" "$mixed"
        run serial-b serial "gpu-$selected" "$notice" "$receipt" "$mixed";;
    *) exit 2;;
esac
echo STAGE_COMPLETE

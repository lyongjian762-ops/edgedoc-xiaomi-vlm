"""Validate raw-image output, resident state isolation, and real pipeline overlap."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fnv64(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{value:016x}"


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def load_run(path, pages, expect_code=0, gpu=True):
    process = read_json(path / "process.json")
    assert process["returncode"] == expect_code and not process["timed_out"], path
    assert process["opened_mali_device"] == gpu, path
    result = path / "result"
    init, run = read_json(result / "init.json"), read_json(result / "run.json")
    assert init["producer_cores"] == [0, 1, 2, 3] and init["consumer_cores"] == [4, 5, 6, 7], path
    assert run["slot_peak"] == init["slot_count"] == (1 if run["mode"] == "serial" else 2), path
    rows = []
    for index in range(1, pages + 1):
        stem = result / f"page-{index}"
        row = read_json(stem.with_suffix(".json"))
        assert row["page"] == index and row["finish_ms"] >= row["ready_ms"] >= row["prepare_start_ms"]
        if row["status"] == "invalid_image":
            assert not stem.with_suffix(".md").exists() and not Path(str(stem) + ".tokens.json").exists()
        else:
            assert row["status"] == "ok" and row["prompt_tokens"] == 268 and row["logical_length_after_reset"] == 0, (path, row)
            assert row["prepare_start_ms"] <= row["vision_start_ms"] <= row["vision_end_ms"] <= row["ready_ms"] <= row["language_start_ms"] <= row["language_end_ms"] <= row["finish_ms"]
            token_path = Path(str(stem) + ".tokens.json")
            tokens = read_json(token_path)
            assert len(tokens) == row["generated_tokens"] + 1
            row["text_sha256"], row["token_sha256"] = sha(stem.with_suffix(".md")), sha(token_path)
            row["decode_ms_per_token"] = row["decode_ms"] / row["generated_tokens"]
            row["queue_wait_ms"] = row["language_start_ms"] - row["ready_ms"]
        rows.append(row)
    assert run["completed"] + run["invalid"] == pages
    assert not list(result.glob("*.bin")) and not list(result.glob("*.png")), path
    active = rows[-1]["finish_ms"] - rows[0]["prepare_start_ms"]
    overlap_ms = []
    for a, b in zip(rows, rows[1:]):
        if a["status"] == b["status"] == "ok":
            overlap_ms.append(overlap(a["language_start_ms"], a["language_end_ms"], b["vision_start_ms"], b["vision_end_ms"]))
    return {"run": path.name, "process_wall_ms": process["process_wall_ms"], "peak_process_rss_kib": process["peak_process_rss_kib"],
            "minimum_board_mem_available_kib": process["minimum_board_mem_available_kib"], "init": init, **run,
            "active_span_ms": active, "pages_per_sec": run["completed"] * 1000 / active,
            "next_vision_overlaps_previous_language_ms": overlap_ms, "pages": rows}


def same_page(a, b):
    return all(a[key] == b[key] for key in ("rgb_fingerprint", "visual_fingerprint", "text_sha256", "token_sha256"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "old_features", "old_text", "project"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root = args.archive / "runs"
    cpu = load_run(root / "notice-cpu-preprocess", 1, gpu=False)
    singles = [load_run(root / name, 1) for name in ("notice-gpu-preprocess", "receipt-single", "mixed-single")]
    assert same_page(cpu["pages"][0], singles[0]["pages"][0]), "CPU/GPU preprocessing regression"
    previous = load_run(root / "fixed-reference", 1)
    assert previous["pages"][0]["visual_fingerprint"] == fnv64(args.old_features.read_bytes())
    assert previous["pages"][0]["text_sha256"] == sha(args.old_text), "old fixed input regression"
    modes = {mode: [load_run(root / f"{mode}-{letter}", 3) for letter in "ab"] for mode in ("serial", "pipeline")}
    for mode, runs in modes.items():
        for run in runs:
            assert all(same_page(row, single["pages"][0]) for row, single in zip(run["pages"], singles)), (mode, run["run"])
            assert all(row["history_before_reset"] > 0 for row in run["pages"][1:]), run
            if mode == "serial":
                assert all(ms == 0 for ms in run["next_vision_overlaps_previous_language_ms"])
            else:
                assert sum(run["next_vision_overlaps_previous_language_ms"]) > 0, run
    boundary = load_run(root / "boundary-pipeline", 4, expect_code=3)
    assert boundary["pages"][2]["status"] == "invalid_image" and boundary["invalid"] == 1 and boundary["completed"] == 3
    assert same_page(boundary["pages"][0], singles[0]["pages"][0]) and same_page(boundary["pages"][1], singles[1]["pages"][0])
    assert same_page(boundary["pages"][3], singles[0]["pages"][0]), "A-B-bad-A history contamination"

    # Use exactly the same small-sample quality metric as the quantization experiment.
    spec = importlib.util.spec_from_file_location("quality", args.project / "s5/quantization/summarize.py")
    quality = importlib.util.module_from_spec(spec); spec.loader.exec_module(quality)
    texts = [(root / run["run"] / "result/page-1.md").read_text(encoding="utf-8") for run in singles]
    fixed_ref = (args.project / "s0/samples/zh-notice.txt").read_text(encoding="utf-8")
    mixed_ref = (args.project / "data/ocr-eval-mini/dev/omni-mixed-single/reference.txt").read_text(encoding="utf-8")
    fields = read_json(args.project / "data/ocr-eval-mini/dev/cord-068/key-fields.json")["total"]
    scores = {"notice": quality.cer(texts[0], fixed_ref), "receipt": quality.receipt_fields(texts[1], fields),
              "mixed": quality.cer(texts[2], mixed_ref)}
    # Diagnostic only: isolate the resize policy from the language backend and
    # confirm the GPU and CPU implementations of bilinear resizing agree.
    mixed_fixed = load_run(root / "mixed-fixed-reference", 1)
    mixed_cpu = load_run(root / "mixed-cpu-preprocess", 1, gpu=False)
    assert same_page(mixed_cpu["pages"][0], singles[2]["pages"][0]), "mixed CPU/GPU resize mismatch"
    old_mixed = args.project / "s5/results/board-head-integration-2026-11-26-ss30kNw3/runs/mixed-mnn/img_vec.bin"
    assert mixed_fixed["pages"][0]["visual_fingerprint"] == fnv64(old_mixed.read_bytes())
    mixed_fixed_text = (root / "mixed-fixed-reference/result/page-1.md").read_text(encoding="utf-8")
    diagnostic = {"raw_cpu_preprocess": mixed_cpu, "historical_fixed_448_image": mixed_fixed,
                  "raw_cpu_gpu_same": True, "raw_bilinear_cer": scores["mixed"],
                  "fixed_448_cer_same_language_backend": quality.cer(mixed_fixed_text, mixed_ref)}
    total_single = sum(r["process_wall_ms"] for r in singles)
    combined = {mode: {key: median(r[key] for r in runs) for key in ("process_wall_ms", "active_span_ms", "pages_per_sec", "peak_process_rss_kib")}
                for mode, runs in modes.items()}
    report = {"date_asia_shanghai": "2026-11-30", "one_page_processes": singles, "one_page_process_sum_ms": total_single,
              "resident_modes": modes, "median_comparison": combined, "cpu_preprocess_acceptance": cpu,
              "old_fixed_input_regression": previous, "boundary_test": boundary, "quality": scores,
              "resize_quality_diagnostic": diagnostic,
              "all_mode_outputs_and_tokens_identical": True,
              "notes": ["Raw-image language pipeline, same 448px bilinear policy and 268-token request in all modes.",
                        "Mode comparison uses same producer/consumer affinities; only slot capacity changes.",
                        "Page latency starts when a free slot is acquired. Aggregate process wall includes model loads and teardown.",
                        "FNV64 is a regression fingerprint; OCR text and token files checked by SHA256.",
                        "CER is a development-only proxy; receipt checks numeric presence, not layout."]}
    (args.archive / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("All mode outputs/Token IDs match, fixed input reference and A-B-bad-A passed")
    print("One-process-per-image sum", total_single, "ms; mode medians", combined)
    print("Quality:", scores)


if __name__ == "__main__":
    main()

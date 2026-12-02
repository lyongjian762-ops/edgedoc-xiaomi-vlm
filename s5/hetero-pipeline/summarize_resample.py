"""Controlled resize-quality, bit-exact CPU/GPU and pipeline latency report."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
from statistics import median

from summarize import read_json, sha, fnv64, same_page, overlap


def load_case(path):
    process = read_json(path / "process.json")
    result = path / "result"
    init, run = read_json(result / "init.json"), read_json(result / "run.json")
    assert process["returncode"] in (0, 2) and not process["timed_out"], path
    assert process["opened_mali_device"] == init["preprocess"].startswith("gpu"), path
    assert init["producer_cores"] == [0, 1, 2, 3] and init["consumer_cores"] == [4, 5, 6, 7]
    assert run["invalid"] == 0
    rows = []
    for i in range(1, run["completed"] + 1):
        base = result / f"page-{i}"
        row = read_json(base.with_suffix(".json"))
        assert row["status"] in ("ok", "limit") and row["prompt_tokens"] == 268 and row["logical_length_after_reset"] == 0
        assert row["prepare_start_ms"] <= row["vision_start_ms"] <= row["vision_end_ms"] <= row["ready_ms"] <= row["language_start_ms"] <= row["language_end_ms"] <= row["finish_ms"]
        token_file = Path(str(base) + ".tokens.json")
        tokens = read_json(token_file)
        assert len(tokens) == row["generated_tokens"] + (row["status"] == "ok")
        row.update(text_sha256=sha(base.with_suffix(".md")), token_sha256=sha(token_file),
                   text=base.with_suffix(".md").read_text(encoding="utf-8"))
        rows.append(row)
    active = rows[-1]["finish_ms"] - rows[0]["prepare_start_ms"]
    with (path / "samples.csv").open(encoding="utf-8") as f:
        temperatures = [int(r["soc_millic"])/1000 for r in csv.DictReader(f) if r["soc_millic"].isdigit()]
    return {"run": path.name, "preprocess": init["preprocess"], "mode": run["mode"],
            "process_wall_ms": process["process_wall_ms"], "active_span_ms": active,
            "pages_per_sec": len(rows)*1000/active, "peak_process_rss_kib": process["peak_process_rss_kib"],
            "minimum_board_mem_available_kib": process["minimum_board_mem_available_kib"],
            "max_sampled_soc_c": max(temperatures, default=None),
            "vision_overlap_ms": [overlap(a["language_start_ms"], a["language_end_ms"], b["vision_start_ms"], b["vision_end_ms"])
                                  for a, b in zip(rows, rows[1:])], "pages": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--selected", choices=("aa-cubic", "aa-lanczos"))
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("quality", args.project / "s5/quantization/summarize.py")
    q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
    dev = args.project / "data/ocr-eval-mini/dev"
    expected_inputs = {"notice.png": args.project / "s0/samples/zh-notice.png",
                       "receipt.jpg": dev / "cord-068/image.jpg", "mixed.jpg": dev / "omni-mixed-single/image.jpg",
                       **{f"{i}.jpg": dev / i / "image.jpg" for i in ("omni-en-single", "omni-zh-single", "omni-zh-double")}}
    if (args.archive / "inputs").exists():
        for name, original in expected_inputs.items():
            assert sha(args.archive / "inputs" / name) == sha(original), name
    mixed_ref = (dev / "omni-mixed-single/reference.txt").read_text(encoding="utf-8")
    runs = args.archive / "runs"
    screen = {}
    for mode in ("cpu", "cpu-area", "cpu-cubic", "cpu-lanczos", "cpu-aa-cubic", "gpu-aa-cubic", "cpu-aa-lanczos", "gpu-aa-lanczos"):
        case = load_case(runs / f"mixed-{mode}")
        page = case["pages"][0]
        page["quality"] = q.cer(page["text"], mixed_ref)
        screen[mode] = case
        print(mode, page["quality"], "resize ms", round(page["preprocess_ms"], 2), "RGB", page["rgb_fingerprint"])
    for filt in ("aa-cubic", "aa-lanczos"):
        assert same_page(screen[f"cpu-{filt}"]["pages"][0], screen[f"gpu-{filt}"]["pages"][0]), filt
    if not args.selected:
        return
    selected = args.selected
    cases = {k: load_case(runs / f"dev-{k}") for k in ("baseline", "selected-cpu", "selected-gpu")}
    fields = read_json(dev / "cord-068/key-fields.json")["total"]
    mixed = {"baseline": screen["cpu"]["pages"][0],
             "selected-cpu": screen[f"cpu-{selected}"]["pages"][0], "selected-gpu": screen[f"gpu-{selected}"]["pages"][0]}
    corpus = {}
    for name, case in cases.items():
        pages = case["pages"]
        receipt = q.receipt_fields(pages[0]["text"], fields)
        scores = {"omni-mixed-single": mixed[name]["quality"]}
        for row, identifier in zip(pages[1:], ("omni-en-single", "omni-zh-single", "omni-zh-double")):
            scores[identifier] = q.cer(row["text"], (dev / identifier / "reference.txt").read_text(encoding="utf-8"))
        edits = sum(s["edits"] for s in scores.values()); chars = sum(s["reference_chars"] for s in scores.values())
        corpus[name] = {"text_scores": scores, "aggregate_edits": edits, "aggregate_chars": chars,
                        "aggregate_cer": edits/chars, "receipt_fields": receipt,
                        "limited_pages": [p["path"] for p in [mixed[name], *pages] if p["status"] == "limit"]}
        print("DEV", name, corpus[name])
    assert all(same_page(a, b) for a, b in zip(cases["selected-cpu"]["pages"], cases["selected-gpu"]["pages"]))
    timing = {m: [load_case(runs / f"{m}-{r}") for r in "ab"] for m in ("serial", "pipeline")}
    anchor = timing["serial"][0]["pages"]
    for mode, trials in timing.items():
        for trial in trials:
            assert all(same_page(a, b) for a, b in zip(anchor, trial["pages"]))
            assert (sum(trial["vision_overlap_ms"]) > 0) == (mode == "pipeline")
        assert all(same_page(t["pages"][1], cases["selected-gpu"]["pages"][0]) and same_page(t["pages"][2], mixed["selected-gpu"]) for t in trials)
    medians = {k: {m: median(v[m] for v in rows) for m in ("process_wall_ms", "active_span_ms", "pages_per_sec", "peak_process_rss_kib")} for k, rows in timing.items()}
    bench = list(csv.DictReader((args.archive / "bench.csv").open(encoding="utf-8")))
    assert len(bench) == 12 and all(int(r["max_abs_diff"]) == int(r["pixel_values_different"]) == 0 for r in bench)
    for row in bench:
        row.update({key: float(row[key]) for key in ("cpu_configure_ms", "gpu_configure_ms", "cpu_ms", "gpu_wall_ms", "gpu_kernel_ms")})
        row["speedup"] = row["cpu_ms"]/row["gpu_wall_ms"]
    # The exact benchmark RGB must match the full pipeline for the same image.
    for mode, case in screen.items():
        if "-aa-" not in mode: continue
        kind = mode[4:]
        assert fnv64((args.archive / "rgb" / f"mixed.jpg.{kind}.rgb").read_bytes()) == case["pages"][0]["rgb_fingerprint"]
    for row in cases["selected-gpu"]["pages"] + [anchor[0]]:
        name = Path(row["path"]).name
        assert fnv64((args.archive / "rgb" / f"{name}.{selected}.rgb").read_bytes()) == row["rgb_fingerprint"]
    output = {"selected": selected, "mixed_screen": screen, "dev_runs": cases, "dev_quality": corpus,
              "pixel_benchmark": bench, "pipeline_runs": timing, "pipeline_medians": medians,
              "notice_quality": q.cer(anchor[0]["text"], (args.project / "s0/samples/zh-notice.txt").read_text(encoding="utf-8")),
              "cpu_gpu_rgb_visual_token_and_text_identical": True}
    ref = args.archive / "pillow-compare.json"
    if ref.exists(): output["pillow_validation"] = read_json(ref)
    old_root = args.project / "s5/results/board-hetero-pipeline-2026-11-30-lnGD9Lc6/runs/mixed-fixed-reference/result"
    old_page = read_json(old_root / "page-1.json")
    new_page = screen["gpu-aa-cubic"]["pages"][0]
    output["historical_448_mixed_matches"] = (old_page["rgb_fingerprint"] == new_page["rgb_fingerprint"] and
        old_page["visual_fingerprint"] == new_page["visual_fingerprint"] and sha(old_root / "page-1.md") == new_page["text_sha256"] and
        sha(old_root / "page-1.tokens.json") == new_page["token_sha256"])
    assert output["historical_448_mixed_matches"]
    (args.archive / "summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("PIPELINE", medians)


if __name__ == "__main__":
    main()

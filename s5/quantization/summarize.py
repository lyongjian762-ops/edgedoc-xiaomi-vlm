"""Summarize isolated low-bit validation and paired language-only OCR runs."""

import argparse
from array import array
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import unicodedata


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f32(path):
    values = array("f")
    values.frombytes(path.read_bytes())
    return values


def relative_l2(a, b):
    assert len(a) == len(b) and all(math.isfinite(v) for v in a) and all(math.isfinite(v) for v in b)
    return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b)) / math.fsum(y * y for y in b))


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", "", text)


def cer(prediction, reference):
    a, b = normalize(prediction), normalize(reference)
    assert b
    previous = list(range(len(b) + 1))
    for i, ch in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ch != other)))
        previous = current
    return {"edits": previous[-1], "reference_chars": len(b), "prediction_chars": len(a),
            "normalized_character_error_rate": previous[-1] / len(b)}


def receipt_fields(prediction, fields):
    text = unicodedata.normalize("NFKC", prediction)
    text = re.sub(r"(?<=\d)[,. \t](?=\d)", "", text)
    return {name: bool(re.search(r"(?<!\d)" + re.sub(r"\D", "", value) + r"(?!\d)", text))
            for name, value in fields.items()}


def load_ocr(path, refs):
    process = read_json(path / "process.json")
    assert process["returncode"] == 0 and not process["timed_out"], path
    m = read_json(path / "metrics.json")
    assert m["prompt_tokens"] == 268
    assert process["opened_mali_device"] == (m["backend"] == "opencl"), path
    steps = [json.loads(line) for line in (path / "token-ids.jsonl").read_text().splitlines()]
    expected = m["generated_tokens"] + (m["finish_reason"] == "eog")
    assert [r["step"] for r in steps] == list(range(expected)), path
    text = (path / "page.md").read_text(encoding="utf-8")
    page = path.name.split("-")[0]
    score = cer(text, refs[page]) if page in ("fixed", "mixed") else receipt_fields(text, refs[page])
    return {**m, "run": path.name, "process_wall_ms": process["process_wall_ms"],
            "peak_process_rss_kib": process["peak_process_rss_kib"],
            "min_available_kib": process["minimum_board_mem_available_kib"],
            "text_sha256": sha(path / "page.md"), "token_sha256": sha(path / "token-ids.jsonl"),
            "decode_ms_per_token": m["decode_ms"] / m["generated_tokens"], "quality": score}


def summarize_ocr(root, refs):
    output = {}
    for page, backend, rounds in (("fixed", "cpu", "abc"), ("fixed", "opencl", "ab"),
                                   ("receipt", "opencl", "a"), ("mixed", "opencl", "ab")):
        cases = {variant: [load_ocr(root / f"{page}-{backend}-{variant}-{r}", refs) for r in rounds]
                 for variant in ("q4-64", "q4-128")}
        aggregation = {v: {metric: median(r[metric] for r in rows) for metric in (
            "process_wall_ms", "model_load_ms", "prefill_ms", "decode_ms", "request_ms", "decode_tokens_per_sec",
            "decode_ms_per_token", "peak_process_rss_kib", "generated_tokens")} for v, rows in cases.items()}
        same = {r["text_sha256"] for rows in cases.values() for r in rows}
        tokens = {r["token_sha256"] for rows in cases.values() for r in rows}
        result = {"runs": cases, "medians": aggregation, "all_text_identical": len(same) == 1,
                  "all_tokens_identical": len(tokens) == 1}
        output[f"{page}-{backend}"] = result
        print(page, backend, "median Decode ms/token", {v: round(row["decode_ms_per_token"], 3)
                  for v, row in aggregation.items()}, "text identical", result["all_text_identical"])
    return output


def summarize_linear(archive, manifest):
    root = archive / "runs"
    result = {}
    bf16 = f32(archive / "fixtures" / "reference-bf16-weights.f32")[-3584:]
    for variant, m in manifest["variants"].items():
        operands = archive / "fixtures" / variant
        for name, digest in m["files"].items():
            assert sha(operands / name) == digest, (variant, name)
        ref = f32(operands / "reference-quant.f32")
        records = []
        times = []
        for label in "ab":
            path = root / f"linear-{label}-{variant}"
            if not (path / "process.json").exists():
                continue
            process = read_json(path / "process.json")
            row = {"run": path.name, "returncode": process["returncode"], "opened_mali_device": process["opened_mali_device"],
                   "peak_process_rss_kib": process["peak_process_rss_kib"]}
            if process["returncode"] == 0:
                with (path / "timing.csv").open(newline="") as f:
                    timing = list(csv.DictReader(f))
                assert len(timing) == 30 and all(int(t["rows"]) == 1 for t in timing)
                values = [float(t["wall_us"]) / 1000 for t in timing]
                times.extend(values)
                actual = f32(path / "rows-1.f32")
                row.update({"median_ms": median(values), "relative_l2_vs_own_quant_reference": relative_l2(actual, ref),
                            "relative_l2_vs_bf16": relative_l2(actual, bf16)})
                # 1% is a device numerical acceptance threshold vs the packed representation,
                # not a model accuracy threshold vs the original floating point checkpoint.
                row["device_numerical_pass"] = row["opened_mali_device"] and row["relative_l2_vs_own_quant_reference"] < 0.01
            else:
                row["device_numerical_pass"] = False
            records.append(row)
        result[variant] = {"weight_bytes": m["weight_bytes"], "quant_reference_l2_vs_bf16": relative_l2(ref, bf16),
                           "runs": records, "median_ms": median(times) if times else None,
                           "all_device_numerical_pass": len(records) == 2 and all(r["device_numerical_pass"] for r in records)}
        print(variant, result[variant])
    return result


def events_for(path):
    with (path / "gpu-host.tsv").open(newline="") as f:
        host = {int(row["command_id"]): row for row in csv.DictReader(f, delimiter="\t")}
    with (path / "gpu-events.tsv").open(newline="") as f:
        events = list(csv.DictReader(f, delimiter="\t"))
    assert events and host
    for event in events:
        command = host[int(event["command_id"])]
        assert event["status"] == "0" and command["backend"] == "3" and event["step"] == command["step"]
        times = [int(event[k]) for k in ("queued_ns", "submit_ns", "start_ns", "end_ns")]
        assert 0 < times[0] <= times[1] <= times[2] <= times[3]
        yield command, event["label"], (times[3] - times[2]) / 1e6


def summarize_diagnostics(archive):
    root = archive / "runs"
    probe = {}
    for variant in ("q4-64", "q4-128", "q3-64"):
        path = root / f"probe-{variant}"
        proc = read_json(path / "process.json")
        assert proc["returncode"] == 0 and proc["opened_mali_device"]
        events = list(events_for(path))
        probe[variant] = {"events": [{"name": cmd["name"], "kernel": label, "device_ms": ms}
                                    for cmd, label, ms in events],
                          "relative_l2_vs_own_quant_reference": relative_l2(f32(path / "rows-1.f32"),
                               f32(archive / "fixtures" / variant / "reference-quant.f32"))}
    profiles = {}
    for variant in ("q4-64", "q4-128"):
        path = root / f"profile-{variant}"
        m = read_json(path / "metrics.json")
        proc = read_json(path / "process.json")
        assert proc["returncode"] == 0 and proc["opened_mali_device"] and m["generated_tokens"] == 98 and m["finish_reason"] == "eog"
        group = defaultdict(float)
        count = 0
        for cmd, label, ms in events_for(path):
            typ = cmd["command_type"]
            name = cmd["name"]
            key = typ
            if typ == "Convolution":
                key = "lm_head" if "lm_head" in name else "MLP projection" if "/mlp/" in name else "attention projection" if "/self_attn/" in name else "other projection"
            group[key] += ms
            count += 1
        profiles[variant] = {"generated_tokens": 98, "text_sha256": sha(path / "page.md"),
                             "token_sha256": sha(path / "token-ids.jsonl"), "event_count": count,
                             "kernel_sum_ms_per_token": sum(group.values()) / 98,
                             "family_ms_per_token": {k: v / 98 for k, v in sorted(group.items(), key=lambda row: -row[1])},
                             "decode_ms": m["decode_ms"]}
    return {"isolated_device_probes": probe, "fixed_gpu_profiles": profiles,
            "fixed_profiles_same_token_ids": profiles["q4-64"]["token_sha256"] == profiles["q4-128"]["token_sha256"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("fixed_reference", type=Path)
    p.add_argument("receipt_annotation", type=Path)
    p.add_argument("mixed_reference", type=Path)
    args = p.parse_args()
    refs = {"fixed": args.fixed_reference.read_text(encoding="utf-8"), "mixed": args.mixed_reference.read_text(encoding="utf-8"),
            "receipt": read_json(args.receipt_annotation)["total"]}
    manifest = read_json(args.archive / "fixtures" / "manifest.json")
    assert manifest["baseline_reproduced_bytewise"]
    assert sha(args.archive / "fixtures" / "input.f32") == manifest["input_sha256"]
    out = {"date_asia_shanghai": "2026-11-30", "model_metadata": read_json(args.archive / "model_metadata.json"),
           "isolated_projection": summarize_linear(args.archive, manifest), "ocr": summarize_ocr(args.archive / "runs", refs),
           "q3_reference_independent_check": read_json(args.archive / "q3_independent_check.json"),
           "diagnostics": summarize_diagnostics(args.archive),
           "candidate_cold_warmup": read_json(args.archive / "runs" / "warm-q4-128" / "metrics.json"),
           "notes": ["Language-only benchmarking uses frozen RKNN features; no vision time included.",
                     "Model-specific OpenCL tuning caches reused after warmup; warmup excluded.",
                     "Fixed/mixed CER: NFKC, remove Markdown heading/emphasis/backticks and whitespace; development-only proxy, not official benchmark. Receipt checks three annotated numbers.",
                     "Compare per-token performance when OCR token sequences differ; raw wall time is not an equal-output speedup."]}
    (args.archive / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

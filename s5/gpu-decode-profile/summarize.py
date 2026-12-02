"""Validate GPU event traces against the same replay executable and token sequence."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median


REFERENCE = "938ec6517469e808590fca283ab769018001320bf9926f63a2ee7e3e9a53e079"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_run(path):
    metrics = json.loads((path / "metrics.json").read_text())
    process = json.loads((path / "process.json").read_text())
    assert process["returncode"] == 0 and not process["timed_out"], path
    assert process["opened_mali_device"] == (metrics["backend"] == "opencl"), path
    assert metrics["finish_reason"] == "eog" and metrics["prompt_tokens"] == 268, path
    tokens = jsonl(path / "token-ids.jsonl")
    assert [row["step"] for row in tokens] == list(range(metrics["generated_tokens"] + 1)), path
    return {**metrics, "run": path.name, "process_wall_ms": process["process_wall_ms"],
            "peak_process_rss_kib": process["peak_process_rss_kib"],
            "text_sha256": sha(path / "page.md"), "token_sha256": sha(path / "token-ids.jsonl"),
            "token_ids": [row["id"] for row in tokens]}


def aggregate_runs(rows):
    return {key: median(r[key] for r in rows) for key in (
        "decode_ms", "prefill_ms", "request_ms", "process_wall_ms", "decode_tokens_per_sec")}


def union_ns(intervals):
    total = 0
    right = -1
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def family(name, projection_names, command_type):
    if name in projection_names and command_type == "Convolution":
        if "lm_head" in name:
            return "lm_head"
        if "/mlp/" in name:
            return "MLP projection"
        if "/self_attn/" in name:
            return "attention projection"
        return "other projection"
    return command_type


def analyze_trace(path, run, projection_names):
    count = run["generated_tokens"]
    forwards = jsonl(path / "gpu-forwards.jsonl")
    assert [r["step"] for r in forwards] == list(range(1, count + 1)), path
    with (path / "gpu-host.tsv").open(newline="", encoding="utf-8") as f:
        host = {int(r["command_id"]): r for r in csv.DictReader(f, delimiter="\t")}
    assert host and sorted(host) == list(range(1, len(host) + 1)), path
    assert all(1 <= int(r["step"]) <= count for r in host.values()), path
    sums = defaultdict(float)
    calls = Counter()
    families = defaultdict(float)
    operators = defaultdict(float)
    labels = defaultdict(float)
    blocks = defaultdict(float)
    intervals = defaultdict(list)
    queued_first = {}
    queues = set()
    num_invalid = 0
    invalid_status = Counter()
    n_events = 0
    n_untagged = 0
    for_step = Counter()
    with (path / "gpu-events.tsv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            n_events += 1
            step = int(row["step"])
            command_id = int(row["command_id"])
            assert 1 <= step <= count, path
            if command_id:
                command = host[command_id]
                assert int(command["step"]) == step, (path, row, command)
                name, typ = command["name"], command["command_type"]
            else:
                n_untagged += 1
                name, typ = "<outside pipeline command>", "unattributed"
            queued, submit, start, end = (int(row[key]) for key in (
                "queued_ns", "submit_ns", "start_ns", "end_ns"))
            status = int(row["status"])
            if status != 0 or not (0 < queued <= submit <= start <= end) or int(row["queue"]) == 0:
                num_invalid += 1
                invalid_status[str(status)] += 1
                continue
            for_step[step] += 1
            queues.add(row["queue"])
            duration = (end - start) / 1e6
            sums[typ] += duration
            calls[typ] += 1
            families[family(name, projection_names, typ)] += duration
            operators[(name, typ)] += duration
            labels[(row["label"], typ)] += duration
            m = re.search(r"/(?:layers|blocks)\.(\d+)/", name)
            blocks[int(m.group(1)) if m else "outside_blocks"] += duration
            intervals[step].append((start, end))
            if step not in queued_first or queued < queued_first[step][0]:
                queued_first[step] = (queued, submit, start)
    assert n_events and set(intervals) == set(range(1, count + 1)), path
    # Sum of kernels can over-count concurrent execution; use interval union as device active time.
    per_step = []
    for forward in forwards:
        step = forward["step"]
        values = intervals[step]
        active = union_ns(values) / 1e6
        span = (max(end for _, end in values) - min(start for start, _ in values)) / 1e6
        q, s, a = queued_first[step]
        per_step.append({"step": step, "forward_ms": forward["duration_us"] / 1000,
                         "device_active_ms": active, "first_to_last_event_span_ms": span,
                         "recorded_events": for_step[step], "first_event_queue_to_submit_ms": (s - q) / 1e6,
                         "first_event_submit_to_start_ms": (a - s) / 1e6})
    host_by_backend = defaultdict(float)
    host_commands = Counter()
    for row in host.values():
        name = row["backend"]
        host_by_backend[name] += int(row["host_ns"]) / 1e6
        host_commands[name] += 1
    total = sum(sums.values())
    def ranked(values, field):
        return [{field: k, "ms_per_token": v / count, "percent_of_recorded_kernel_sum": 100 * v / total}
                for k, v in sorted(values.items(), key=lambda kv: -kv[1])]
    result = {"run": run["run"], "decode_tokens": count, "host_commands": len(host), "device_events": n_events,
              "invalid_events": num_invalid, "invalid_statuses": dict(invalid_status), "unattributed_events": n_untagged,
              "queue_count": len(queues), "kernel_sum_ms_per_token": total / count,
              "means": {key: mean(row[key] for row in per_step) for key in (
                  "forward_ms", "device_active_ms", "first_to_last_event_span_ms", "recorded_events",
                  "first_event_queue_to_submit_ms", "first_event_submit_to_start_ms")},
              "host_submission_by_backend": [{"backend": k, "host_ms_per_token": v / count,
                                              "commands_per_token": host_commands[k] / count}
                                             for k, v in sorted(host_by_backend.items())],
              "types": ranked(sums, "type"), "families": ranked(families, "family"),
              "operators": [{"name": name, "type": typ, "ms_per_token": v / count}
                            for (name, typ), v in sorted(operators.items(), key=lambda kv: -kv[1])],
              "event_labels": [{"label": label, "type": typ, "ms_per_token": v / count}
                               for (label, typ), v in sorted(labels.items(), key=lambda kv: -kv[1])],
              "blocks": ranked(blocks, "block"), "steps": per_step}
    return result


def merged_ranking(traces, field, names):
    total_steps = sum(row["decode_tokens"] for row in traces)
    table = defaultdict(float)
    for trace in traces:
        for row in trace[field]:
            table[tuple(row[key] for key in names)] += row["ms_per_token"] * trace["decode_tokens"]
    return [{**dict(zip(names, key)), "ms_per_token": value / total_steps}
            for key, value in sorted(table.items(), key=lambda kv: -kv[1])]


def compare_tokens(runs):
    base = runs[0]
    comparison = []
    for row in runs:
        a, b = base["token_ids"], row["token_ids"]
        mismatch = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if mismatch is None and len(a) != len(b):
            mismatch = min(len(a), len(b))
        comparison.append({"run": row["run"], "same_token_ids": mismatch is None,
                           "first_different_step": mismatch, "same_text": row["text_sha256"] == base["text_sha256"],
                           "tokens": row["generated_tokens"]})
    return comparison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("cpu_summary", type=Path)
    p.add_argument("model_projections", type=Path)
    args = p.parse_args()
    root = args.archive / "runs"
    projections = {x["name"]: x for x in json.loads(args.model_projections.read_text())["convolutions"]}
    modes = {mode: [load_run(root / f"fixed-{mode}-{label}") for label in ("a", "b")]
             for mode in ("cpu", "gpu", "profile-no-trace", "profile")}
    fixed = [row for values in modes.values() for row in values]
    checks = compare_tokens(fixed)
    traces = [analyze_trace(root / r["run"], r, projections) for r in modes["profile"]]
    mixed_paths = sorted(p for p in root.glob("mixed-*") if (p / "metrics.json").is_file())
    mixed = [load_run(path) for path in mixed_paths]
    mixed_traces = [analyze_trace(root / r["run"], r, projections) for r in mixed
                    if (root / r["run"] / "gpu-events.tsv").is_file()]
    cpu = json.loads(args.cpu_summary.read_text())
    for label, message in (("cpu", "requires the OpenCL backend"),
                           ("original-lib", "requires the instrumented MNN library")):
        boundary = args.archive / "boundary" / label
        assert (boundary / "exit-status.txt").read_text().strip() == "1"
        assert message in (boundary / "stderr.log").read_text()
        assert not (boundary / "page.md").is_file()
    result = {"date_asia_shanghai": "2026-11-28", "fixed_runs": modes,
              "fixed_token_comparison": checks, "fixed_identical_tokens_and_text": all(
                  c["same_token_ids"] and c["same_text"] for c in checks),
              "fixed_matches_previous_reference": all(r["text_sha256"] == REFERENCE for r in fixed),
              "mode_medians": {mode: aggregate_runs(rows) for mode, rows in modes.items()},
              "gpu_profiles": traces, "mixed_runs": mixed, "mixed_gpu_profiles": mixed_traces,
              "mixed_token_comparison": compare_tokens(mixed) if mixed else [],
              "boundary_tests_passed": True,
              "previous_cpu_types": cpu["types"],
              "notes": ["GPU device event START→END, not CPU submit duration; event sum measures only recorded events.",
                        "GPU profiling compilation may change queue scheduling/recording. Use original library for speed baseline.",
                        "Previous CPU profiler and GPU event traces cover different boundaries, not interchangeable wall-clock values."]}
    result["gpu_types"] = merged_ranking(traces, "types", ("type",))
    result["gpu_families"] = merged_ranking(traces, "families", ("family",))
    result["gpu_operators"] = merged_ranking(traces, "operators", ("name", "type"))
    result["gpu_labels"] = merged_ranking(traces, "event_labels", ("label", "type"))
    result["gpu_blocks"] = merged_ranking(traces, "blocks", ("block",))
    result["projection_details"] = [{**projections[r["name"]], "device_ms_per_token": r["ms_per_token"]}
                                    for r in result["gpu_operators"] if r["name"] in projections and r["type"] == "Convolution"]
    previous_by_name = {row["name"]: row["ms_per_token"] for row in cpu["operators"] if row["type"] == "Convolution"}
    projection_groups = defaultdict(lambda: {"calls": 0, "gpu_device_ms_per_token": 0.0,
                                              "previous_cpu_profile_ms_per_token": 0.0, "shapes": set()})
    for row in result["projection_details"]:
        key = row["name"].split("/")[-2]
        group = projection_groups[key]
        group["calls"] += 1
        group["gpu_device_ms_per_token"] += row["device_ms_per_token"]
        group["previous_cpu_profile_ms_per_token"] += previous_by_name[row["name"]]
        group["shapes"].add((row["input_count"], row["output_count"]))
    result["projection_groups"] = [{"projection": name, **row, "shapes": sorted(row["shapes"])}
                                   for name, row in sorted(projection_groups.items(),
                                                           key=lambda pair: -pair[1]["gpu_device_ms_per_token"])]
    result["profile_total_events"] = sum(row["device_events"] for row in traces + mixed_traces)
    (args.archive / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Fixed identical tokens/text:", result["fixed_identical_tokens_and_text"])
    print("Decode ms:", {mode: round(row["decode_ms"], 3) for mode, row in result["mode_medians"].items()})
    for row in traces:
        print(row["run"], row["device_events"], "events; invalid", row["invalid_events"],
              "kernel sum per token", round(row["kernel_sum_ms_per_token"], 3), "ms")
    print("GPU leading families:", result["gpu_families"][:10])
    print("GPU leading operators:", result["gpu_operators"][:8])


if __name__ == "__main__":
    main()
